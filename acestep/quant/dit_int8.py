"""Prequantized INT8 ConvRot ACE-Step XL DiT checkpoints: names, loading and fusion.

An INT8 model folder mirrors its BF16 source folder (``config.json``, model
code, ``silence_latent.pt``) and holds one safetensors file in which the DiT
transformer-block projections are INT8 ConvRot tensors (see
``acestep.quant.convrot_int8``) and every other tensor is the unchanged BF16
source tensor.

Loading builds the model skeleton on the meta device, swaps the marked
Linear layers for INT8 layers, assigns the checkpoint tensors directly on the
target device, fuses q/k/v and gate/up projections into single INT8 GEMMs and
enables the fp32 residual inference path.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
from loguru import logger
from safetensors import safe_open
from torch import nn

from .convrot_int8 import (
    COMFY_FORMAT,
    ConvRotInt8Linear,
    ConvRotSwiGLUMLP,
    FusedProjection,
    ProjectionSlice,
    parse_comfy_marker,
)
from .dit_precision import enable_fp32_residual_inference

from .names import (  # noqa: F401  (re-exported for callers)
    DIT_INT8_MODELS,
    INT8_CONVROT_FAST_QUANTIZATION,
    INT8_CONVROT_MODES,
    INT8_CONVROT_QUANTIZATION,
    INT8_DIT_MODEL_NAMES,
    int8_model_name_for,
    is_int8_convrot_mode,
    is_int8_model_name,
)

INT8_METADATA_FORMAT = "acestep_int8_convrot_v1"

def find_int8_weights(folder: str | os.PathLike[str]) -> Optional[Path]:
    """The INT8 ConvRot safetensors file of a model folder, or ``None``."""

    root = Path(folder)
    if not root.is_dir():
        return None
    preferred = root / f"{root.name}.safetensors"
    candidates = [preferred] if preferred.is_file() else sorted(root.glob("*.safetensors"))
    for path in candidates:
        try:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
                if metadata.get("acestep_quantization") == INT8_CONVROT_QUANTIZATION or "_quantization_metadata" in metadata:
                    return path
        except Exception:
            continue
    return None


def int8_model_ready(folder: str | os.PathLike[str]) -> bool:
    root = Path(folder)
    return (
        (root / "config.json").is_file()
        and (root / "silence_latent.pt").is_file()
        and find_int8_weights(root) is not None
    )


# ---------------------------------------------------------------------------
# skeleton construction on the meta device
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _meta_init_with_real_metadata() -> Iterator[None]:
    """Build modules on ``meta`` but keep small computed tensors real (CPU).

    ACE-Step's ResidualFSQ and the rotary embedding compute non-persistent
    buffers in ``__init__`` from ``torch.tensor``/``torch.arange``; on the meta
    device they would carry no data and are never in the checkpoint.
    """

    patched: list[tuple[Any, str, Any]] = []

    def cpu_when_meta(func):
        def wrapper(*args, **kwargs):
            if kwargs.get("device") is None and torch.get_default_device().type == "meta":
                kwargs = dict(kwargs)
                kwargs["device"] = "cpu"
            return func(*args, **kwargs)

        return wrapper

    try:
        from vector_quantize_pytorch import finite_scalar_quantization as fsq_module
        from vector_quantize_pytorch import residual_fsq as residual_fsq_module

        for module in (fsq_module, residual_fsq_module):
            original = getattr(module, "tensor", None)
            if original is not None:
                patched.append((module, "tensor", original))
                setattr(module, "tensor", cpu_when_meta(original))
    except Exception:
        pass
    patched.append((torch, "arange", torch.arange))
    torch.arange = cpu_when_meta(torch.arange)
    try:
        with torch.device("meta"):
            yield
    finally:
        for owner, attr, original in reversed(patched):
            setattr(owner, attr, original)


def build_empty_model(folder: str | os.PathLike[str], *, dtype: torch.dtype, attn_implementation: str) -> nn.Module:
    """Instantiate the folder's ACE-Step model class with meta weights.

    The class is instantiated directly instead of through
    ``AutoModel.from_config``, which registers the shared ``AceStepConfig`` in
    Transformers' ``AutoModel`` registry; a later ``from_pretrained`` of another
    ACE-Step folder then re-initialized almost every loaded weight (see
    ``acestep.remote_model_loading``).
    """

    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = AutoConfig.from_pretrained(str(folder), trust_remote_code=True)
    config._attn_implementation = attn_implementation
    class_ref = (getattr(config, "auto_map", None) or {}).get("AutoModel")
    if not class_ref:
        raise ValueError(f"{folder}/config.json has no AutoModel entry in auto_map")
    model_class = get_class_from_dynamic_module(class_ref, str(folder))
    # Like ``from_pretrained(dtype=...)``: buffers computed in ``__init__`` (the
    # FSQ codebooks used to decode LM audio codes) take the model dtype, while
    # explicitly fp32 ones (rotary ``inv_freq``) stay fp32.
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with _meta_init_with_real_metadata():
            model = model_class(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.config._attn_implementation = attn_implementation
    return model

# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

# Layers that run once per generation (cross-attention K/V of the cached
# encoder states, the condition encoder): INT8 storage, weight-only compute.
_WEIGHT_ONLY_PATTERNS = (".cross_attn.k_proj", ".cross_attn.v_proj")


def _runtime_mode(name: str) -> str:
    if not name.startswith("decoder.") or name.endswith(_WEIGHT_ONLY_PATTERNS):
        return "w8a16"
    return "w8a8"


@dataclass
class Int8LoadReport:
    weights: str
    int8_layers: int = 0
    w8a8_layers: int = 0
    w8a16_layers: int = 0
    fused_qkv: int = 0
    fused_mlp: int = 0
    tensors: int = 0
    seconds: float = 0.0
    fp32_residual: bool = False
    group_scales: bool = True
    metadata: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.int8_layers} INT8 ConvRot layers ({self.w8a8_layers} W8A8, {self.w8a16_layers} weight-only), "
            f"fused qkv={self.fused_qkv} gate|up={self.fused_mlp}, fp32 residual={self.fp32_residual}, "
            f"activation scales={'per 256-group' if self.group_scales else 'per row'}, "
            f"{self.tensors} tensors in {self.seconds:.1f}s"
        )


def _parent_and_leaf(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    parent_name, _, leaf = name.rpartition(".")
    return (model.get_submodule(parent_name) if parent_name else model), leaf


def _assign_tensor(model: nn.Module, key: str, value: torch.Tensor) -> bool:
    parent, leaf = _parent_and_leaf(model, key)
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(value, requires_grad=False)
        return True
    if leaf in parent._buffers:
        parent._buffers[leaf] = value
        return True
    return False


def _plan_from_handle(handle) -> dict[str, dict[str, Any]]:
    plan: dict[str, dict[str, Any]] = {}
    metadata = handle.metadata() or {}
    encoded = metadata.get("_quantization_metadata")
    if encoded:
        try:
            for base, item in (json.loads(encoded).get("layers") or {}).items():
                if isinstance(item, dict) and item.get("format") == COMFY_FORMAT and item.get("convrot", False):
                    plan[str(base)] = {"group_size": int(item.get("convrot_groupsize", 256))}
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    for key in handle.keys():
        if key.endswith(".comfy_quant"):
            marker = parse_comfy_marker(handle.get_tensor(key))
            if marker and marker.get("format") == COMFY_FORMAT and marker.get("convrot", False):
                plan[key[: -len(".comfy_quant")]] = {"group_size": int(marker.get("convrot_groupsize", 256))}
    return plan


def _fuse_projections(model: nn.Module, report: Int8LoadReport) -> None:
    for name, module in list(model.named_modules()):
        if name.startswith("decoder.layers.") and name.endswith(".self_attn"):
            parts = [getattr(module, p, None) for p in ("q_proj", "k_proj", "v_proj")]
            if all(isinstance(p, ConvRotInt8Linear) and p.mode == "w8a8" and p.bias is None for p in parts):
                fused = ConvRotInt8Linear.from_quantized(
                    torch.cat([p.weight for p in parts], dim=0),
                    torch.cat([p.weight_scale for p in parts], dim=0),
                    mode="w8a8",
                )
                projection = FusedProjection(fused, [p.out_features for p in parts])
                module.qkv_fused = projection
                module.q_proj = ProjectionSlice(projection, 0)
                module.k_proj = ProjectionSlice(projection, 1)
                module.v_proj = ProjectionSlice(projection, 2)
                report.fused_qkv += 1
        if name.startswith("decoder.layers.") and name.endswith(".mlp"):
            gate, up, down = (getattr(module, p, None) for p in ("gate_proj", "up_proj", "down_proj"))
            act = getattr(getattr(module, "act_fn", None), "__class__", type(None)).__name__
            if (
                all(isinstance(p, ConvRotInt8Linear) and p.mode == "w8a8" and p.bias is None for p in (gate, up, down))
                and act in ("SiLU", "SiLUActivation")
            ):
                gate_up = ConvRotInt8Linear.from_quantized(
                    torch.cat([gate.weight, up.weight], dim=0),
                    torch.cat([gate.weight_scale, up.weight_scale], dim=0),
                    mode="w8a8",
                )
                parent, leaf = _parent_and_leaf(model, name)
                setattr(parent, leaf, ConvRotSwiGLUMLP(gate_up, down))
                report.fused_mlp += 1


def load_int8_dit(
    folder: str | os.PathLike[str],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    attn_implementation: str,
    fuse: bool = True,
    fp32_residual: bool = True,
    group_scales: bool = True,
) -> tuple[nn.Module, Int8LoadReport]:
    """Load a prequantized INT8 ConvRot ACE-Step DiT model onto ``device``.

    ``group_scales`` selects per-(row, 256-group) activation scales (best
    quality) or per-row scales (fastest) for the W8A8 layers.
    """

    started = time.perf_counter()
    weights = find_int8_weights(folder)
    if weights is None:
        raise FileNotFoundError(f"No INT8 ConvRot safetensors file in {folder}")
    target = torch.device(device)
    report = Int8LoadReport(weights=str(weights))
    model = build_empty_model(folder, dtype=dtype, attn_implementation=attn_implementation)

    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        report.metadata = dict(handle.metadata() or {})
        plan = _plan_from_handle(handle)
        if not plan:
            raise ValueError(f"{weights} has no INT8 ConvRot layer markers")
        for base, item in plan.items():
            parent, leaf = _parent_and_leaf(model, base)
            original = getattr(parent, leaf, None)
            if not isinstance(original, nn.Linear):
                raise ValueError(f"Marked INT8 layer {base} is not a Linear in the model ({type(original).__name__})")
            layer = ConvRotInt8Linear(
                original.in_features,
                original.out_features,
                bias=original.bias is not None,
                mode=_runtime_mode(base),
                group_size=item["group_size"],
                device="meta",
                dtype=dtype,
            )
            setattr(parent, leaf, layer)
            report.int8_layers += 1
            if layer.mode == "w8a8":
                report.w8a8_layers += 1
            else:
                report.w8a16_layers += 1

        expected = set(model.state_dict().keys())
        consumed: set[str] = set()
        unexpected: list[str] = []
        for key in handle.keys():
            if key.endswith(".comfy_quant"):
                continue
            value = handle.get_tensor(key)
            base = key.rsplit(".", 1)[0]
            if base in plan:
                if key.endswith(".weight"):
                    if value.dtype != torch.int8:
                        raise TypeError(f"{key} must be int8, got {value.dtype}")
                    value = value.to(target).contiguous()
                elif key.endswith(".weight_scale"):
                    value = value.to(device=target, dtype=torch.float32).reshape(-1).contiguous()
                else:
                    value = value.to(device=target, dtype=dtype)
            elif value.is_floating_point():
                value = value.to(device=target, dtype=dtype)
            else:
                value = value.to(target)
            if _assign_tensor(model, key, value):
                consumed.add(key)
                report.tensors += 1
            else:
                unexpected.append(key)

    missing = sorted(expected - consumed)
    # Non-persistent computed buffers (FSQ levels, rotary inv_freq) are real CPU tensors.
    for name, buffer in list(model.named_buffers()):
        if buffer is not None and not buffer.is_meta and buffer.device != target:
            _assign_tensor(model, name, buffer.to(target))
    still_meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if missing or still_meta or unexpected:
        raise RuntimeError(
            "INT8 ConvRot checkpoint does not match the model: "
            f"missing={missing[:6]} meta={still_meta[:6]} unexpected={unexpected[:6]}"
        )

    if fuse:
        _fuse_projections(model, report)
    for module in model.modules():
        if isinstance(module, ConvRotInt8Linear):
            module.group_scales = bool(group_scales)
    report.group_scales = bool(group_scales)
    model.eval()
    if fp32_residual:
        report.fp32_residual = enable_fp32_residual_inference(model)
    if target.type == "cuda":
        torch.cuda.empty_cache()
    report.seconds = time.perf_counter() - started
    logger.info("[INT8 ConvRot] Loaded {}: {}", weights.name, report.summary())
    return model, report
