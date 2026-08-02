"""INT8 ConvRot quantization helpers for DiT linear weights.

ConvRot (QuaRot/ConvRot family, as shipped by ComfyUI's comfy-kitchen runtime)
applies a block-diagonal regular Hadamard rotation along the input-feature axis
before row-wise INT8 quantization. The rotation spreads per-channel outliers
across each group, shrinking the row absmax and therefore the quantization
step, which preserves noticeably more quality than plain INT8 weight-only
quantization while halving DiT weight VRAM versus BF16.

Because the rotation is orthogonal it is free at inference time:

    y = x @ W.T == (x @ H) @ (W @ H.T).T

The weight is rotated once offline (cached per checkpoint fingerprint, same as
the scaled-FP8 cache), while the activation rotation happens online inside the
patched forward. When the optional ``comfy-kitchen`` package is installed its
fused CUDA kernels (rotate + quantize + INT8 GEMM + dequant epilogue) are used;
otherwise a pure-PyTorch eager path built on ``torch._int_mm`` handles the
matmul with identical numerics.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from .fp8_scaled_cache import (
    cache_file_for_checkpoint,
    load_cached_entries,
    save_cached_entries,
)

#: Candidate Hadamard group sizes, largest first. Sizes must be powers of 4.
CONVROT_GROUP_SIZES = (256, 64, 16)

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

_CK_INT8_LINEAR = None
_CK_PROBED = False


def _comfy_kitchen_int8_linear():
    """Return comfy-kitchen's fused ``int8_linear`` when importable."""

    global _CK_INT8_LINEAR, _CK_PROBED
    if _CK_PROBED:
        return _CK_INT8_LINEAR
    _CK_PROBED = True
    try:
        from comfy_kitchen import int8_linear as ck_int8_linear

        _CK_INT8_LINEAR = ck_int8_linear
        logger.info("[int8_convrot] comfy-kitchen fused kernels available")
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.info(
            "[int8_convrot] comfy-kitchen unavailable ({}); using PyTorch eager INT8 path",
            exc,
        )
        _CK_INT8_LINEAR = None
    return _CK_INT8_LINEAR


def build_hadamard(
    size: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized regular orthogonal Hadamard matrix (H4 Kronecker).

    The regular construction keeps ``H == H.T`` and ``H @ H == I`` which the
    fused kernels rely on; sizes must therefore be powers of 4.
    """

    key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")

    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    current = 4
    while current < size:
        h = torch.kron(h, h4)
        current *= 4

    h_normalized = h / (size ** 0.5)
    _HADAMARD_CACHE[key] = h_normalized
    return h_normalized


def pick_group_size(in_features: int) -> int:
    """Return the largest supported Hadamard group size dividing ``in_features``.

    Returns 0 when no candidate divides the input width; the layer is then
    quantized row-wise without rotation.
    """

    for candidate in CONVROT_GROUP_SIZES:
        if in_features % candidate == 0:
            return candidate
    return 0


def rotate_weight(weight: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    """Rotate a ``[out, in]`` weight offline: ``W_rot = W @ H_block.T``."""

    out_features, in_features = weight.shape
    n_groups = in_features // group_size
    grouped = weight.reshape(out_features, n_groups, group_size)
    h_t = h.T.to(dtype=weight.dtype, device=weight.device)
    return torch.matmul(grouped, h_t).reshape(out_features, in_features)


def rotate_activation(x: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    """Rotate an activation online: ``x_rot = x @ H_block``."""

    orig_shape = x.shape
    n_groups = orig_shape[-1] // group_size
    grouped = x.reshape(-1, n_groups, group_size)
    h = h.to(dtype=x.dtype, device=x.device)
    return torch.matmul(grouped, h).reshape(orig_shape)


def quantize_int8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the trailing dimension to INT8 with per-row float32 scales."""

    abs_max = x.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max.float() / 127.0).clamp(min=1e-30)
    q = torch.round(x.float() / scale).clamp_(-128, 127).to(torch.int8)
    return q, scale


def apply_int8_convrot_quantization(
    model: nn.Module,
    *,
    checkpoint_path: str | os.PathLike[str] | None,
    device: str | torch.device,
    skip_trainable: bool = False,
) -> None:
    """Apply cached INT8 ConvRot quantization to decoder linear weights.

    Args:
        model: Loaded ACE-Step DiT model to modify in-place.
        checkpoint_path: Source checkpoint directory used to fingerprint cache.
        device: Runtime device used for quantization calculations.
        skip_trainable: Leave trainable Linear layers untouched for LoRA training.
    """

    entries = _load_or_build_cache(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
        skip_trainable=skip_trainable,
    )
    patched = _apply_entries_to_model(model, entries, skip_trainable=skip_trainable)
    logger.info("[int8_convrot] Applied INT8 ConvRot to {} Linear layers", patched)


def _load_or_build_cache(
    *,
    model: nn.Module,
    checkpoint_path: str | os.PathLike[str] | None,
    device: str | torch.device,
    skip_trainable: bool,
) -> dict[str, dict[str, torch.Tensor]]:
    """Load a compatible INT8 ConvRot cache or build and persist one."""

    cache_file = _cache_file_for_checkpoint(checkpoint_path, skip_trainable=skip_trainable)
    cached_entries = load_cached_entries(cache_file)
    if cached_entries is not None:
        return cached_entries

    entries = _build_int8_entries(model, device, skip_trainable=skip_trainable)
    save_cached_entries(cache_file, entries)
    return entries


def _build_int8_entries(
    model: nn.Module,
    device: str | torch.device,
    skip_trainable: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """Rotate + quantize target linear weights and return CPU cache entries."""

    calc_device = _resolve_calc_device(device)
    entries: dict[str, dict[str, torch.Tensor]] = {}
    rotated = 0
    for name, module in _iter_target_linears(model):
        if skip_trainable and module.weight.requires_grad:
            continue
        weight = module.weight.detach().to(calc_device)
        group_size = pick_group_size(weight.shape[1])
        if group_size:
            h = build_hadamard(group_size, device=weight.device, dtype=torch.float32)
            weight = rotate_weight(weight.to(torch.float32), h, group_size)
            rotated += 1
        quantized, scale = quantize_int8_rowwise(weight)
        entries[name] = {
            "weight": quantized.cpu(),
            "scale_weight": scale.cpu(),
            "convrot_groupsize": torch.tensor(group_size, dtype=torch.int32),
        }
        if calc_device.type == "cuda":
            torch.cuda.empty_cache()
    logger.info(
        "[int8_convrot] Quantized {} Linear layers ({} with Hadamard rotation)",
        len(entries),
        rotated,
    )
    return entries


def _resolve_calc_device(device: str | torch.device) -> torch.device:
    """Return the calculation device, preferring CUDA when requested."""

    requested = torch.device(device if str(device) != "auto" else "cuda")
    if requested.type == "cuda" and torch.cuda.is_available():
        return requested
    return torch.device("cpu")


def _iter_target_linears(model: nn.Module):
    """Yield decoder-side linear modules that are safe to quantize."""

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        parts = name.split(".")
        if not parts or parts[0] != "decoder":
            continue
        if any(part in {"tokenizer", "detokenizer"} for part in parts):
            continue
        if module.weight.ndim != 2:
            continue
        yield name, module


def _apply_entries_to_model(
    model: nn.Module,
    entries: dict[str, dict[str, torch.Tensor]],
    *,
    skip_trainable: bool = False,
) -> int:
    """Install INT8 weights, scale buffers, and patched forwards."""

    patched = 0
    modules = dict(model.named_modules())
    for name, entry in entries.items():
        module = modules.get(name)
        if not isinstance(module, nn.Linear):
            continue
        if skip_trainable and module.weight.requires_grad:
            continue
        weight = entry.get("weight")
        scale = entry.get("scale_weight")
        group_size = entry.get("convrot_groupsize")
        if not isinstance(weight, torch.Tensor) or not isinstance(scale, torch.Tensor):
            continue

        target_device = module.weight.device
        compute_dtype = module.weight.dtype
        module.weight = nn.Parameter(weight.to(target_device), requires_grad=False)
        module.register_buffer(
            "scale_weight", scale.to(device=target_device, dtype=torch.float32), persistent=True
        )
        module._int8_convrot_groupsize = (
            int(group_size.item()) if isinstance(group_size, torch.Tensor) else int(group_size or 0)
        )
        module._int8_convrot_dtype = compute_dtype
        module.forward = _int8_convrot_linear_forward.__get__(module, type(module))
        patched += 1
    return patched


def _int8_convrot_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Forward for INT8 ConvRot linears with fused-kernel fast path."""

    group_size = getattr(self, "_int8_convrot_groupsize", 0)
    out_dtype = x.dtype if x.dtype.is_floating_point else self._int8_convrot_dtype

    ck_linear = _comfy_kitchen_int8_linear()
    if ck_linear is not None and x.is_cuda:
        try:
            return ck_linear(
                x,
                self.weight,
                self.scale_weight,
                self.bias,
                out_dtype,
                bool(group_size),
                group_size or 256,
            )
        except Exception as exc:  # pragma: no cover - kernel edge cases
            logger.warning(
                "[int8_convrot] comfy-kitchen kernel failed ({}); switching to eager path",
                exc,
            )
            global _CK_INT8_LINEAR
            _CK_INT8_LINEAR = None

    return _eager_int8_linear(
        x,
        self.weight,
        self.scale_weight,
        self.bias,
        out_dtype,
        group_size,
    )


def _eager_int8_linear(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    group_size: int,
) -> torch.Tensor:
    """Pure-PyTorch INT8 ConvRot linear built on ``torch._int_mm``."""

    orig_shape = x.shape
    in_features = orig_shape[-1]
    out_features = weight_q.shape[0]

    if group_size:
        h = build_hadamard(group_size, device=x.device, dtype=x.dtype)
        x = rotate_activation(x, h, group_size)

    x_2d = x.reshape(-1, in_features)
    m = x_2d.shape[0]

    use_int_mm = (
        x.is_cuda
        and in_features % 8 == 0
        and out_features % 8 == 0
    )
    if use_int_mm:
        x_q, x_scale = quantize_int8_rowwise(x_2d)
        pad_m = 0
        if m < 32:
            pad_m = 32 - m
            x_q = F.pad(x_q, (0, 0, 0, pad_m))
        acc = torch._int_mm(x_q, weight_q.t())
        if pad_m:
            acc = acc[:m]
        result = acc.float() * (x_scale * weight_scale.reshape(1, -1))
    else:
        dequant = weight_q.to(torch.float32) * weight_scale
        result = torch.matmul(x_2d.to(torch.float32), dequant.t())

    result = result.to(out_dtype)
    if bias is not None:
        result = result + bias.to(device=result.device, dtype=result.dtype).reshape(1, -1)
    return result.reshape(*orig_shape[:-1], out_features)


def dequantize_entry_weight(
    weight_q: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Recover the original-basis weight from an INT8 ConvRot entry.

    The regular Hadamard is an involution (``H @ H == I``), so applying the
    same grouped rotation to the dequantized weight restores the original
    basis. Used for debugging/quality checks.
    """

    dequant = weight_q.to(torch.float32) * scale
    if group_size:
        h = build_hadamard(group_size, device=dequant.device, dtype=torch.float32)
        dequant = rotate_weight(dequant, h, group_size)
    return dequant.to(dtype)


def _cache_file_for_checkpoint(
    checkpoint_path: str | os.PathLike[str] | None,
    *,
    skip_trainable: bool = False,
) -> Path:
    """Return the cache file path for a checkpoint fingerprint."""

    variant = "int8_convrot_lora_skip_trainable" if skip_trainable else "int8_convrot"
    return cache_file_for_checkpoint(checkpoint_path, variant=variant)
