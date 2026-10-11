"""INT8 ConvRot layers, weight quantization and checkpoint markers.

On-disk layout (ComfyUI ``int8_tensorwise`` + ``convrot`` convention, so the
same tensors are readable by ComfyUI-style tooling):

* ``<layer>.weight``       int8 ``[N, K]``, the weight rotated by the block
  Hadamard matrix along K (``W @ H``) and quantized per output row;
* ``<layer>.weight_scale`` fp32 ``[N]``, one scale per output row;
* ``<layer>.comfy_quant``  uint8 JSON marker ``{"format": "int8_tensorwise",
  "convrot": true, "convrot_groupsize": 256}``.

Runtime: ``W8A8`` quantizes activations per (row, 256-group) and runs the
Triton INT8 GEMM (NVIDIA SM 8.0+); every other device runs an exact
weight-only path (dequantized rotated weight, rotated activation).
"""

from __future__ import annotations

import json
import math
import threading
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch import nn

COMFY_FORMAT = "int8_tensorwise"
GROUP_SIZE = 256

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_HADAMARD_LOCK = threading.Lock()


def hadamard(size: int = GROUP_SIZE, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized regular (H4 Kronecker) Hadamard matrix; symmetric and orthogonal."""

    key = (int(size), str(torch.device(device)), dtype)
    with _HADAMARD_LOCK, torch.inference_mode(False):
        cached = _HADAMARD_CACHE.get(key)
        if cached is not None:
            return cached
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
        matrix = h4
        while matrix.shape[0] < size:
            matrix = torch.kron(matrix, h4)
        if matrix.shape[0] != size:
            raise ValueError(f"Regular Hadamard size must be a power of four, got {size}")
        matrix = (matrix / math.sqrt(size)).to(device=device, dtype=dtype)
        _HADAMARD_CACHE[key] = matrix
        return matrix


def rotate_last_dim(x: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """``x @ H_block`` along the last dimension (also rotates a Linear weight along K)."""

    shape = x.shape
    if shape[-1] % group_size:
        raise ValueError(f"Last dimension {shape[-1]} is not divisible by {group_size}")
    h = hadamard(group_size, x.device, x.dtype)
    return torch.matmul(x.reshape(-1, shape[-1] // group_size, group_size), h).reshape(shape)


def comfy_quant_marker(group_size: int = GROUP_SIZE) -> torch.Tensor:
    payload = json.dumps({"format": COMFY_FORMAT, "convrot": True, "convrot_groupsize": int(group_size)}).encode("utf-8")
    return torch.tensor(list(payload), dtype=torch.uint8)


def parse_comfy_marker(value: torch.Tensor) -> dict[str, Any] | None:
    try:
        return json.loads(bytes(value.detach().cpu().reshape(-1).to(torch.uint8).tolist()).decode("utf-8"))
    except (TypeError, ValueError, UnicodeDecodeError):
        return None


# ---------------------------------------------------------------------------
# weight quantization (offline conversion and on-the-fly training bases)
# ---------------------------------------------------------------------------

@torch.no_grad()
def mse_clip_quantize(rotated: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row INT8 with a three-stage MSE clip search (clip ratio 0.5-1.0)."""

    absmax = rotated.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    best_alpha = torch.ones_like(absmax)
    best_mse = torch.full_like(absmax, float("inf"))

    def search(values: torch.Tensor, centered: bool) -> None:
        nonlocal best_alpha, best_mse
        center = best_alpha.clone() if centered else torch.zeros_like(best_alpha)
        for delta in values.unbind():
            alpha = (center + delta).clamp(0.5, 1.0)
            scale = (absmax * alpha / 127.0).clamp_min(1e-30)
            q = (rotated / scale).round().clamp(-127, 127)
            mse = (q * scale - rotated).square().mean(dim=1, keepdim=True)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_alpha = torch.where(better, alpha, best_alpha)

    search(torch.linspace(0.60, 1.00, 41, device=rotated.device), False)
    search(torch.linspace(-0.012, 0.012, 25, device=rotated.device), True)
    search(torch.linspace(-0.001, 0.001, 21, device=rotated.device), True)
    scale = (absmax * best_alpha / 127.0).clamp_min(1e-30)
    q = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.reshape(-1).float()


@torch.no_grad()
def quantize_weight(
    weight: torch.Tensor,
    *,
    method: str = "mse",
    group_size: int = GROUP_SIZE,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a Linear-layout ``[N, K]`` weight and quantize it per output row.

    Returns ``(int8 [N, K], fp32 scale [N])`` on ``device`` (default: the weight's device).
    """

    target = torch.device(device) if device is not None else weight.device
    rotated = rotate_last_dim(weight.to(device=target, dtype=torch.float32), group_size)
    if method == "mse":
        return mse_clip_quantize(rotated)
    if method != "absmax":
        raise ValueError(f"Unknown weight quantization method: {method}")
    scale = (rotated.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    q = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.reshape(-1).float()


@torch.no_grad()
def dequantize_weight(q: torch.Tensor, scale: torch.Tensor, group_size: int = GROUP_SIZE, dtype=torch.float32) -> torch.Tensor:
    """Original-basis ``[N, K]`` weight from rotated INT8 codes (H is its own inverse)."""

    rotated = q.float() * scale.float().reshape(-1, 1)
    return rotate_last_dim(rotated, group_size).to(dtype)


# ---------------------------------------------------------------------------
# runtime layers
# ---------------------------------------------------------------------------

ACT_NONE = 0
ACT_SWIGLU = 1


_KERNELS_BY_DEVICE: dict[int, Any] = {}


def _kernels_for(device: torch.device):
    """The Triton kernel module when it can run on ``device``, else ``None`` (cached per GPU)."""

    if device.type != "cuda":
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _KERNELS_BY_DEVICE:
        try:
            from acestep.quant import convrot_kernels as kernels

            _KERNELS_BY_DEVICE[index] = kernels if kernels.kernels_supported(torch.device("cuda", index)) else None
        except Exception:  # Triton missing or broken: the exact fallback still works
            _KERNELS_BY_DEVICE[index] = None
    return _KERNELS_BY_DEVICE[index]


class ConvRotInt8Linear(nn.Module):
    """Linear layer with INT8 ConvRot weights.

    ``mode="w8a8"`` runs dynamic INT8 activations through the Triton GEMM where
    supported; ``mode="w8a16"`` always uses the weight-only path (used for
    layers that run once per generation, where activation quantization would
    only add error). ``act=ACT_SWIGLU`` makes the layer consume a fused
    ``[..., 2K]`` gate|up input and apply ``silu(gate) * up`` first.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        mode: str = "w8a8",
        act: int = ACT_NONE,
        group_size: int = GROUP_SIZE,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("w8a8", "w8a16"):
            raise ValueError(f"mode must be 'w8a8' or 'w8a16', got {mode!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.mode = mode
        self.act = int(act)
        # Dynamic activation scales: one per (row, 256-group) or one per row.
        self.group_scales = True
        self._hadamards: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self.register_buffer("weight", torch.empty((self.out_features, self.in_features), device=device, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty((self.out_features,), device=device, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype or torch.bfloat16), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    # Moving the model with ``.to(dtype)`` must never cast the codes or scales.
    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        protected = {name: self._buffers[name] for name in ("weight", "weight_scale") if self._buffers.get(name) is not None}
        for name in protected:
            self._buffers[name] = None
        try:
            super()._apply(fn, recurse=recurse)
        finally:
            for name, value in protected.items():
                if value.is_meta:
                    self._buffers[name] = value
                    continue
                destination = fn(torch.empty(0, device=value.device, dtype=value.dtype)).device
                self._buffers[name] = value.to(device=destination)
        return self

    @classmethod
    def from_quantized(cls, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None, **kwargs) -> "ConvRotInt8Linear":
        layer = cls(q.shape[1], q.shape[0], bias=bias is not None, device="meta", **kwargs)
        layer._buffers["weight"] = q.to(torch.int8).contiguous()
        layer._buffers["weight_scale"] = scale.reshape(-1).to(torch.float32).contiguous()
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        return layer

    def _swiglu(self, x: torch.Tensor) -> torch.Tensor:
        k = x.shape[-1] // 2
        return F.silu(x[..., :k]) * x[..., k:]

    def _hadamard(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        matrix = self._hadamards.get(key)
        if matrix is None:
            matrix = hadamard(self.group_size, device, dtype)
            self._hadamards[key] = matrix
        return matrix

    def _weight_only(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        if self.act == ACT_SWIGLU:
            x = self._swiglu(x)
        if x.dtype != dtype:
            x = x.to(dtype)
        shape = x.shape
        group = self.group_size
        x_rot = torch.matmul(x.reshape(-1, shape[-1] // group, group), self._hadamard(x.device, dtype)).reshape(shape)
        # One fused kernel: int8 * fp32 scale computed in fp32, written once in the compute dtype.
        w = torch.empty(self.weight.shape, device=self.weight.device, dtype=dtype)
        torch.mul(self.weight, self.weight_scale[:, None], out=w)
        bias = self.bias
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype)
        return F.linear(x_rot, w, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = self.in_features * (2 if self.act == ACT_SWIGLU else 1)
        if x.shape[-1] != expected:
            raise ValueError(f"Expected input width {expected}, got {x.shape[-1]}")
        # Behave like nn.Linear under autocast: compute in the autocast dtype.
        if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
            autocast_dtype = torch.get_autocast_dtype(x.device.type)
            if x.dtype != autocast_dtype:
                x = x.to(autocast_dtype)
        if self.mode == "w8a8" and not torch.is_grad_enabled() and self.weight.device == x.device:
            kernels = _kernels_for(x.device)
            if kernels is not None and x.dtype in (torch.bfloat16, torch.float16):
                return kernels.convrot_linear(
                    x, self.weight, self.weight_scale, bias=self.bias, act=self.act, group_scales=self.group_scales
                )
        return self._weight_only(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
            f"mode={self.mode}, act={'swiglu' if self.act == ACT_SWIGLU else 'none'}, group_size={self.group_size}, "
            f"activation_scales={'group' if self.group_scales else 'row'}"
        )


class FusedProjection(nn.Module):
    """One INT8 GEMM serving several projections of the same input (q/k/v).

    The attention code calls ``q_proj(x)``, ``k_proj(x)`` and ``v_proj(x)`` in
    turn with the same tensor; the first call computes the concatenated output
    once and the slices are served from a one-entry cache keyed by the input
    tensor's identity and version.
    """

    def __init__(self, fused: ConvRotInt8Linear, split_sizes: list[int]) -> None:
        super().__init__()
        self.fused = fused
        self.split_sizes = [int(s) for s in split_sizes]
        self._cache_input: torch.Tensor | None = None
        self._cache_version = -1
        self._cache_outputs: tuple[torch.Tensor, ...] | None = None
        self._served = 0

    def outputs_for(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self._cache_input is x and self._cache_version == x._version and self._cache_outputs is not None:
            return self._cache_outputs
        y = self.fused(x)
        self._cache_outputs = tuple(torch.split(y, self.split_sizes, dim=-1))
        self._cache_input = x
        self._cache_version = x._version
        self._served = 0
        return self._cache_outputs

    def served(self) -> None:
        self._served += 1
        if self._served >= len(self.split_sizes):
            self._cache_input = None
            self._cache_outputs = None


class ProjectionSlice(nn.Module):
    """``q_proj``/``k_proj``/``v_proj`` stand-in returning one slice of a FusedProjection."""

    def __init__(self, parent: FusedProjection, index: int) -> None:
        super().__init__()
        # Not registered as a child: the fused weights belong to the attention module.
        object.__setattr__(self, "_parent", parent)
        self.index = int(index)
        self.out_features = parent.split_sizes[self.index]
        self.in_features = parent.fused.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parent = self._parent
        out = parent.outputs_for(x)[self.index]
        parent.served()
        return out


class ConvRotSwiGLUMLP(nn.Module):
    """``down(silu(gate(x)) * up(x))`` as two INT8 GEMMs (fused gate|up, SwiGLU fused into down)."""

    def __init__(self, gate_up: ConvRotInt8Linear, down: ConvRotInt8Linear) -> None:
        super().__init__()
        self.gate_up_proj = gate_up
        self.down_proj = down
        self.down_proj.act = ACT_SWIGLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.gate_up_proj(x))


def set_activation_scales(module: nn.Module, group_scales: bool) -> int:
    """Switch every INT8 layer of ``module`` between group and row activation scales."""

    count = 0
    for _, layer in iter_int8_layers(module):
        layer.group_scales = bool(group_scales)
        count += 1
    return count


def iter_int8_layers(module: nn.Module):
    for name, child in module.named_modules():
        if isinstance(child, ConvRotInt8Linear):
            yield name, child


def int8_storage_bytes(module: nn.Module) -> int:
    return sum(layer.weight.numel() + layer.weight_scale.numel() * 4 for _, layer in iter_int8_layers(module))


def summarize_markers(tensors: Mapping[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Map layer base names to their parsed ``.comfy_quant`` markers."""

    plan: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        if key.endswith(".comfy_quant"):
            parsed = parse_comfy_marker(value)
            if parsed and parsed.get("format") == COMFY_FORMAT:
                plan[key[: -len(".comfy_quant")]] = parsed
    return plan
