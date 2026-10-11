"""INT8 ConvRot frozen base weights for LoRA training.

Replaces the weights of frozen DiT ``nn.Linear`` modules with INT8 ConvRot
codes (rotated, one fp32 scale per output row) to roughly halve their VRAM.
The forward dequantizes into a call-local BF16 weight; the autograd function
keeps only the INT8 codes for the backward pass and dequantizes again there,
so no full-precision weight copy lives across the step. Trainable modules
(LoRA adapters) are untouched.
"""

from __future__ import annotations

from typing import Iterator

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from .convrot_int8 import GROUP_SIZE, dequantize_weight, quantize_weight


class _Int8BaseLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, scale, bias, group_size):
        weight = dequantize_weight(q, scale, group_size, dtype=x.dtype)
        ctx.save_for_backward(q, scale)
        ctx.group_size = group_size
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        q, scale = ctx.saved_tensors
        weight = dequantize_weight(q, scale, ctx.group_size, dtype=grad_output.dtype)
        grad_input = grad_output.matmul(weight)
        return grad_input, None, None, None, None


def _int8_base_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    q = self.int8_weight
    scale = self.int8_weight_scale
    if q.device != x.device:
        q = q.to(x.device)
        scale = scale.to(x.device)
    bias = self.bias
    if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
        bias = bias.to(device=x.device, dtype=x.dtype)
    if torch.is_grad_enabled() and x.requires_grad:
        return _Int8BaseLinearFunction.apply(x, q, scale, bias, self.int8_group_size)
    return F.linear(x, dequantize_weight(q, scale, self.int8_group_size, dtype=x.dtype), bias)


def iter_frozen_decoder_linears(model: nn.Module) -> Iterator[tuple[str, nn.Linear]]:
    """Frozen decoder Linear modules (excluding the audio tokenizer paths) with K divisible by 256."""

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or getattr(module, "int8_weight", None) is not None:
            continue
        parts = name.split(".")
        if "decoder" not in parts or any(part in {"tokenizer", "detokenizer"} for part in parts):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.requires_grad:
            continue
        if not weight.is_floating_point() or weight.shape[1] % GROUP_SIZE:
            continue
        yield name, module


@torch.no_grad()
def apply_int8_convrot_base(model: nn.Module, device: str | torch.device, method: str = "mse") -> int:
    """Quantize frozen decoder Linear weights in place; returns the number of layers converted."""

    target = torch.device(device if str(device) != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    converted = 0
    for name, module in list(iter_frozen_decoder_linears(model)):
        weight = module.weight
        q, scale = quantize_weight(weight.detach(), method=method, group_size=GROUP_SIZE, device=target)
        module.register_buffer("int8_weight", q.to(weight.device), persistent=False)
        module.register_buffer("int8_weight_scale", scale.to(weight.device), persistent=False)
        module.int8_group_size = GROUP_SIZE
        # Keep a 0-element placeholder so code that inspects ``module.weight`` keeps working.
        module.weight = nn.Parameter(torch.empty(0, device=weight.device, dtype=weight.dtype), requires_grad=False)
        module.forward = _int8_base_forward.__get__(module, type(module))
        converted += 1
        if target.type == "cuda":
            torch.cuda.empty_cache()
    logger.info("[training_int8] Converted {} frozen decoder Linear layers to INT8 ConvRot", converted)
    return converted
