"""INT8 ConvRot cache for SAM-Audio linear weights.

Same rotation-based INT8 scheme as the DiT implementation in
``acestep.core.generation.handler.int8_convrot_quantization`` — a grouped
regular-Hadamard rotation along the input features followed by row-wise INT8
quantization — applied to the SAM-Audio transformer linears that carry most of
the model's VRAM.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger

from acestep.core.generation.handler.fp8_scaled_cache import (
    cache_file_for_checkpoint,
    load_cached_entries,
    save_cached_entries,
)
from acestep.core.generation.handler.int8_convrot_quantization import (
    _int8_convrot_linear_forward,
    build_hadamard,
    pick_group_size,
    quantize_int8_rowwise,
    rotate_weight,
)

_TARGET_PREFIXES = ("transformer", "proj", "memory_proj")


def apply_sam_int8_convrot(
    model: nn.Module,
    *,
    checkpoint_path: str | os.PathLike[str] | None,
    device: str | torch.device,
) -> None:
    """Apply cached INT8 ConvRot to SAM-Audio transformer linears."""

    if not hasattr(torch, "_int_mm"):
        raise RuntimeError("INT8 ConvRot requires PyTorch torch._int_mm support.")
    cache_file = _cache_file(checkpoint_path)
    entries = load_cached_entries(cache_file)
    if entries is None:
        entries = _build_entries(model, device)
        save_cached_entries(cache_file, entries)
    patched = _apply_entries(model, entries)
    logger.info("[sam_audio_int8_convrot] Applied INT8 ConvRot to {} Linear layers", patched)


def _build_entries(
    model: nn.Module,
    device: str | torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build CPU INT8 ConvRot cache entries for target linears."""

    calc_device = _resolve_calc_device(device)
    entries: dict[str, dict[str, torch.Tensor]] = {}
    rotated = 0
    for name, module in _iter_target_linears(model):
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
        "[sam_audio_int8_convrot] Quantized {} Linear layers ({} rotated)",
        len(entries),
        rotated,
    )
    return entries


def _iter_target_linears(model: nn.Module):
    """Yield SAM-Audio Linear modules that carry most model VRAM."""

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or module.weight.ndim != 2:
            continue
        if name.startswith(_TARGET_PREFIXES):
            yield name, module


def _apply_entries(model: nn.Module, entries: dict[str, dict[str, torch.Tensor]]) -> int:
    """Install INT8 weights, scales, and patched forwards."""

    patched = 0
    modules = dict(model.named_modules())
    for name, entry in entries.items():
        module = modules.get(name)
        if not isinstance(module, nn.Linear):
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


def _resolve_calc_device(device: str | torch.device) -> torch.device:
    """Return CUDA for auto when available, otherwise CPU."""

    requested = torch.device(device if str(device) != "auto" else "cuda")
    if requested.type == "cuda" and torch.cuda.is_available():
        return requested
    return torch.device("cpu")


def _cache_file(checkpoint_path: str | os.PathLike[str] | None) -> Path:
    """Return a SAM-specific INT8 ConvRot cache file path."""

    return cache_file_for_checkpoint(checkpoint_path, variant="sam_audio_int8_convrot")
