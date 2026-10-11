"""Quantization selection helpers shared by Gradio generation handlers."""

from __future__ import annotations

from typing import Any

from loguru import logger

from acestep.quant.names import INT8_CONVROT_FAST_QUANTIZATION, INT8_CONVROT_QUANTIZATION


QUANTIZATION_CHOICES = [
    ("Disabled (BF16)", "none"),
    ("INT8 ConvRot - best quality (prequantized, about 2x faster)", INT8_CONVROT_QUANTIZATION),
    ("INT8 ConvRot - fastest (prequantized, about 2.3x faster)", INT8_CONVROT_FAST_QUANTIZATION),
    ("INT8 weight-only (torchao)", "int8_weight_only"),
    ("INT4 weight-only (experimental)", "int4_weight_only"),
    ("W8A8 dynamic (torchao)", "w8a8_dynamic"),
]

# Removed modes stored in older presets, settings and generation metadata.
LEGACY_QUANTIZATION_VALUES = {
    "fp8_scaled": INT8_CONVROT_QUANTIZATION,
    "fp8_weight_only": INT8_CONVROT_QUANTIZATION,
}


def default_quantization_value(value: Any) -> str:
    """Normalize a persisted/default quantization value for a dropdown."""

    if value in (None, False, "", "none", "null"):
        return "none"
    if value is True:
        return INT8_CONVROT_QUANTIZATION
    normalized = str(value).strip().lower()
    normalized = LEGACY_QUANTIZATION_VALUES.get(normalized, normalized)
    allowed = {choice_value for _, choice_value in QUANTIZATION_CHOICES}
    return normalized if normalized in allowed else "none"


def select_quantization_value(selection: Any, *, device: str) -> str | None:
    """Return the canonical backend quantization value for a UI selection."""

    value = default_quantization_value(selection)
    if value == "none":
        return None
    if value != "int8_weight_only":
        return value
    if device not in {"auto", "cuda"}:
        return value

    try:
        import torch
    except ImportError:
        return value

    try:
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major < 7:
                logger.info(
                    "Pre-Ampere CUDA detected: using w8a8_dynamic quantization for stability"
                )
                return "w8a8_dynamic"
    except Exception:
        return value
    return value
