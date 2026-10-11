"""Argument parsing helpers shared by ACE-Step CLI entrypoints."""

from __future__ import annotations

import argparse

from loguru import logger

_QUANTIZATION_ALIASES = {
    "int8_convrot": "int8_convrot",
    "int8-convrot": "int8_convrot",
    "convrot": "int8_convrot",
    "int8_convrot_fast": "int8_convrot_fast",
    "int8-convrot-fast": "int8_convrot_fast",
    "int4": "int4_weight_only",
    "int4_weight_only": "int4_weight_only",
    "int8_weight_only": "int8_weight_only",
    "w8a8_dynamic": "w8a8_dynamic",
}
# FP8 DiT modes were removed; INT8 ConvRot replaces them with better quality and speed.
_REMOVED_QUANTIZATION_ALIASES = {
    "fp8_weight_only": "int8_convrot",
    "fp8_scaled": "int8_convrot",
}
_NONE_ALIASES = {"", "none", "null"}


def parse_quantization_arg(value: str | None) -> str | None:
    """Parse ``--quantization`` values from CLI input.

    Args:
        value: Raw CLI value.

    Returns:
        Canonical quantization method or ``None`` for disabled quantization.

    Raises:
        argparse.ArgumentTypeError: If the value is not supported.
    """
    if value is None:
        return None

    normalized = value.strip().lower()
    if normalized in _NONE_ALIASES:
        return None

    quantization = _QUANTIZATION_ALIASES.get(normalized)
    if quantization is not None:
        return quantization

    replacement = _REMOVED_QUANTIZATION_ALIASES.get(normalized)
    if replacement is not None:
        logger.warning(
            "--quantization {} was removed; using {} (prequantized INT8 ConvRot) instead.",
            normalized,
            replacement,
        )
        return replacement

    raise argparse.ArgumentTypeError(
        "Invalid quantization value. Use int8_convrot, int8_convrot_fast, int8_weight_only, "
        "int4_weight_only, w8a8_dynamic, or none."
    )
