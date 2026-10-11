"""Names of the prequantized INT8 ConvRot models (no heavy imports; safe for downloaders and UI)."""

from __future__ import annotations

from typing import Optional

# Quantization modes. Both load the same prequantized INT8 ConvRot weights;
# they differ only in how activations are quantized at run time.
INT8_CONVROT_QUANTIZATION = "int8_convrot"  # one scale per (row, 256-group): best quality
INT8_CONVROT_FAST_QUANTIZATION = "int8_convrot_fast"  # one scale per row: fastest
INT8_CONVROT_MODES = (INT8_CONVROT_QUANTIZATION, INT8_CONVROT_FAST_QUANTIZATION)

# Hugging Face repository holding the prequantized folders.
INT8_MODEL_REPO = "MonsterMMORPG/Wan_GGUF"

INT8_TURBO_DIT_MODEL = "ACEStep_1_5_XL_Turbo_INT8_ConvRot"
INT8_SFT_DIT_MODEL = "ACEStep_1_5_XL_SFT_INT8_ConvRot"
INT8_BASE_DIT_MODEL = "ACEStep_1_5_XL_Base_INT8_ConvRot"
INT8_DIT_MODEL_NAMES = (INT8_TURBO_DIT_MODEL, INT8_SFT_DIT_MODEL, INT8_BASE_DIT_MODEL)

# INT8 folder -> model-code variant under acestep/models/.
INT8_DIT_CODE_VARIANTS = {
    INT8_TURBO_DIT_MODEL: "xl_turbo",
    INT8_SFT_DIT_MODEL: "xl_sft",
    INT8_BASE_DIT_MODEL: "xl_base",
}

# Selected DiT model (BF16 premium names, ACE-Step source names, legacy names) -> INT8 folder.
DIT_INT8_MODELS = {
    "ACEStep_1_5_XL_Turbo_BF16": INT8_TURBO_DIT_MODEL,
    "ACEStep_1_5_XL_SFT_BF16": INT8_SFT_DIT_MODEL,
    "ACEStep_1_5_XL_Base_BF16": INT8_BASE_DIT_MODEL,
    "acestep-v15-xl-turbo": INT8_TURBO_DIT_MODEL,
    "acestep-v15-xl-sft": INT8_SFT_DIT_MODEL,
    "acestep-v15-xl-base": INT8_BASE_DIT_MODEL,
    "acestep-v15-xl-turbo-bf16": INT8_TURBO_DIT_MODEL,
    "acestep-v15-xl-sft-bf16": INT8_SFT_DIT_MODEL,
    "acestep-v15-xl-base-bf16": INT8_BASE_DIT_MODEL,
}

# INT8 folder -> its BF16 premium source name (for UI selection round trips).
INT8_TO_BF16_DIT_MODELS = {
    INT8_TURBO_DIT_MODEL: "ACEStep_1_5_XL_Turbo_BF16",
    INT8_SFT_DIT_MODEL: "ACEStep_1_5_XL_SFT_BF16",
    INT8_BASE_DIT_MODEL: "ACEStep_1_5_XL_Base_BF16",
}


def is_int8_convrot_mode(quantization: Optional[str]) -> bool:
    return str(quantization or "").strip().lower() in INT8_CONVROT_MODES


def is_int8_model_name(config_path: Optional[str]) -> bool:
    return _leaf(config_path) in INT8_DIT_MODEL_NAMES


def int8_model_name_for(config_path: Optional[str]) -> Optional[str]:
    """INT8 ConvRot folder for a selected DiT model, or ``None`` when there is none."""

    name = _leaf(config_path)
    if name in INT8_DIT_MODEL_NAMES:
        return name
    return DIT_INT8_MODELS.get(name)


def _leaf(config_path: Optional[str]) -> str:
    return str(config_path or "").strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
