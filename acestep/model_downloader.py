"""
ACE-Step Model Downloader

This module provides functionality to download models from HuggingFace Hub or ModelScope.
It supports automatic downloading when models are not found locally,
with intelligent fallback between download sources. Premium bundle components
are fetched with the installer's HF_model_downloader.py when it is installed
next to the app folder.
"""

import os
import sys
import hashlib
import shutil
import argparse
from typing import Callable, Optional, List, Dict, Tuple, Sequence
from pathlib import Path

from loguru import logger

from acestep.hf_model_downloader_bridge import (
    HF_MODEL_DOWNLOADER_FILENAME,
    run_hf_model_downloader,
)
from acestep.quant.names import (
    INT8_BASE_DIT_MODEL,
    INT8_DIT_CODE_VARIANTS,
    INT8_DIT_MODEL_NAMES,
    INT8_MODEL_REPO,
    INT8_SFT_DIT_MODEL,
    INT8_TURBO_DIT_MODEL,
)


DEFAULT_MODEL_DIRNAME = "models"
SOURCE_PREMIUM_DIT_MODEL = "acestep-v15-xl-sft"
SOURCE_TURBO_DIT_MODEL = "acestep-v15-xl-turbo"
SOURCE_BASE_DIT_MODEL = "acestep-v15-xl-base"
LEGACY_BF16_PREMIUM_DIT_MODEL = "acestep-v15-xl-sft-bf16"
LEGACY_BF16_TURBO_DIT_MODEL = "acestep-v15-xl-turbo-bf16"
LEGACY_BF16_BASE_DIT_MODEL = "acestep-v15-xl-base-bf16"
DEFAULT_PREMIUM_DIT_MODEL = "ACEStep_1_5_XL_SFT_BF16"
DEFAULT_TURBO_DIT_MODEL = "ACEStep_1_5_XL_Turbo_BF16"
DEFAULT_BASE_DIT_MODEL = "ACEStep_1_5_XL_Base_BF16"
MAIN_MODEL_REPO = "ACE-Step/Ace-Step1.5"
DEFAULT_SMALL_LM_MODEL = "acestep-5Hz-lm-0.6B"
DEFAULT_LM_MODEL = "acestep-5Hz-lm-1.7B"
DEFAULT_LARGE_LM_MODEL = "acestep-5Hz-lm-4B"
DIFFPITCHER_MODEL_REPO = "MonsterMMORPG/Wan_GGUF"
DIFFPITCHER_MODEL_FILES = [
    "Diff-Pitcher_bigvgan_24khz_100band.safetensors",
    "Diff-Pitcher_transformer_pitch_360.safetensors",
    "Diff-Pitcher_world_fixed_40.safetensors",
]
SHARED_MAIN_MODEL_COMPONENTS = [
    "vae",
    "Qwen3-Embedding-0.6B",
    DEFAULT_LM_MODEL,
]
PRESET_LM_MODEL_COMPONENTS = [
    DEFAULT_SMALL_LM_MODEL,
    DEFAULT_LARGE_LM_MODEL,
]
BUNDLED_LM_MODEL_COMPONENTS = [
    DEFAULT_LM_MODEL,
    *PRESET_LM_MODEL_COMPONENTS,
]
MAIN_DIT_MODEL_COMPONENTS = [
    DEFAULT_PREMIUM_DIT_MODEL,
    DEFAULT_TURBO_DIT_MODEL,
    DEFAULT_BASE_DIT_MODEL,
]
MAIN_MODEL_COMPONENTS = [
    *SHARED_MAIN_MODEL_COMPONENTS,
    *PRESET_LM_MODEL_COMPONENTS,
    *MAIN_DIT_MODEL_COMPONENTS,
]
# Prequantized INT8 ConvRot versions of the premium DiT models (used by the
# "INT8 ConvRot" DiT quantization modes; they do not need the BF16 weights).
INT8_DIT_MODEL_COMPONENTS = list(INT8_DIT_MODEL_NAMES)
GENERATED_BF16_DIT_SOURCE_MODELS = {
    DEFAULT_BASE_DIT_MODEL: SOURCE_BASE_DIT_MODEL,
    DEFAULT_PREMIUM_DIT_MODEL: SOURCE_PREMIUM_DIT_MODEL,
    DEFAULT_TURBO_DIT_MODEL: SOURCE_TURBO_DIT_MODEL,
    LEGACY_BF16_BASE_DIT_MODEL: SOURCE_BASE_DIT_MODEL,
    LEGACY_BF16_PREMIUM_DIT_MODEL: SOURCE_PREMIUM_DIT_MODEL,
    LEGACY_BF16_TURBO_DIT_MODEL: SOURCE_TURBO_DIT_MODEL,
}
DIFFPITCHER_DOWNLOAD_KEY = "diffpitcher"
# Premium components fetched with the installer's HF_model_downloader.py; the
# names match its download targets. Requesting a DiT downloads its full bundle
# (shared runtime, bundled LMs and that DiT), like the installer does.
INSTALLER_DOWNLOAD_MODEL_KEYS = frozenset(
    {
        *SHARED_MAIN_MODEL_COMPONENTS,
        *PRESET_LM_MODEL_COMPONENTS,
        *MAIN_DIT_MODEL_COMPONENTS,
        *INT8_DIT_MODEL_COMPONENTS,
        DIFFPITCHER_DOWNLOAD_KEY,
    }
)
MODEL_WEIGHT_FILENAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "diffusion_pytorch_model.safetensors",
    "diffusion_pytorch_model.safetensors.index.json",
    "diffusion_pytorch_model.bin",
    "diffusion_pytorch_model.bin.index.json",
)


# =============================================================================
# Model Code File Sync (GitHub repo -> checkpoint directories)
# =============================================================================

# Mapping from checkpoint directory name to source model variant in acestep/models/
_CHECKPOINT_TO_VARIANT: Dict[str, str] = {
    "acestep-v15-turbo": "turbo",
    "acestep-v15-sft": "sft",
    "acestep-v15-base": "base",
    # SFT variants (base-SFT uses the same model code as SFT)
    "acestep-v15-base-sft-fix-inst": "sft",
    # Turbo variants all share the turbo model code
    "acestep-v15-turbo-shift1": "turbo",
    "acestep-v15-turbo-shift3": "turbo",
    "acestep-v15-turbo-continuous": "turbo",
    "acestep-v15-turbo-fix-inst-shift3": "turbo",
    "acestep-v15-turbo-fix-inst-shift-continuous": "turbo",
    "acestep-v15-turbo-fix-inst-shift-dynamic": "turbo",
    "acestep-v15-turbo-rl": "turbo",
    # XL (4B DiT) variants have their own model code under acestep/models/xl_*/
    SOURCE_BASE_DIT_MODEL: "xl_base",
    SOURCE_PREMIUM_DIT_MODEL: "xl_sft",
    SOURCE_TURBO_DIT_MODEL: "xl_turbo",
    DEFAULT_BASE_DIT_MODEL: "xl_base",
    DEFAULT_PREMIUM_DIT_MODEL: "xl_sft",
    DEFAULT_TURBO_DIT_MODEL: "xl_turbo",
    LEGACY_BF16_BASE_DIT_MODEL: "xl_base",
    LEGACY_BF16_PREMIUM_DIT_MODEL: "xl_sft",
    LEGACY_BF16_TURBO_DIT_MODEL: "xl_turbo",
    # Prequantized INT8 ConvRot folders run the same XL model code.
    **INT8_DIT_CODE_VARIANTS,
}


def _get_models_source_dir() -> Path:
    """Get the acestep/models/ directory (authoritative source for model code)."""
    return Path(__file__).resolve().parent / "models"


def _file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file's contents."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_code_mismatch(model_name: str, checkpoints_dir) -> List[str]:
    """
    Compare .py files in acestep/models/{variant}/ with those in the checkpoint directory.

    Args:
        model_name: Checkpoint directory name (e.g. "acestep-v15-turbo")
        checkpoints_dir: Path to the checkpoints root directory

    Returns:
        List of filenames that differ (empty list if all match or model_name is unknown)
    """
    variant = _CHECKPOINT_TO_VARIANT.get(model_name)
    if variant is None:
        return []

    source_dir = _get_models_source_dir() / variant
    if not source_dir.exists():
        return []

    if isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)
    target_dir = checkpoints_dir / model_name

    mismatched = []
    for src_file in source_dir.glob("*.py"):
        if src_file.name == "__init__.py":
            continue
        dst_file = target_dir / src_file.name
        if not dst_file.exists():
            mismatched.append(src_file.name)
        elif _file_hash(src_file) != _file_hash(dst_file):
            mismatched.append(src_file.name)

    return mismatched


def _sync_model_code_files(model_name: str, checkpoints_dir) -> List[str]:
    """
    Copy .py files from acestep/models/{variant}/ into the checkpoint directory,
    overwriting the HuggingFace-downloaded versions.

    Args:
        model_name: Checkpoint directory name (e.g. "acestep-v15-turbo")
        checkpoints_dir: Path to the checkpoints root directory

    Returns:
        List of filenames that were synced (empty if model_name is unknown or no source)
    """
    variant = _CHECKPOINT_TO_VARIANT.get(model_name)
    if variant is None:
        return []

    source_dir = _get_models_source_dir() / variant
    if not source_dir.exists():
        logger.warning(f"[Model Sync] Source directory not found: {source_dir}")
        return []

    if isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)
    target_dir = checkpoints_dir / model_name
    if not target_dir.exists():
        logger.warning(f"[Model Sync] Target directory not found: {target_dir}")
        return []

    synced = []
    for src_file in source_dir.glob("*.py"):
        if src_file.name == "__init__.py":
            continue
        dst_file = target_dir / src_file.name
        shutil.copy2(src_file, dst_file)
        synced.append(src_file.name)
        logger.debug(f"[Model Sync] Synced {src_file.name} -> {dst_file}")

    return synced


# =============================================================================
# Network Detection & Smart Download
# =============================================================================


def _download_with_installer_downloader(
    model_keys: Sequence[str],
    checkpoints_dir: Path,
) -> Optional[Tuple[bool, str]]:
    """Download premium components with the installer's ``HF_model_downloader.py``.

    Args:
        model_keys: Components to download; each must be an installer target.
        checkpoints_dir: Model directory that receives the files.

    Returns:
        ``None`` when a key is not an installer target or the script is not
        installed next to the app (callers then use their own download path),
        otherwise ``(success, message)``.
    """
    keys = list(model_keys)
    if not keys or any(key not in INSTALLER_DOWNLOAD_MODEL_KEYS for key in keys):
        return None
    return run_hf_model_downloader(keys, checkpoints_dir)


def _installer_download_result(
    result: Tuple[bool, str],
    is_ready: Callable[[], bool],
    ready_message: str,
) -> Tuple[bool, str]:
    """Confirm on disk that an installer download produced the expected files."""
    success, message = result
    if not success:
        return False, message
    if not is_ready():
        return False, f"{message}, but the expected model files are still missing."
    return True, ready_message


def _build_component_allow_patterns(components: Sequence[str]) -> List[str]:
    """Build recursive snapshot patterns for component subdirectories."""
    patterns: List[str] = []
    for component in components:
        patterns.append(f"{component}/*")
        patterns.append(f"{component}/**")
    return patterns

def _can_access_google(timeout: float = 3.0) -> bool:
    """
    Check if Google is accessible (to determine HuggingFace vs ModelScope).

    Args:
        timeout: Connection timeout in seconds

    Returns:
        True if Google is accessible, False otherwise
    """
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(("www.google.com", 443))
        return True
    except (socket.timeout, socket.error, OSError):
        return False
    finally:
        sock.close()


def _download_from_huggingface_internal(
    repo_id: str,
    local_dir: Path,
    token: Optional[str] = None,
    allow_patterns: Optional[Sequence[str]] = None,
) -> None:
    """
    Internal function to download from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repository ID (e.g., "ACE-Step/Ace-Step1.5")
        local_dir: Local directory to save the model
        token: HuggingFace token for private repos (optional)

    Raises:
        Exception: If download fails
    """
    from huggingface_hub import snapshot_download

    logger.info(f"[Model Download] Downloading from HuggingFace: {repo_id} -> {local_dir}")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=token,
        allow_patterns=list(allow_patterns) if allow_patterns else None,
    )


def _download_from_modelscope_internal(
    repo_id: str,
    local_dir: Path,
    allow_patterns: Optional[Sequence[str]] = None,
) -> None:
    """
    Internal function to download from ModelScope.

    Args:
        repo_id: ModelScope repository ID (e.g., "ACE-Step/Ace-Step1.5")
        local_dir: Local directory to save the model

    Raises:
        Exception: If download fails
    """
    from modelscope import snapshot_download

    logger.info(f"[Model Download] Downloading from ModelScope: {repo_id} -> {local_dir}")

    snapshot_download(
        model_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=list(allow_patterns) if allow_patterns else None,
    )


def _smart_download(
    repo_id: str,
    local_dir: Path,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
    allow_patterns: Optional[Sequence[str]] = None,
) -> Tuple[bool, str]:
    """
    Smart download with automatic fallback between HuggingFace and ModelScope.

    Automatically detects network environment and chooses the best download source.
    If the primary source fails, automatically falls back to the alternative.

    Args:
        repo_id: Repository ID (same format for both HF and ModelScope)
        local_dir: Local directory to save the model
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    # Ensure directory exists
    local_dir.mkdir(parents=True, exist_ok=True)

    # Determine primary source
    if prefer_source == "huggingface":
        use_huggingface_first = True
        logger.info("[Model Download] User preference: HuggingFace Hub")
    elif prefer_source == "modelscope":
        use_huggingface_first = False
        logger.info("[Model Download] User preference: ModelScope")
    else:
        # Auto-detect network environment
        can_access_google = _can_access_google()
        use_huggingface_first = can_access_google
        logger.info(f"[Model Download] Auto-detected: {'HuggingFace Hub' if can_access_google else 'ModelScope'}")

    if use_huggingface_first:
        logger.info("[Model Download] Using HuggingFace Hub...")
        try:
            _download_from_huggingface_internal(
                repo_id,
                local_dir,
                token,
                allow_patterns=allow_patterns,
            )
            return True, f"Successfully downloaded from HuggingFace: {repo_id}"
        except Exception as e:
            logger.warning(f"[Model Download] HuggingFace download failed: {e}")
            logger.info("[Model Download] Falling back to ModelScope...")
            try:
                _download_from_modelscope_internal(
                    repo_id,
                    local_dir,
                    allow_patterns=allow_patterns,
                )
                return True, f"Successfully downloaded from ModelScope: {repo_id}"
            except Exception as e2:
                error_msg = f"Both HuggingFace and ModelScope downloads failed. HF: {e}, MS: {e2}"
                logger.error(error_msg)
                return False, error_msg
    else:
        logger.info("[Model Download] Using ModelScope...")
        try:
            _download_from_modelscope_internal(
                repo_id,
                local_dir,
                allow_patterns=allow_patterns,
            )
            return True, f"Successfully downloaded from ModelScope: {repo_id}"
        except Exception as e:
            logger.warning(f"[Model Download] ModelScope download failed: {e}")
            logger.info("[Model Download] Falling back to HuggingFace Hub...")
            try:
                _download_from_huggingface_internal(
                    repo_id,
                    local_dir,
                    token,
                    allow_patterns=allow_patterns,
                )
                return True, f"Successfully downloaded from HuggingFace: {repo_id}"
            except Exception as e2:
                error_msg = f"Both ModelScope and HuggingFace downloads failed. MS: {e}, HF: {e2}"
                logger.error(error_msg)
                return False, error_msg


# =============================================================================
# Model Registry
# =============================================================================
# Sub-models that can be downloaded separately into the checkpoints directory
SUBMODEL_REGISTRY: Dict[str, str] = {
    # LM models
    DEFAULT_SMALL_LM_MODEL: f"ACE-Step/{DEFAULT_SMALL_LM_MODEL}",
    DEFAULT_LARGE_LM_MODEL: f"ACE-Step/{DEFAULT_LARGE_LM_MODEL}",
    # DiT models
    "acestep-v15-turbo-shift3": "ACE-Step/acestep-v15-turbo-shift3",
    "acestep-v15-sft": "ACE-Step/acestep-v15-sft",
    "acestep-v15-base": "ACE-Step/acestep-v15-base",
    "acestep-v15-turbo-shift1": "ACE-Step/acestep-v15-turbo-shift1",
    "acestep-v15-turbo-continuous": "ACE-Step/acestep-v15-turbo-continuous",
    # XL (4B DiT) models
    SOURCE_BASE_DIT_MODEL: f"ACE-Step/{SOURCE_BASE_DIT_MODEL}",
    SOURCE_PREMIUM_DIT_MODEL: f"ACE-Step/{SOURCE_PREMIUM_DIT_MODEL}",
    SOURCE_TURBO_DIT_MODEL: f"ACE-Step/{SOURCE_TURBO_DIT_MODEL}",
}

# Optional community-finetuned VAE checkpoints. Each entry maps a short
# variant id (also used as the on-disk subdirectory under
# <checkpoints>/) to its HuggingFace repo id. The bundled official VAE
# stays at <checkpoints>/vae/ and is referenced as variant id "official".
VAE_REGISTRY: Dict[str, str] = {
    "scragvae": "scragnog/Ace-Step-1.5-ScragVAE",
}

# Variant id used for the bundled VAE that ships with the main model repo.
DEFAULT_VAE_VARIANT = "official"


def get_project_root() -> Path:
    """Get the project root directory.

    Returns the directory set by the ``ACESTEP_PROJECT_ROOT`` environment
    variable when present, otherwise the current working directory.  Using
    the working directory (rather than ``__file__``) keeps the models
    folder next to where the user launched the process, regardless of whether
    the package was installed via ``pip install .`` or run from source.
    """
    env_root = os.environ.get("ACESTEP_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(os.getcwd())


def get_models_dir(
    custom_dir: Optional[str] = None,
    project_root: Optional[str | Path] = None,
) -> Path:
    """Get the canonical ACE-Step local model directory path."""
    if custom_dir:
        return Path(custom_dir).expanduser().resolve()
    env_dir = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    root = Path(project_root).expanduser().resolve() if project_root else get_project_root()
    return root / DEFAULT_MODEL_DIRNAME


def get_checkpoints_dir(
    custom_dir: Optional[str] = None,
    project_root: Optional[str | Path] = None,
) -> Path:
    """Get the checkpoints directory path.

    Resolution order:
    1. *custom_dir* argument (passed programmatically)
    2. ``ACESTEP_CHECKPOINTS_DIR`` environment variable – allows users to
       share a single model directory across multiple ACE-Step installations,
       avoiding duplicate downloads that waste disk space.
    3. ``<project_root>/models`` (premium default)
    """
    return get_models_dir(custom_dir=custom_dir, project_root=project_root)


def _contains_model_weights(model_path: Path) -> bool:
    """Return whether a model directory contains at least one weights artifact.

    Args:
        model_path: Candidate model directory path.

    Returns:
        `True` when a known model weights file exists in the directory.
    """
    if not model_path.is_dir():
        return False
    if model_path.name in INT8_DIT_MODEL_NAMES:
        # Prequantized INT8 ConvRot folders hold one ``<folder>.safetensors`` and
        # no Transformers index, so they never load through the BF16 path.
        return all(
            (model_path / filename).is_file()
            for filename in (f"{model_path.name}.safetensors", "config.json", "silence_latent.pt")
        )
    return any((model_path / filename).exists() for filename in MODEL_WEIGHT_FILENAMES)


def resolve_existing_model_name(
    model_name: str,
    checkpoints_dir: Optional[Path] = None,
) -> Optional[str]:
    """Resolve a requested model name to an installed compatible model folder.

    Args:
        model_name: Requested model directory name.
        checkpoints_dir: Root directory containing model subdirectories.

    Returns:
        The installed model folder to load, or ``None`` when neither the requested
        folder nor its supported legacy fallback exists.
    """
    if not model_name:
        return None
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    requested_path = checkpoints_dir / model_name
    if _contains_model_weights(requested_path):
        return model_name

    fallback_name = GENERATED_BF16_DIT_SOURCE_MODELS.get(model_name)
    if not fallback_name:
        return None

    fallback_path = checkpoints_dir / fallback_name
    if _contains_model_weights(fallback_path):
        return fallback_name
    return None


def get_legacy_fallback_model_name(model_name: str) -> Optional[str]:
    """Return the older source-checkpoint folder for generated BF16 model names."""
    return GENERATED_BF16_DIT_SOURCE_MODELS.get(model_name)


def check_main_model_exists(checkpoints_dir: Optional[Path] = None) -> bool:
    """
    Check if the main model components exist in the checkpoints directory.

    Returns:
        True if all main model components contain weights, False otherwise.
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    for component in MAIN_MODEL_COMPONENTS:
        if not check_model_exists(component, checkpoints_dir):
            return False
    return check_diffpitcher_assets_exist(checkpoints_dir)


def check_model_exists(model_name: str, checkpoints_dir: Optional[Path] = None) -> bool:
    """
    Check if a specific model exists in the checkpoints directory.
    
    Args:
        model_name: Name of the model to check
        checkpoints_dir: Custom checkpoints directory (optional)
    
    Returns:
        True if the model exists, False otherwise.
    """
    if not model_name:
        logger.warning("[check_model_exists] Empty model_name; treating as missing.")
        return False
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    return resolve_existing_model_name(model_name, checkpoints_dir) is not None


def check_diffpitcher_assets_exist(checkpoints_dir: Optional[Path] = None) -> bool:
    """Return whether the bundled DiffPitcher flat-file checkpoints exist."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    return all((checkpoints_dir / filename).is_file() for filename in DIFFPITCHER_MODEL_FILES)


def check_shared_main_components_exist(checkpoints_dir: Optional[Path] = None) -> bool:
    """Return whether the shared ACE-Step 1.5 runtime components exist."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    for component in SHARED_MAIN_MODEL_COMPONENTS:
        if not _contains_model_weights(checkpoints_dir / component):
            return False
    return True


def _is_lm_model_name(model_name: str) -> bool:
    return "lm" in str(model_name or "").lower()


def _is_dit_model_name(model_name: str) -> bool:
    return (
        model_name in SUBMODEL_REGISTRY
        or model_name in GENERATED_BF16_DIT_SOURCE_MODELS
        or model_name in INT8_DIT_MODEL_NAMES
    ) and not _is_lm_model_name(model_name)


def check_dit_bundle_exists(
    model_name: str,
    checkpoints_dir: Optional[Path] = None,
) -> bool:
    """Return whether a DiT model and its preset-bundled components exist."""
    if not _is_dit_model_name(model_name):
        return False
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)
    return (
        check_shared_main_components_exist(checkpoints_dir)
        and all(
            check_model_exists(lm_model, checkpoints_dir)
            for lm_model in PRESET_LM_MODEL_COMPONENTS
        )
        and check_model_exists(model_name, checkpoints_dir)
    )


def list_available_models() -> Dict[str, str]:
    """
    List all available models for download.
    
    Returns:
        Dictionary mapping local names to HuggingFace repo IDs.
    """
    models = {
        "main": (
            f"{MAIN_MODEL_REPO} + "
            f"{', '.join(f'ACE-Step/{lm_model}' for lm_model in PRESET_LM_MODEL_COMPONENTS)} + "
            f"{', '.join(MAIN_DIT_MODEL_COMPONENTS)} + "
            f"{DIFFPITCHER_MODEL_REPO}::{', '.join(DIFFPITCHER_MODEL_FILES)}"
        ),
        **SUBMODEL_REGISTRY
    }
    return models


def download_shared_main_components(
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Download the shared components required by every ACE-Step 1.5 DiT model."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if not force and check_shared_main_components_exist(checkpoints_dir):
        return True, f"Shared runtime components already exist at {checkpoints_dir}"

    ready_message = (
        f"Shared runtime components are available at {checkpoints_dir} "
        f"({', '.join(SHARED_MAIN_MODEL_COMPONENTS)})"
    )
    missing_components = [
        component
        for component in SHARED_MAIN_MODEL_COMPONENTS
        if force or not _contains_model_weights(checkpoints_dir / component)
    ]
    installer_result = _download_with_installer_downloader(
        missing_components,
        checkpoints_dir,
    )
    if installer_result is not None:
        return _installer_download_result(
            installer_result,
            lambda: check_shared_main_components_exist(checkpoints_dir),
            ready_message,
        )

    print(f"Downloading shared runtime components into {checkpoints_dir}...")
    print(f"Shared components: {', '.join(SHARED_MAIN_MODEL_COMPONENTS)}")

    shared_patterns = _build_component_allow_patterns(SHARED_MAIN_MODEL_COMPONENTS)
    success, msg = _smart_download(
        MAIN_MODEL_REPO,
        checkpoints_dir,
        token,
        prefer_source,
        allow_patterns=shared_patterns,
    )
    if not success:
        return False, msg
    return True, ready_message


def download_preset_lm_components(
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Download LM components bundled with main and DiT preset downloads."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    for lm_model in PRESET_LM_MODEL_COMPONENTS:
        success, msg = download_submodel(
            lm_model,
            checkpoints_dir=checkpoints_dir,
            force=force,
            token=token,
            prefer_source=prefer_source,
        )
        if not success:
            return False, msg

    return (
        True,
        f"Preset LM components are available at {checkpoints_dir} "
        f"({', '.join(PRESET_LM_MODEL_COMPONENTS)})",
    )


def download_diffpitcher_models(
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Download the bundled DiffPitcher checkpoints into the model directory root."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if not force and check_diffpitcher_assets_exist(checkpoints_dir):
        return True, f"DiffPitcher assets already exist at {checkpoints_dir}"

    ready_message = (
        f"DiffPitcher assets are available at {checkpoints_dir} "
        f"({', '.join(DIFFPITCHER_MODEL_FILES)})"
    )
    installer_result = _download_with_installer_downloader(
        [DIFFPITCHER_DOWNLOAD_KEY],
        checkpoints_dir,
    )
    if installer_result is not None:
        return _installer_download_result(
            installer_result,
            lambda: check_diffpitcher_assets_exist(checkpoints_dir),
            ready_message,
        )

    print(f"Downloading DiffPitcher assets from {DIFFPITCHER_MODEL_REPO}...")
    print(f"Destination: {checkpoints_dir}")
    print(f"Files: {', '.join(DIFFPITCHER_MODEL_FILES)}")

    success, msg = _smart_download(
        DIFFPITCHER_MODEL_REPO,
        checkpoints_dir,
        token,
        prefer_source,
        allow_patterns=DIFFPITCHER_MODEL_FILES,
    )
    if not success:
        return False, msg
    return True, ready_message


def download_main_model(
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Download the premium default ACE-Step bundle from HuggingFace or ModelScope.

    The bundle includes:
    - shared runtime components from ``ACE-Step/Ace-Step1.5``
    - vae (audio encoder/decoder)
    - Qwen3-Embedding-0.6B (text encoder)
    - acestep-5Hz-lm-1.7B (default LM model)
    - acestep-5Hz-lm-0.6B (small LM model included with premium presets)
    - acestep-5Hz-lm-4B (large LM model included with premium presets)
    - ACEStep_1_5_XL_SFT_BF16 (default premium DiT model)
    - ACEStep_1_5_XL_Turbo_BF16 (default turbo DiT preset model)
    - ACEStep_1_5_XL_Base_BF16 (default base DiT preset model)
    - DiffPitcher pitch-fix safetensors in the model directory root

    Args:
        checkpoints_dir: Custom checkpoints directory (optional)
        force: Force re-download even if model exists
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    # Ensure checkpoints directory exists
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if not force and check_main_model_exists(checkpoints_dir):
        return True, f"Main model already exists at {checkpoints_dir}"

    print(f"Downloading premium default bundle into {checkpoints_dir}...")
    print(f"Shared components source: {MAIN_MODEL_REPO}")
    print(f"Bundled LM models: {', '.join(BUNDLED_LM_MODEL_COMPONENTS)}")
    print(f"Bundled DiT models: {', '.join(MAIN_DIT_MODEL_COMPONENTS)}")
    print(f"DiffPitcher assets: {', '.join(DIFFPITCHER_MODEL_FILES)}")
    print("This may take a while depending on your internet connection...")

    shared_success, shared_msg = download_shared_main_components(
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not shared_success:
        return False, shared_msg

    preset_lm_success, preset_lm_msg = download_preset_lm_components(
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not preset_lm_success:
        return False, preset_lm_msg

    downloaded_dit_models = []
    for dit_model in MAIN_DIT_MODEL_COMPONENTS:
        dit_success, dit_msg = download_submodel(
            dit_model,
            checkpoints_dir=checkpoints_dir,
            force=force,
            token=token,
            prefer_source=prefer_source,
        )
        if not dit_success:
            return False, dit_msg
        downloaded_dit_models.append(dit_model)

    diffpitcher_success, diffpitcher_msg = download_diffpitcher_models(
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not diffpitcher_success:
        return False, diffpitcher_msg

    return (
        True,
        f"Premium main bundle is available at {checkpoints_dir} "
        f"(shared components + {', '.join(PRESET_LM_MODEL_COMPONENTS)} + "
        f"{', '.join(downloaded_dit_models)} + DiffPitcher)",
    )


def download_submodel(
    model_name: str,
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Download a specific sub-model from HuggingFace or ModelScope.

    Premium components (INSTALLER_DOWNLOAD_MODEL_KEYS) use the installer's
    HF_model_downloader.py when it is installed next to the app folder.

    Args:
        model_name: Name of the model to download (in SUBMODEL_REGISTRY or
            INSTALLER_DOWNLOAD_MODEL_KEYS)
        checkpoints_dir: Custom checkpoints directory (optional)
        force: Force re-download even if model exists
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    # Ensure checkpoints directory exists
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    model_path = checkpoints_dir / model_name

    if not force and check_model_exists(model_name, checkpoints_dir):
        return True, f"Model '{model_name}' already exists at {model_path}"

    installer_result = _download_with_installer_downloader([model_name], checkpoints_dir)
    if installer_result is not None:
        result = _installer_download_result(
            installer_result,
            lambda: check_model_exists(model_name, checkpoints_dir),
            f"Model '{model_name}' is available at {model_path}",
        )
        if result[0] or model_name not in INT8_DIT_MODEL_NAMES:
            return result
        # An installer downloader older than the INT8 models rejects their keys.
        print(f"{HF_MODEL_DOWNLOADER_FILENAME} could not download {model_name}: {result[1]}")

    if model_name in INT8_DIT_MODEL_NAMES:
        # No (usable) installer downloader next to the app: fetch the folder directly.
        print(f"Downloading INT8 ConvRot model {model_name} from {INT8_MODEL_REPO}...")
        print(f"Destination: {model_path}")
        success, msg = _smart_download(
            INT8_MODEL_REPO,
            checkpoints_dir,
            token,
            "huggingface",
            allow_patterns=[f"{model_name}/*"],
        )
        if not success:
            return False, msg
        _sync_model_code_files(model_name, checkpoints_dir)
        if not check_model_exists(model_name, checkpoints_dir):
            return False, f"Downloaded {model_name}, but its weights are still missing in {model_path}."
        return True, f"Model '{model_name}' is available at {model_path}"

    if model_name in GENERATED_BF16_DIT_SOURCE_MODELS:
        source_model = GENERATED_BF16_DIT_SOURCE_MODELS[model_name]
        if model_name in INSTALLER_DOWNLOAD_MODEL_KEYS:
            return (
                False,
                f"BF16 model '{model_name}' is downloaded with {HF_MODEL_DOWNLOADER_FILENAME}, "
                "which was not found next to the app folder. Run "
                f"Windows_Download_All_Models.bat --model {model_name}, or select the "
                f"older source model '{source_model}'.",
            )
        return (
            False,
            f"Generated BF16 model '{model_name}' is not downloadable directly. "
            f"Create it from local source checkpoint '{source_model}' or select that source model.",
        )

    if model_name not in SUBMODEL_REGISTRY:
        available = ", ".join(SUBMODEL_REGISTRY.keys())
        return False, f"Unknown model '{model_name}'. Available models: {available}"

    repo_id = SUBMODEL_REGISTRY[model_name]

    print(f"Downloading {model_name} from {repo_id}...")
    print(f"Destination: {model_path}")

    # Use smart download with automatic fallback
    success, msg = _smart_download(repo_id, model_path, token, prefer_source)
    if success and model_name in _CHECKPOINT_TO_VARIANT:
        # Sync model code files after successful download
        synced = _sync_model_code_files(model_name, checkpoints_dir)
        if synced:
            logger.info(f"[Model Download] Synced code files for {model_name}: {synced}")
    return success, msg


def download_dit_bundle(
    model_name: str,
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Download a DiT model plus preset-bundled runtime and LM components."""
    if not _is_dit_model_name(model_name):
        available = ", ".join(
            name for name in SUBMODEL_REGISTRY if not _is_lm_model_name(name)
        )
        return False, f"Unknown DiT model '{model_name}'. Available DiT models: {available}"

    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if not force and check_dit_bundle_exists(model_name, checkpoints_dir):
        return (
            True,
            f"DiT bundle '{model_name}' already exists at {checkpoints_dir} "
            f"(shared components + {', '.join(PRESET_LM_MODEL_COMPONENTS)} + {model_name})",
        )

    ready_message = (
        f"DiT bundle '{model_name}' is available at {checkpoints_dir} "
        f"(shared components + {', '.join(PRESET_LM_MODEL_COMPONENTS)} + {model_name})"
    )
    installer_result = _download_with_installer_downloader([model_name], checkpoints_dir)
    if installer_result is not None:
        return _installer_download_result(
            installer_result,
            lambda: check_dit_bundle_exists(model_name, checkpoints_dir),
            ready_message,
        )

    print("\n" + "=" * 60)
    print(f"Downloading runnable DiT bundle for '{model_name}'...")
    print("=" * 60 + "\n")

    shared_success, shared_msg = download_shared_main_components(
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not shared_success:
        return False, shared_msg

    preset_lm_success, preset_lm_msg = download_preset_lm_components(
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not preset_lm_success:
        return False, preset_lm_msg

    model_success, model_msg = download_submodel(
        model_name,
        checkpoints_dir=checkpoints_dir,
        force=force,
        token=token,
        prefer_source=prefer_source,
    )
    if not model_success:
        return False, model_msg

    return True, ready_message


def download_all_models(
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """
    Download all available models.
    
    Args:
        checkpoints_dir: Custom checkpoints directory (optional)
        force: Force re-download even if models exist
        token: HuggingFace token for private repos (optional)
    
    Returns:
        Tuple of (all_success, list of messages)
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    messages = []
    all_success = True
    
    # Download main model first
    success, msg = download_main_model(checkpoints_dir, force, token)
    messages.append(msg)
    if not success:
        all_success = False
    
    # Download all sub-models
    for model_name in SUBMODEL_REGISTRY:
        success, msg = download_submodel(model_name, checkpoints_dir, force, token)
        messages.append(msg)
        if not success:
            all_success = False
    
    return all_success, messages


def ensure_main_model(
    checkpoints_dir: Optional[Path] = None,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Ensure the main model is available, downloading if necessary.

    This function is designed to be called during initialization.
    It will only download if the model doesn't exist.

    Args:
        checkpoints_dir: Custom checkpoints directory (optional)
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()

    if check_main_model_exists(checkpoints_dir):
        return True, "Main model is available"

    print("\n" + "=" * 60)
    print("Main model not found. Starting automatic download...")
    print("=" * 60 + "\n")

    return download_main_model(checkpoints_dir, token=token, prefer_source=prefer_source)


def ensure_lm_model(
    model_name: Optional[str] = None,
    checkpoints_dir: Optional[Path] = None,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Ensure an LM model is available, downloading if necessary.

    Args:
        model_name: Name of the LM model (defaults to DEFAULT_LM_MODEL)
        checkpoints_dir: Custom checkpoints directory (optional)
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    if model_name is None:
        model_name = DEFAULT_LM_MODEL

    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    if check_model_exists(model_name, checkpoints_dir):
        return True, f"LM model '{model_name}' is available"

    if model_name == DEFAULT_LM_MODEL:
        print("\n" + "=" * 60)
        print(
            f"Default LM model '{model_name}' not found. "
            "Downloading shared runtime components..."
        )
        print("=" * 60 + "\n")
        return download_shared_main_components(
            checkpoints_dir=checkpoints_dir,
            token=token,
            prefer_source=prefer_source,
        )

    # Check if this is a known LM model
    if model_name not in SUBMODEL_REGISTRY:
        # Check if it might be a variant name
        for known_model in SUBMODEL_REGISTRY:
            if "lm" in known_model.lower() and model_name.lower() in known_model.lower():
                model_name = known_model
                break
        else:
            return False, f"Unknown LM model: {model_name}"

    print("\n" + "=" * 60)
    print(f"LM model '{model_name}' not found. Starting automatic download...")
    print("=" * 60 + "\n")

    return download_submodel(model_name, checkpoints_dir, token=token, prefer_source=prefer_source)


def ensure_dit_model(
    model_name: str,
    checkpoints_dir: Optional[Path] = None,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Ensure a DiT model is available, downloading if necessary.

    Args:
        model_name: Name of the DiT model
        checkpoints_dir: Custom checkpoints directory (optional)
        token: HuggingFace token for private repos (optional)
        prefer_source: Preferred download source ("huggingface", "modelscope", or None for auto-detect)

    Returns:
        Tuple of (success, message)
    """
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    if not model_name:
        return False, "Unknown DiT model: '' (pass None for default or choose a valid model)"
    if _is_dit_model_name(model_name):
        if check_dit_bundle_exists(model_name, checkpoints_dir):
            return True, f"DiT bundle '{model_name}' is available"
        return download_dit_bundle(
            model_name,
            checkpoints_dir=checkpoints_dir,
            token=token,
            prefer_source=prefer_source,
        )
    return False, f"Unknown DiT model: {model_name}"


def list_available_vae_variants() -> List[str]:
    """Return all selectable VAE variant ids (official first)."""
    return [DEFAULT_VAE_VARIANT, *VAE_REGISTRY.keys()]


def resolve_vae_path(checkpoint_dir: "str | Path", vae_variant: Optional[str]) -> Path:
    """Resolve a VAE variant id (or absolute path) to its on-disk directory.

    Args:
        checkpoint_dir: Root checkpoints directory.
        vae_variant: Variant id (``"official"`` or a key in ``VAE_REGISTRY``)
            or an absolute filesystem path. ``None`` / ``""`` is treated as
            ``"official"``.

    Returns:
        Absolute path of the VAE checkpoint directory.

    Raises:
        ValueError: If ``vae_variant`` is not recognized.
    """
    if isinstance(checkpoint_dir, str):
        checkpoint_dir = Path(checkpoint_dir)
    if not vae_variant:
        return checkpoint_dir / "vae"
    if os.path.isabs(vae_variant):
        return Path(vae_variant)
    if vae_variant == DEFAULT_VAE_VARIANT:
        return checkpoint_dir / "vae"
    if vae_variant in VAE_REGISTRY:
        return checkpoint_dir / vae_variant
    raise ValueError(
        f"Unknown VAE variant '{vae_variant}'. Available: "
        f"{', '.join(list_available_vae_variants())}"
    )


def check_vae_exists(vae_variant: str, checkpoints_dir: Optional[Path] = None) -> bool:
    """Return whether the requested VAE variant has weights on disk."""
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)
    try:
        path = resolve_vae_path(checkpoints_dir, vae_variant)
    except ValueError:
        return False
    return _contains_model_weights(path)


def download_vae(
    vae_variant: str,
    checkpoints_dir: Optional[Path] = None,
    force: bool = False,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Download a community VAE variant into ``<checkpoints>/<variant>/``.

    The bundled ``"official"`` VAE is *not* downloaded here — it ships
    with the main model and is fetched by ``download_main_model``.
    """
    if vae_variant == DEFAULT_VAE_VARIANT:
        return False, (
            f"VAE variant '{DEFAULT_VAE_VARIANT}' ships with the main model; "
            "use download_main_model() instead."
        )
    if vae_variant not in VAE_REGISTRY:
        available = ", ".join(VAE_REGISTRY.keys()) or "(none)"
        return False, f"Unknown VAE variant '{vae_variant}'. Available: {available}"

    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    target_path = checkpoints_dir / vae_variant
    if not force and _contains_model_weights(target_path):
        return True, f"VAE variant '{vae_variant}' already exists at {target_path}"

    repo_id = VAE_REGISTRY[vae_variant]
    print(f"Downloading VAE '{vae_variant}' from {repo_id}...")
    print(f"Destination: {target_path}")

    return _smart_download(repo_id, target_path, token, prefer_source)


def ensure_vae_model(
    vae_variant: Optional[str] = None,
    checkpoints_dir: Optional[Path] = None,
    token: Optional[str] = None,
    prefer_source: Optional[str] = None,
) -> Tuple[bool, str]:
    """Ensure the requested VAE variant is on disk, downloading if needed.

    For ``"official"`` (or ``None``) this defers to ``ensure_main_model``
    since the bundled VAE travels with the main model. For registered
    community variants this calls ``download_vae`` when the directory
    is missing.
    """
    if not vae_variant or vae_variant == DEFAULT_VAE_VARIANT:
        return ensure_main_model(checkpoints_dir, token, prefer_source)

    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    elif isinstance(checkpoints_dir, str):
        checkpoints_dir = Path(checkpoints_dir)

    if check_vae_exists(vae_variant, checkpoints_dir):
        return True, f"VAE variant '{vae_variant}' is available"

    # Absolute paths are user-supplied and cannot be downloaded. Fail with a
    # clear, path-specific diagnostic instead of routing through download_vae,
    # which would surface a misleading "Unknown VAE variant" error.
    if os.path.isabs(vae_variant):
        path = Path(vae_variant)
        if not path.exists():
            return False, f"VAE path '{vae_variant}' does not exist."
        return False, (
            f"VAE path '{vae_variant}' does not contain VAE weights "
            "(expected diffusion_pytorch_model.safetensors)."
        )

    print("\n" + "=" * 60)
    print(f"VAE variant '{vae_variant}' not found. Starting automatic download...")
    print("=" * 60 + "\n")

    return download_vae(vae_variant, checkpoints_dir, token=token, prefer_source=prefer_source)


def print_model_list():
    """Print formatted list of available models."""
    print("\nAvailable Models for Download:")
    print("=" * 60)
    print("\nSupported Sources: HuggingFace Hub <-> ModelScope (auto-fallback)")

    print("\n[Main Model]")
    print(f"  main -> {MAIN_MODEL_REPO}")
    print(
        "  Contains: "
        f"vae, Qwen3-Embedding-0.6B, {', '.join(BUNDLED_LM_MODEL_COMPONENTS)}, "
        f"{', '.join(MAIN_DIT_MODEL_COMPONENTS)}, DiffPitcher"
    )

    print("\n[Optional LM Models]")
    for name, repo in SUBMODEL_REGISTRY.items():
        if "lm" in name.lower():
            print(f"  {name} -> {repo}")

    print("\n[Optional DiT Models]")
    for name, repo in SUBMODEL_REGISTRY.items():
        if "lm" not in name.lower():
            print(f"  {name} -> {repo}")
    print(
        "  Note: --model for a DiT downloads the shared runtime, "
        f"{', '.join(PRESET_LM_MODEL_COMPONENTS)}, and that DiT model."
    )

    print("\n[Prequantized INT8 ConvRot DiT Models]")
    for name in INT8_DIT_MODEL_COMPONENTS:
        print(f"  {name} -> {INT8_MODEL_REPO}::{name}")

    if VAE_REGISTRY:
        print("\n[Optional VAEs]")
        print(f"  official -> bundled in {MAIN_MODEL_REPO}")
        for name, repo in VAE_REGISTRY.items():
            print(f"  {name} -> {repo}")

    print("\n" + "=" * 60)


def main():
    """CLI entry point for model downloading."""
    parser = argparse.ArgumentParser(
        description="Download ACE-Step models with automatic fallback (HuggingFace <-> ModelScope)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  acestep-download                          # Download premium default bundle
  acestep-download --all                    # Download all available models
  acestep-download --model acestep-v15-xl-base  # Download XL-Base + shared runtime + preset LMs
  acestep-download --list                   # List all available models

Network Detection:
  Automatically detects network environment and chooses the best download source:
  - Google accessible -> HuggingFace (fallback to ModelScope)
  - Google blocked -> ModelScope (fallback to HuggingFace)

Shared models directory:
  Set ACESTEP_CHECKPOINTS_DIR to share models across multiple installations:
  export ACESTEP_CHECKPOINTS_DIR=~/ace-step-models

Alternative using huggingface-cli:
  huggingface-cli download ACE-Step/Ace-Step1.5 --local-dir ./models
  huggingface-cli download ACE-Step/acestep-v15-xl-sft --local-dir ./models/acestep-v15-xl-sft
  huggingface-cli download ACE-Step/acestep-v15-xl-turbo --local-dir ./models/acestep-v15-xl-turbo
        """
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        help="Specific model to download (use --list to see available models)"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Download all available models"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all available models"
    )
    parser.add_argument(
        "--dir", "-d",
        type=str,
        default=None,
        help="Custom model directory (default: ./models)"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-download even if model exists"
    )
    parser.add_argument(
        "--token", "-t",
        type=str,
        default=None,
        help="HuggingFace token for private repos"
    )
    parser.add_argument(
        "--skip-main",
        action="store_true",
        help="With --model for a DiT model, skip shared runtime dependencies and download only that model repo"
    )
    
    args = parser.parse_args()
    
    # Handle --list
    if args.list:
        print_model_list()
        return 0
    
    # Get model directory
    checkpoints_dir = get_checkpoints_dir(args.dir) if args.dir else get_checkpoints_dir()
    print(f"Model directory: {checkpoints_dir}")
    
    # Handle --all
    if args.all:
        success, messages = download_all_models(checkpoints_dir, args.force, args.token)
        for msg in messages:
            print(msg)
        return 0 if success else 1
    
    # Handle --model
    if args.model:
        if args.model == "main":
            success, msg = download_main_model(checkpoints_dir, args.force, args.token)
        elif _is_dit_model_name(args.model) and not args.skip_main:
            success, msg = download_dit_bundle(
                args.model,
                checkpoints_dir,
                args.force,
                args.token,
            )
        elif args.model in SUBMODEL_REGISTRY or args.model in INT8_DIT_MODEL_NAMES:
            success, msg = download_submodel(args.model, checkpoints_dir, args.force, args.token)
        else:
            print(f"Unknown model: {args.model}")
            print("Use --list to see available models")
            return 1
        
        print(msg)
        return 0 if success else 1
    
    # Default: download premium bundle
    print(
        "Downloading premium default bundle "
        f"(shared runtime + {', '.join(BUNDLED_LM_MODEL_COMPONENTS)} + "
        f"{', '.join(MAIN_DIT_MODEL_COMPONENTS)} + DiffPitcher)..."
    )
    
    # Download main model
    success, msg = download_main_model(checkpoints_dir, args.force, args.token)
    print(msg)
    
    if success:
        print("\nDownload complete!")
        print(f"Models are available at: {checkpoints_dir}")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
