"""Model auto-download helpers extracted from API server runtime."""

from __future__ import annotations

import os
from typing import Optional, Sequence

from acestep.hf_model_downloader_bridge import run_hf_model_downloader
from acestep.model_downloader import (
    DEFAULT_LM_MODEL,
    DEFAULT_PREMIUM_DIT_MODEL,
    GENERATED_BF16_DIT_SOURCE_MODELS,
    INSTALLER_DOWNLOAD_MODEL_KEYS,
    MAIN_MODEL_REPO,
    SUBMODEL_REGISTRY,
    resolve_existing_model_name,
)


DEFAULT_REPO_ID = MAIN_MODEL_REPO
UNIFIED_REPO_MODELS = {
    "vae",
    "Qwen3-Embedding-0.6B",
    DEFAULT_LM_MODEL,
    "acestep-v15-turbo",
}

MODEL_REPO_MAPPING = {
    "acestep-v15-turbo": DEFAULT_REPO_ID,
    DEFAULT_LM_MODEL: DEFAULT_REPO_ID,
    "vae": DEFAULT_REPO_ID,
    "Qwen3-Embedding-0.6B": DEFAULT_REPO_ID,
    **SUBMODEL_REGISTRY,
}


def _build_allow_patterns(model_name: str) -> Optional[Sequence[str]]:
    """Return selective snapshot patterns for unified-repo components."""

    if model_name not in UNIFIED_REPO_MODELS:
        return None
    return (
        f"{model_name}/*",
        f"{model_name}/**",
    )


def can_access_google(timeout: float = 3.0) -> bool:
    """Check if Google is reachable to select preferred model source."""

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


def download_from_huggingface(repo_id: str, local_dir: str, model_name: str) -> str:
    """Download model snapshot from HuggingFace Hub."""

    from huggingface_hub import snapshot_download

    is_unified_repo = repo_id == DEFAULT_REPO_ID
    allow_patterns = _build_allow_patterns(model_name) if is_unified_repo else None

    if is_unified_repo:
        download_dir = local_dir
        print(f"[Model Download] Downloading unified repo {repo_id} to {download_dir}...")
    else:
        download_dir = os.path.join(local_dir, model_name)
        os.makedirs(download_dir, exist_ok=True)
        print(f"[Model Download] Downloading {model_name} from {repo_id} to {download_dir}...")

    snapshot_kwargs = {
        "repo_id": repo_id,
        "local_dir": download_dir,
    }
    if allow_patterns:
        snapshot_kwargs["allow_patterns"] = list(allow_patterns)

    snapshot_download(**snapshot_kwargs)

    return os.path.join(local_dir, model_name)


def download_from_modelscope(repo_id: str, local_dir: str, model_name: str) -> str:
    """Download model snapshot from ModelScope."""

    from modelscope import snapshot_download

    is_unified_repo = repo_id == DEFAULT_REPO_ID
    allow_patterns = _build_allow_patterns(model_name) if is_unified_repo else None

    if is_unified_repo:
        download_dir = local_dir
        print(f"[Model Download] Downloading unified repo {repo_id} from ModelScope to {download_dir}...")
    else:
        download_dir = os.path.join(local_dir, model_name)
        os.makedirs(download_dir, exist_ok=True)
        print(f"[Model Download] Downloading {model_name} from ModelScope {repo_id} to {download_dir}...")

    try:
        snapshot_kwargs = {
            "model_id": repo_id,
            "local_dir": download_dir,
        }
        if allow_patterns:
            snapshot_kwargs["allow_patterns"] = list(allow_patterns)
        result_path = snapshot_download(**snapshot_kwargs)
        print(f"[Model Download] ModelScope download completed: {result_path}")
    except TypeError:
        print("[Model Download] Retrying with cache_dir parameter...")
        snapshot_kwargs = {
            "model_id": repo_id,
            "cache_dir": download_dir,
        }
        if allow_patterns:
            snapshot_kwargs["allow_patterns"] = list(allow_patterns)
        result_path = snapshot_download(**snapshot_kwargs)
        print(f"[Model Download] ModelScope download completed: {result_path}")

    return os.path.join(local_dir, model_name)


def ensure_model_downloaded(model_name: str, checkpoint_dir: str) -> str:
    """Ensure model exists locally, downloading from configured source if missing."""

    model_path = os.path.join(checkpoint_dir, model_name)
    resolved_model_name = resolve_existing_model_name(model_name, checkpoint_dir)
    if resolved_model_name:
        resolved_path = os.path.join(checkpoint_dir, resolved_model_name)
        if resolved_model_name != model_name:
            print(
                f"[Model Download] Model {model_name} not found; using older "
                f"compatible model {resolved_model_name} at {resolved_path}"
            )
        else:
            print(f"[Model Download] Model {model_name} already exists at {model_path}")
        return resolved_path

    if os.path.exists(model_path) and os.listdir(model_path):
        print(f"[Model Download] Model {model_name} already exists at {model_path}")
        return model_path

    if model_name in INSTALLER_DOWNLOAD_MODEL_KEYS:
        installer_result = run_hf_model_downloader([model_name], checkpoint_dir)
        if installer_result is not None:
            success, message = installer_result
            if not success:
                raise RuntimeError(message)
            print(f"[Model Download] {message}")
            return model_path

    if model_name in GENERATED_BF16_DIT_SOURCE_MODELS:
        source_model = GENERATED_BF16_DIT_SOURCE_MODELS[model_name]
        raise FileNotFoundError(
            f"Generated BF16 model '{model_name}' is not available at {model_path}. "
            f"Create it from local source checkpoint '{source_model}' before using it as the default."
        )

    repo_id = MODEL_REPO_MAPPING.get(model_name, DEFAULT_REPO_ID)
    print(f"[Model Download] Model {model_name} not found, checking network...")

    prefer_source = os.environ.get("ACESTEP_DOWNLOAD_SOURCE", "").lower()
    if prefer_source == "huggingface":
        use_huggingface = True
        print("[Model Download] User preference: HuggingFace Hub")
    elif prefer_source == "modelscope":
        use_huggingface = False
        print("[Model Download] User preference: ModelScope")
    else:
        use_huggingface = can_access_google()
        print(f"[Model Download] Auto-detected: {'HuggingFace Hub' if use_huggingface else 'ModelScope'}")

    if use_huggingface:
        print("[Model Download] Using HuggingFace Hub...")
        try:
            return download_from_huggingface(repo_id, checkpoint_dir, model_name)
        except Exception as exc:
            print(f"[Model Download] HuggingFace download failed: {exc}")
            print("[Model Download] Falling back to ModelScope...")
            return download_from_modelscope(repo_id, checkpoint_dir, model_name)

    print("[Model Download] Using ModelScope...")
    try:
        return download_from_modelscope(repo_id, checkpoint_dir, model_name)
    except Exception as exc:
        print(f"[Model Download] ModelScope download failed: {exc}")
        print("[Model Download] Trying HuggingFace as fallback...")
        return download_from_huggingface(repo_id, checkpoint_dir, model_name)
