"""Load ACE-Step checkpoint folders that ship remote model code, and verify the result.

Every ACE-Step folder re-exports the one shared ``AceStepConfig`` class. The
first ``AutoModel.from_pretrained``/``from_config`` in a process registers that
class in Transformers' ``AutoModel`` registry. From then on Transformers 5
treats the remote model class of any *other* ACE-Step folder as local code: it
skips ``register_for_auto_class``, the class reports ``is_remote_code() ==
False`` and ``from_pretrained`` re-runs the model's in-place ``_init_weights``
over the weights it has just loaded. Loading the XL SFT DiT after the XL Turbo
DiT in one app session left 788 of 829 tensors at random init, and every
generation was noise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from loguru import logger

# Every tensor up to this size is checked (norm weights and biases, which
# ``_init_weights`` resets to constants), plus a few evenly spaced larger ones.
_SMALL_TENSOR_NUMEL = 1 << 16
_LARGE_TENSOR_SAMPLES = 3


def mark_remote_model_class(model_dir: str | os.PathLike[str]) -> Optional[type]:
    """Register the folder's remote ``AutoModel`` class as remote code before loading it.

    Returns the class, or ``None`` when the folder has no remote ``AutoModel``
    code or the class cannot be resolved; ``from_pretrained`` then reports its
    own error and :func:`ensure_checkpoint_weights_loaded` still checks the result.
    """

    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    auto_map = config.get("auto_map") if isinstance(config, dict) else None
    class_ref = auto_map.get("AutoModel") if isinstance(auto_map, dict) else None
    if not isinstance(class_ref, str) or not class_ref:
        return None
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_class = get_class_from_dynamic_module(class_ref, str(model_dir))
        if getattr(model_class, "_auto_class", None) is None:
            model_class.register_for_auto_class("AutoModel")
    except Exception as exc:
        logger.warning("[remote_model_loading] Could not resolve {} in {}: {}", class_ref, model_dir, exc)
        return None
    return model_class


def _checkpoint_files(model_dir: Path) -> Dict[str, Path]:
    """Map each checkpoint tensor name to its safetensors file (empty when there is none)."""

    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
            files = {str(name): model_dir / str(file) for name, file in weight_map.items()}
        except (OSError, ValueError, AttributeError):
            files = {}
        if files and all(path.is_file() for path in set(files.values())):
            return files
    from safetensors import safe_open

    files = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                files.setdefault(name, path)
    return files


def _sample(names: List[str], state: Dict[str, torch.Tensor]) -> List[str]:
    small = [name for name in names if state[name].numel() <= _SMALL_TENSOR_NUMEL]
    large = [name for name in names if state[name].numel() > _SMALL_TENSOR_NUMEL]
    step = max(1, len(large) // _LARGE_TENSOR_SAMPLES)
    return small + large[::step][:_LARGE_TENSOR_SAMPLES]


def _by_file(names: List[str], files: Dict[str, Path]) -> Dict[Path, List[str]]:
    grouped: Dict[Path, List[str]] = {}
    for name in names:
        grouped.setdefault(files[name], []).append(name)
    return grouped


def _matches(target: torch.Tensor, reference: torch.Tensor) -> bool:
    if target.is_meta or target.shape != reference.shape:
        return False
    return torch.equal(target, reference.to(device=target.device, dtype=target.dtype))


@torch.no_grad()
def _mismatched(names: List[str], files: Dict[str, Path], state: Dict[str, torch.Tensor]) -> List[str]:
    from safetensors import safe_open

    bad = []
    for path, group in _by_file(names, files).items():
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            bad.extend(name for name in group if not _matches(state[name], handle.get_tensor(name)))
    return bad


@torch.no_grad()
def _reload(names: List[str], files: Dict[str, Path], state: Dict[str, torch.Tensor]) -> int:
    from safetensors import safe_open

    for path, group in _by_file(names, files).items():
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in group:
                target = state[name]
                target.copy_(handle.get_tensor(name).to(device=target.device, dtype=target.dtype))
    return len(names)


def ensure_checkpoint_weights_loaded(
    model: torch.nn.Module,
    model_dir: str | os.PathLike[str],
    *,
    label: str = "model",
) -> int:
    """Compare a sample of the loaded weights with the checkpoint and reload them all if any differ.

    Returns how many tensors were reloaded: 0 for an intact load or a folder
    without safetensors weights. Raises ``RuntimeError`` when the weights still
    differ after the reload, so a broken model never generates silent noise.
    """

    model_dir = Path(model_dir)
    files = _checkpoint_files(model_dir)
    if not files:
        return 0
    state = model.state_dict()
    names = [name for name in files if name in state]
    if not names:
        return 0
    sample = _sample(names, state)
    mismatched = _mismatched(sample, files, state)
    if not mismatched:
        return 0
    logger.warning(
        "[remote_model_loading] {} weights differ from {} after loading ({} of {} checked tensors, e.g. {}); "
        "reloading every tensor from the checkpoint.",
        label,
        model_dir.name,
        len(mismatched),
        len(sample),
        mismatched[:3],
    )
    reloaded = _reload(names, files, state)
    still_mismatched = _mismatched(sample, files, model.state_dict())
    if still_mismatched:
        raise RuntimeError(
            f"{label} weights still differ from the checkpoint in {model_dir} after reloading "
            f"({len(still_mismatched)} tensors, e.g. {still_mismatched[:3]})."
        )
    logger.warning("[remote_model_loading] Reloaded {} {} tensors from {}.", reloaded, label, model_dir.name)
    return reloaded
