"""Prequantized INT8 ConvRot SAM-Audio checkpoints (weight-only runtime).

SAM-Audio's low-VRAM presets keep the transformer projection weights in INT8
ConvRot and dequantize them per call (W8A16). Compared with the previous
scaled-FP8 cache this halves the projection VRAM the same way, with about a
third of the weight error, and the BF16 checkpoint never has to be loaded.

Usage (from the app folder, inside the venv)::

    python -m acestep.quant.sam_int8 models/SAM-Audio-Large-BF16.safetensors \
        models/SAM-Audio-Large-INT8-ConvRot.safetensors
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from safetensors import safe_open
from torch import nn

from .convrot_int8 import COMFY_FORMAT, ConvRotInt8Linear, comfy_quant_marker, dequantize_weight, quantize_weight
from .dit_int8_convert import _sha256, _tensor_bytes, _write_safetensors
from .names import INT8_CONVROT_QUANTIZATION

SAM_INT8_MODEL_NAME = "SAM-Audio-Large-INT8-ConvRot.safetensors"
SAM_INT8_DOWNLOAD_KEY = "sam-audio-int8"
SAM_INT8_FORMAT = "acestep_sam_int8_convrot_v1"
_TARGET_PATTERN = re.compile(
    r"^transformer\.layers\.\d+\.((attention|cross_attention)\.(wq|wk|wv|wo)|feed_forward\.(w1|w2|w3))\.weight$"
)


def _group_size_for(in_features: int) -> int:
    for size in (256, 64, 16):
        if in_features % size == 0:
            return size
    raise ValueError(f"in_features {in_features} is not divisible by a ConvRot group size")


def int8_layer_plan(path: str | Path) -> dict[str, int]:
    """Layer base name -> rotation group size, from an INT8 SAM-Audio file header."""

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    encoded = metadata.get("_quantization_metadata")
    if not encoded:
        return {}
    plan: dict[str, int] = {}
    for base, item in (json.loads(encoded).get("layers") or {}).items():
        if isinstance(item, dict) and item.get("format") == COMFY_FORMAT and item.get("convrot", False):
            plan[str(base)] = int(item.get("convrot_groupsize", 256))
    return plan


def is_sam_int8_checkpoint(path: str | Path) -> bool:
    candidate = Path(path)
    if candidate.suffix.lower() != ".safetensors" or not candidate.is_file():
        return False
    try:
        return bool(int8_layer_plan(candidate))
    except Exception:
        return False


def prepare_sam_model_for_int8(model: nn.Module, path: str | Path) -> int:
    """Swap the Linear layers that the INT8 checkpoint stores as INT8 for INT8 layers."""

    import os

    w8a8 = os.environ.get("ACESTEP_SAM_INT8_MODE", "w8a16").strip().lower() == "w8a8"
    plan = int8_layer_plan(path)
    replaced = 0
    for base, group_size in plan.items():
        parent_name, _, leaf = base.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        original = getattr(parent, leaf, None)
        if isinstance(original, ConvRotInt8Linear):
            replaced += 1
            continue
        if not isinstance(original, nn.Linear):
            raise ValueError(f"INT8 layer {base} is not a Linear in SAM-Audio ({type(original).__name__})")
        device = original.weight.device
        layer = ConvRotInt8Linear(
            original.in_features,
            original.out_features,
            bias=original.bias is not None,
            mode="w8a8" if (w8a8 and group_size == 256) else "w8a16",
            group_size=group_size,
            device=device,
            dtype=original.weight.dtype if original.weight.is_floating_point() else torch.bfloat16,
        )
        setattr(parent, leaf, layer)
        replaced += 1
    logger.info("[sam_audio] Prepared {} INT8 ConvRot layers (weight-only) for {}", replaced, Path(path).name)
    return replaced


def ensure_sam_int8_model(path: str | Path) -> Path:
    """Return the INT8 SAM-Audio checkpoint, downloading it on first use (about 4.6 GB)."""

    target = Path(path)
    if is_sam_int8_checkpoint(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[sam_audio] {} is used for the first time; downloading it...", target.name)
    from acestep.hf_model_downloader_bridge import run_hf_model_downloader

    result = run_hf_model_downloader([SAM_INT8_DOWNLOAD_KEY], target.parent)
    if result is None or not result[0]:
        if result is not None:
            # An installer downloader older than the INT8 models rejects their keys.
            logger.warning("[sam_audio] HF_model_downloader.py could not download {}: {}", target.name, result[1])
        from huggingface_hub import hf_hub_download

        from .names import INT8_MODEL_REPO

        try:
            hf_hub_download(repo_id=INT8_MODEL_REPO, filename=target.name, local_dir=str(target.parent))
        except Exception as exc:
            raise RuntimeError(f"Could not download {target.name}: {exc}") from exc
    if not is_sam_int8_checkpoint(target):
        raise FileNotFoundError(f"INT8 SAM-Audio checkpoint is still missing after download: {target}")
    return target


def convert_sam_checkpoint(source: str | Path, destination: str | Path, *, device: str = "cuda", progress=print) -> dict[str, Any]:
    """Write an INT8 ConvRot SAM-Audio checkpoint from the BF16 safetensors file."""

    started = time.perf_counter()
    src = Path(source).resolve()
    dst = Path(destination).resolve()
    if src == dst:
        raise ValueError("Destination must differ from the source")
    with safe_open(str(src), framework="pt", device="cpu") as handle:
        source_metadata = dict(handle.metadata() or {})
        keys = sorted(handle.keys())
        shapes = {key: (handle.get_slice(key).get_dtype(), list(handle.get_slice(key).get_shape())) for key in keys}
    targets = [key for key in keys if _TARGET_PATTERN.match(key)]
    if not targets:
        raise ValueError(f"{src} does not look like a SAM-Audio checkpoint")
    progress(f"Quantizing {len(targets)} SAM-Audio transformer projections")

    handle = safe_open(str(src), framework="pt", device="cpu")
    quantized: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
    reports = []
    for index, key in enumerate(targets, 1):
        weight = handle.get_tensor(key)
        group_size = _group_size_for(weight.shape[1])
        q, scale = quantize_weight(weight, method="mse", group_size=group_size, device=device)
        recon = dequantize_weight(q, scale, group_size).to(weight.device)
        ref = weight.float()
        rel = float((recon - ref).norm() / ref.norm().clamp_min(1e-30))
        cos = float(torch.nn.functional.cosine_similarity(recon.flatten(), ref.flatten(), dim=0))
        if cos < 0.999:
            raise RuntimeError(f"Broken quantization of {key}: cosine {cos:.6f}")
        base = key[: -len(".weight")]
        quantized[base] = (q.cpu(), scale.cpu(), group_size)
        reports.append({"layer": base, "shape": list(weight.shape), "group_size": group_size,
                        "relative_weight_error": rel, "cosine": cos})
        if index % 44 == 0 or index == len(targets):
            progress(f"  [{index:3d}/{len(targets)}] mean weight error "
                     f"{sum(r['relative_weight_error'] for r in reports) / len(reports) * 100:.3f}%")

    entries = []
    for key in keys:
        dtype, shape = shapes[key]
        base = key[: -len(".weight")] if key.endswith(".weight") else None
        if base in quantized:
            q, scale, group_size = quantized[base]
            marker = comfy_quant_marker(group_size)
            entries.append((key, {"dtype": "I8", "shape": list(q.shape), "data": (lambda q=q: _tensor_bytes(q))}))
            entries.append((f"{base}.weight_scale", {"dtype": "F32", "shape": [scale.numel()], "data": (lambda s=scale: _tensor_bytes(s))}))
            entries.append((f"{base}.comfy_quant", {"dtype": "U8", "shape": [marker.numel()], "data": (lambda m=marker: _tensor_bytes(m))}))
        else:
            entries.append((key, {"dtype": dtype, "shape": shape, "data": (lambda k=key: _tensor_bytes(handle.get_tensor(k)))}))
    entries.sort(key=lambda item: item[0])
    layers_meta = {base: {"format": COMFY_FORMAT, "convrot": True, "convrot_groupsize": gs} for base, (_, _, gs) in quantized.items()}
    source_sha = _sha256(src)
    metadata = {
        # Inherited metadata keeps file names only (the BF16 file records its local source path).
        **{k: (str(v).replace("\\", "/").rsplit("/", 1)[-1] if k == "source" else v)
           for k, v in source_metadata.items() if k != "format"},
        "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers_meta}, separators=(",", ":")),
        "acestep_quantization": INT8_CONVROT_QUANTIZATION,
        "acestep_int8_format": SAM_INT8_FORMAT,
        "acestep_source_model": src.name,
        "acestep_source_sha256": source_sha,
        "acestep_weight_method": "mse",
        "acestep_runtime": "weight_only",
        "format": "pt",
    }
    progress(f"Writing {len(entries)} tensors to {dst}")
    _write_safetensors(dst, entries, metadata)
    del handle
    errors = [r["relative_weight_error"] for r in reports]
    report = {
        "source": src.name, "source_sha256": source_sha, "output": dst.name, "output_bytes": dst.stat().st_size,
        "output_sha256": _sha256(dst), "quantized_layers": len(reports),
        "mean_relative_weight_error": sum(errors) / len(errors), "max_relative_weight_error": max(errors),
        "min_cosine": min(r["cosine"] for r in reports), "seconds": time.perf_counter() - started, "layers": reports,
    }
    dst.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    progress(f"Done: {len(reports)} layers, mean/max weight error {report['mean_relative_weight_error'] * 100:.3f}%/"
             f"{report['max_relative_weight_error'] * 100:.3f}%, {report['output_bytes'] / 1024 ** 3:.2f} GiB")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    convert_sam_checkpoint(args.source, args.destination, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
