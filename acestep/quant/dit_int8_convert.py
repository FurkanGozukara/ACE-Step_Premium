"""Convert an ACE-Step XL BF16 DiT folder into a prequantized INT8 ConvRot folder.

Policy: the 224 DiT transformer-block projections that run every diffusion
step (self-attention q/k/v/o, cross-attention q/o, MLP gate/up/down) become
INT8 ConvRot W8A8 layers. Everything that runs once per generation or is
small and precision-critical stays byte-identical BF16: the condition
encoder, cross-attention k/v (cached across steps), timestep embeddings,
the condition embedder, patch in/out convolutions, norms and adaLN tables.

Usage (from the app folder, inside the venv)::

    python -m acestep.quant.dit_int8_convert models/ACEStep_1_5_XL_Turbo_BF16 \
        models/ACEStep_1_5_XL_Turbo_INT8_ConvRot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors import safe_open

from .convrot_int8 import COMFY_FORMAT, GROUP_SIZE, comfy_quant_marker, dequantize_weight, quantize_weight
from .dit_int8 import INT8_CONVROT_QUANTIZATION, INT8_METADATA_FORMAT

CONVERTER_VERSION = "1"
_W8A8_PATTERN = re.compile(
    r"^decoder\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|cross_attn\.(q|o)_proj|mlp\.(gate|up|down)_proj)\.weight$"
)
_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "F16": 2, "BF16": 2, "I32": 4, "F32": 4, "I64": 8, "F64": 8}
_TORCH_TO_ST = {torch.int8: "I8", torch.uint8: "U8", torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16",
                torch.int64: "I64", torch.int32: "I32", torch.bool: "BOOL", torch.float64: "F64"}
_COPY_SUFFIXES = (".json", ".py", ".pt")


def _source_weight_files(folder: Path) -> list[Path]:
    names: set[str] = set()
    for index in folder.glob("*.safetensors.index.json"):
        names.update(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
    files = [folder / name for name in sorted(names)] if names else sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {folder}")
    return files


def _sha256(path: Path, chunk: int = 64 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    return value.reshape(-1).view(torch.uint8).numpy().tobytes()


def _write_safetensors(path: Path, entries: list[tuple[str, Any]], metadata: Mapping[str, str]) -> None:
    """Stream ``(name, tensor | callable)`` entries into a safetensors file atomically."""

    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    offset = 0
    shapes: dict[str, tuple[str, list[int], int]] = {}
    for name, spec in entries:
        dtype, shape = spec["dtype"], spec["shape"]
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        shapes[name] = (dtype, list(shape), nbytes)
        offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    partial = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for name, spec in entries:
            data = spec["data"]()
            if len(data) != shapes[name][2]:
                raise RuntimeError(f"{name}: wrote {len(data)} bytes, expected {shapes[name][2]}")
            handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def convert_dit_folder(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    weight_method: str = "mse",
    device: str = "cuda",
    activation_scales: str = "group",
    progress=print,
) -> dict[str, Any]:
    """Write ``destination`` (INT8 ConvRot folder) from the BF16 ``source`` folder."""

    started = time.perf_counter()
    src = Path(source).resolve()
    dst = Path(destination).resolve()
    if dst == src:
        raise ValueError("Destination must differ from the source folder")
    dst.mkdir(parents=True, exist_ok=True)
    files = _source_weight_files(src)

    for item in src.iterdir():
        if item.is_file() and item.suffix in _COPY_SUFFIXES and not item.name.endswith(".safetensors.index.json"):
            shutil.copy2(item, dst / item.name)

    # Collect tensor locations once.
    locations: dict[str, Path] = {}
    shapes: dict[str, tuple[str, list[int]]] = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                view = handle.get_slice(key)
                locations[key] = path
                shapes[key] = (view.get_dtype(), list(view.get_shape()))
    targets = sorted(key for key in locations if _W8A8_PATTERN.match(key))
    if not targets:
        raise ValueError(f"{src} does not look like an ACE-Step XL DiT checkpoint")
    progress(f"Quantizing {len(targets)} DiT projections ({weight_method} weights, rotation group {GROUP_SIZE})")

    handles: dict[Path, Any] = {}

    def tensor(key: str) -> torch.Tensor:
        path = locations[key]
        if path not in handles:
            handles[path] = safe_open(str(path), framework="pt", device="cpu")
        return handles[path].get_tensor(key)

    quantized: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    layer_reports = []
    for index, key in enumerate(targets, 1):
        weight = tensor(key)
        q, scale = quantize_weight(weight, method=weight_method, group_size=GROUP_SIZE, device=device)
        recon = dequantize_weight(q, scale, GROUP_SIZE).to(weight.device)
        reference = weight.float()
        rel = float((recon - reference).norm() / reference.norm().clamp_min(1e-30))
        cos = float(torch.nn.functional.cosine_similarity(recon.flatten(), reference.flatten(), dim=0))
        base = key[: -len(".weight")]
        quantized[base] = (q.cpu(), scale.cpu())
        layer_reports.append({"layer": base, "shape": list(weight.shape), "relative_weight_error": rel, "cosine": cos})
        if cos < 0.999:
            raise RuntimeError(f"Broken quantization of {base}: cosine {cos:.6f}")
        if index % 32 == 0 or index == len(targets):
            progress(f"  [{index:3d}/{len(targets)}] mean weight error so far "
                     f"{sum(r['relative_weight_error'] for r in layer_reports) / len(layer_reports) * 100:.3f}%")

    entries: list[tuple[str, dict[str, Any]]] = []
    for key in sorted(locations):
        dtype, shape = shapes[key]
        base = key[: -len(".weight")] if key.endswith(".weight") else None
        if base in quantized:
            q, scale = quantized[base]
            entries.append((key, {"dtype": "I8", "shape": list(q.shape), "data": (lambda q=q: _tensor_bytes(q))}))
            entries.append((f"{base}.weight_scale", {"dtype": "F32", "shape": [scale.numel()], "data": (lambda s=scale: _tensor_bytes(s))}))
            marker = comfy_quant_marker(GROUP_SIZE)
            entries.append((f"{base}.comfy_quant", {"dtype": "U8", "shape": [marker.numel()], "data": (lambda m=marker: _tensor_bytes(m))}))
        else:
            entries.append((key, {"dtype": dtype, "shape": shape, "data": (lambda k=key: _tensor_bytes(tensor(k)))}))
    entries.sort(key=lambda item: item[0])

    source_hashes = {path.name: _sha256(path) for path in files}
    layers_meta = {base: {"format": COMFY_FORMAT, "convrot": True, "convrot_groupsize": GROUP_SIZE} for base in quantized}
    metadata = {
        "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers_meta}, separators=(",", ":")),
        "acestep_quantization": INT8_CONVROT_QUANTIZATION,
        "acestep_int8_format": INT8_METADATA_FORMAT,
        "acestep_source_model": src.name,
        "acestep_source_files": json.dumps(source_hashes, separators=(",", ":")),
        "acestep_weight_method": weight_method,
        "acestep_activation_scales": activation_scales,
        "acestep_converter_version": CONVERTER_VERSION,
        "format": "pt",
    }
    out_file = dst / f"{dst.name}.safetensors"
    progress(f"Writing {len(entries)} tensors to {out_file}")
    _write_safetensors(out_file, entries, metadata)
    handles.clear()

    errors = [r["relative_weight_error"] for r in layer_reports]
    report = {
        "source": src.name,
        "source_files": source_hashes,
        "output": out_file.name,
        "output_bytes": out_file.stat().st_size,
        "output_sha256": _sha256(out_file),
        "quantized_layers": len(layer_reports),
        "weight_method": weight_method,
        "activation_scales": activation_scales,
        "mean_relative_weight_error": sum(errors) / len(errors),
        "max_relative_weight_error": max(errors),
        "min_cosine": min(r["cosine"] for r in layer_reports),
        "seconds": time.perf_counter() - started,
        "layers": layer_reports,
    }
    (dst / "int8_convrot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    progress(
        f"Done: {len(layer_reports)} layers, mean/max weight error {report['mean_relative_weight_error'] * 100:.3f}%/"
        f"{report['max_relative_weight_error'] * 100:.3f}%, {report['output_bytes'] / 1024 ** 3:.2f} GiB, {report['seconds']:.0f}s"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--weight-method", choices=("mse", "absmax"), default="mse")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    convert_dit_folder(args.source, args.destination, weight_method=args.weight_method, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
