"""Tests for the prequantized INT8 ConvRot SAM-Audio checkpoint."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from acestep.quant.convrot_int8 import ConvRotInt8Linear
from acestep.quant.sam_int8 import (
    SAM_INT8_DOWNLOAD_KEY,
    convert_sam_checkpoint,
    ensure_sam_int8_model,
    int8_layer_plan,
    is_sam_int8_checkpoint,
    prepare_sam_model_for_int8,
)


class _Attention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)


class _Layer(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.attention = _Attention(dim)
        self.feed_forward = _FeedForward(dim, hidden)


class _TinySam(nn.Module):
    """Same key layout as the SAM-Audio transformer projections, tiny sizes."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([_Layer(256, 192)])
        self.proj = nn.Linear(256, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer = self.transformer.layers[0]
        h = x + layer.attention.wo(layer.attention.wq(x))
        h = h + layer.feed_forward.w2(torch.relu(layer.feed_forward.w1(h)))
        return self.proj(h)


class SamInt8CheckpointTests(unittest.TestCase):
    """Conversion, detection and model preparation round trip."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        torch.manual_seed(3)
        self.model = _TinySam()
        for parameter in self.model.parameters():
            nn.init.normal_(parameter, std=0.05)
        self.source = self.root / "SAM-BF16.safetensors"
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in self.model.state_dict().items()}, str(self.source))
        self.target = self.root / "SAM-INT8.safetensors"
        convert_sam_checkpoint(self.source, self.target, device="cpu", progress=lambda _message: None)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_conversion_marks_only_transformer_projections(self) -> None:
        plan = int8_layer_plan(self.target)
        self.assertEqual(
            {
                "transformer.layers.0.attention.wq": 256,
                "transformer.layers.0.attention.wo": 256,
                "transformer.layers.0.feed_forward.w1": 256,
                "transformer.layers.0.feed_forward.w2": 64,
            },
            plan,
        )
        self.assertTrue(is_sam_int8_checkpoint(self.target))
        self.assertFalse(is_sam_int8_checkpoint(self.source))
        with safe_open(str(self.target), framework="pt", device="cpu") as handle:
            self.assertEqual(torch.int8, handle.get_tensor("transformer.layers.0.attention.wq.weight").dtype)
            self.assertEqual(torch.bfloat16, handle.get_tensor("proj.weight").dtype)
        self.assertTrue(self.target.with_suffix(".report.json").is_file())

    def test_prepared_model_loads_int8_checkpoint_and_matches_source(self) -> None:
        reference = _TinySam()
        reference.load_state_dict({k: v.float() for k, v in self._load(self.source).items()})
        model = _TinySam()
        self.assertEqual(4, prepare_sam_model_for_int8(model, self.target))
        self.assertIsInstance(model.transformer.layers[0].feed_forward.w2, ConvRotInt8Linear)
        state = {k: v for k, v in self._load(self.target).items() if not k.endswith(".comfy_quant")}
        model.load_state_dict({k: (v if v.dtype in (torch.int8,) or k.endswith("weight_scale") else v.float()) for k, v in state.items()})
        x = torch.randn(2, 5, 256)
        with torch.no_grad():
            error = (model(x) - reference(x)).norm() / reference(x).norm()
        self.assertLess(float(error), 0.02)

    def test_missing_checkpoint_is_downloaded_with_the_installer_key(self) -> None:
        missing = self.root / "models" / "SAM-Audio-Large-INT8-ConvRot.safetensors"

        def fake_download(keys, directory):
            self.assertEqual([SAM_INT8_DOWNLOAD_KEY], list(keys))
            Path(directory).mkdir(parents=True, exist_ok=True)
            missing.write_bytes(self.target.read_bytes())
            return True, "ok"

        with patch("acestep.hf_model_downloader_bridge.run_hf_model_downloader", side_effect=fake_download) as bridge:
            self.assertEqual(missing, ensure_sam_int8_model(missing))
        bridge.assert_called_once()

    def test_failed_installer_download_falls_back_to_hugging_face(self) -> None:
        missing = self.root / "models" / "SAM-Audio-Large-INT8-ConvRot.safetensors"

        def fake_hub_download(repo_id, filename, local_dir):
            self.assertEqual(missing.name, filename)
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            missing.write_bytes(self.target.read_bytes())
            return str(missing)

        with patch("acestep.hf_model_downloader_bridge.run_hf_model_downloader", return_value=(False, "unknown key")), \
                patch("huggingface_hub.hf_hub_download", side_effect=fake_hub_download) as hub:
            self.assertEqual(missing, ensure_sam_int8_model(missing))
        hub.assert_called_once()

    def test_failed_download_raises(self) -> None:
        missing = self.root / "models" / "SAM-Audio-Large-INT8-ConvRot.safetensors"
        with patch("acestep.hf_model_downloader_bridge.run_hf_model_downloader", return_value=(False, "offline")), \
                patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")):
            with self.assertRaises(RuntimeError):
                ensure_sam_int8_model(missing)

    @staticmethod
    def _load(path: Path) -> dict[str, torch.Tensor]:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key) for key in handle.keys()}


if __name__ == "__main__":
    unittest.main()
