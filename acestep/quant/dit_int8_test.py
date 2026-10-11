"""Tests for the prequantized INT8 ConvRot DiT loader."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from acestep.quant.dit_int8 import build_empty_model, find_int8_weights, int8_model_ready

_MODELS_DIR = Path(os.environ.get("ACESTEP_CHECKPOINTS_DIR") or Path(__file__).resolve().parents[2] / "models")
_TURBO_INT8 = _MODELS_DIR / "ACEStep_1_5_XL_Turbo_INT8_ConvRot"


class Int8FolderTests(unittest.TestCase):
    """Folder detection without loading weights."""

    def test_missing_folder_is_not_ready(self) -> None:
        missing = _MODELS_DIR / "does_not_exist_INT8_ConvRot"
        self.assertIsNone(find_int8_weights(missing))
        self.assertFalse(int8_model_ready(missing))


@unittest.skipUnless((_TURBO_INT8 / "config.json").is_file(), "local INT8 Turbo folder not downloaded")
class Int8SkeletonDtypeTests(unittest.TestCase):
    """The meta skeleton must compute its buffers like ``from_pretrained(dtype=...)``."""

    def test_fsq_codebooks_take_the_model_dtype_and_rotary_stays_fp32(self) -> None:
        model = build_empty_model(_TURBO_INT8, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.assertEqual(torch.float32, torch.get_default_dtype())
        buffers = {name: buf for name, buf in model.named_buffers() if not buf.is_meta}
        codebooks = [buf for name, buf in buffers.items() if name.endswith("implicit_codebook")]
        self.assertTrue(codebooks)
        self.assertTrue(all(buf.dtype == torch.bfloat16 for buf in codebooks))
        inv_freq = [buf for name, buf in buffers.items() if name.endswith("inv_freq")]
        self.assertTrue(all(buf.dtype == torch.float32 for buf in inv_freq))
        self.assertTrue(int8_model_ready(_TURBO_INT8))


if __name__ == "__main__":
    unittest.main()
