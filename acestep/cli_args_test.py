"""Unit tests for CLI argument parsing helpers."""

from __future__ import annotations

import argparse
import unittest

from acestep.cli_args import parse_quantization_arg


class ParseQuantizationArgTests(unittest.TestCase):
    """Behavior tests for quantization CLI parsing."""

    def test_returns_none_for_none_aliases(self) -> None:
        """It treats ``none`` aliases as disabled quantization."""
        self.assertIsNone(parse_quantization_arg("none"))
        self.assertIsNone(parse_quantization_arg("None"))
        self.assertIsNone(parse_quantization_arg(" null "))
        self.assertIsNone(parse_quantization_arg(""))

    def test_returns_canonical_quantization_values(self) -> None:
        """It returns supported quantization values in canonical form."""
        self.assertEqual("int8_weight_only", parse_quantization_arg("int8_weight_only"))
        self.assertEqual("int8_weight_only", parse_quantization_arg("INT8_WEIGHT_ONLY"))
        self.assertEqual("int4_weight_only", parse_quantization_arg("int4_weight_only"))
        self.assertEqual("int4_weight_only", parse_quantization_arg(" INT4 "))
        self.assertEqual("int8_convrot", parse_quantization_arg("int8_convrot"))
        self.assertEqual("int8_convrot", parse_quantization_arg(" ConvRot "))
        self.assertEqual("int8_convrot_fast", parse_quantization_arg("INT8-ConvRot-Fast"))
        self.assertEqual("w8a8_dynamic", parse_quantization_arg("w8a8_dynamic"))
        self.assertEqual("w8a8_dynamic", parse_quantization_arg(" W8A8_Dynamic "))

    def test_maps_removed_fp8_modes_to_int8_convrot(self) -> None:
        """Removed FP8 modes from older scripts select INT8 ConvRot."""
        self.assertEqual("int8_convrot", parse_quantization_arg(" FP8_Weight_Only "))
        self.assertEqual("int8_convrot", parse_quantization_arg("fp8_scaled"))

    def test_raises_for_invalid_value(self) -> None:
        """It raises ``ArgumentTypeError`` for unsupported values."""
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_quantization_arg("int3_weight_only")


if __name__ == "__main__":
    unittest.main()
