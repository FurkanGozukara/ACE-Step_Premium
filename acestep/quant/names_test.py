"""Tests for INT8 ConvRot model names and mode helpers."""

from __future__ import annotations

import unittest

from acestep.quant.names import (
    DIT_INT8_MODELS,
    INT8_BASE_DIT_MODEL,
    INT8_DIT_CODE_VARIANTS,
    INT8_DIT_MODEL_NAMES,
    INT8_SFT_DIT_MODEL,
    INT8_TO_BF16_DIT_MODELS,
    INT8_TURBO_DIT_MODEL,
    int8_model_name_for,
    is_int8_convrot_mode,
    is_int8_model_name,
)


class Int8NamesTests(unittest.TestCase):
    """Selected DiT models resolve to their prequantized INT8 folders."""

    def test_modes(self) -> None:
        self.assertTrue(is_int8_convrot_mode("int8_convrot"))
        self.assertTrue(is_int8_convrot_mode(" INT8_ConvRot_Fast "))
        for value in (None, "", "none", "int8_weight_only", "fp8_scaled"):
            with self.subTest(value=value):
                self.assertFalse(is_int8_convrot_mode(value))

    def test_xl_models_and_paths_map_to_int8_folders(self) -> None:
        cases = {
            "ACEStep_1_5_XL_Turbo_BF16": INT8_TURBO_DIT_MODEL,
            "acestep-v15-xl-sft": INT8_SFT_DIT_MODEL,
            "C:\\models\\acestep-v15-xl-base-bf16\\": INT8_BASE_DIT_MODEL,
            "checkpoints/ACEStep_1_5_XL_SFT_INT8_ConvRot": INT8_SFT_DIT_MODEL,
        }
        for selected, expected in cases.items():
            with self.subTest(selected=selected):
                self.assertEqual(expected, int8_model_name_for(selected))

    def test_models_without_int8_build_return_none(self) -> None:
        for selected in (None, "", "acestep-v15-turbo", "acestep-v15-base"):
            with self.subTest(selected=selected):
                self.assertIsNone(int8_model_name_for(selected))

    def test_tables_are_consistent(self) -> None:
        self.assertEqual(set(INT8_DIT_MODEL_NAMES), set(INT8_DIT_CODE_VARIANTS))
        self.assertEqual(set(INT8_DIT_MODEL_NAMES), set(INT8_TO_BF16_DIT_MODELS))
        self.assertEqual(set(INT8_DIT_MODEL_NAMES), set(DIT_INT8_MODELS.values()))
        for int8_name, bf16_name in INT8_TO_BF16_DIT_MODELS.items():
            with self.subTest(int8_name=int8_name):
                self.assertTrue(is_int8_model_name(int8_name))
                self.assertEqual(int8_name, int8_model_name_for(bf16_name))


if __name__ == "__main__":
    unittest.main()
