"""Tests for INT8 ConvRot quantization helpers."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from acestep.core.generation.handler import int8_convrot_quantization as icq


class BuildHadamardTest(unittest.TestCase):
    def test_hadamard_is_orthonormal_involution(self) -> None:
        for size in (4, 16, 64, 256):
            h = icq.build_hadamard(size)
            eye = torch.eye(size)
            self.assertTrue(torch.allclose(h @ h.T, eye, atol=1e-5))
            self.assertTrue(torch.allclose(h, h.T, atol=1e-6))
            self.assertTrue(torch.allclose(h @ h, eye, atol=1e-5))

    def test_rejects_non_power_of_four(self) -> None:
        for size in (2, 8, 32, 128, 512):
            with self.assertRaises(ValueError):
                icq.build_hadamard(size)


class PickGroupSizeTest(unittest.TestCase):
    def test_prefers_largest_divisor(self) -> None:
        self.assertEqual(icq.pick_group_size(2560), 256)
        self.assertEqual(icq.pick_group_size(9728), 256)
        self.assertEqual(icq.pick_group_size(192), 64)
        self.assertEqual(icq.pick_group_size(48), 16)
        self.assertEqual(icq.pick_group_size(100), 0)


class RotationIdentityTest(unittest.TestCase):
    def test_rotation_cancels_in_matmul(self) -> None:
        torch.manual_seed(0)
        gs = 64
        x = torch.randn(8, 256, dtype=torch.float64)
        w = torch.randn(96, 256, dtype=torch.float64)
        h = icq.build_hadamard(gs, dtype=torch.float64)
        x_rot = icq.rotate_activation(x, h, gs)
        w_rot = icq.rotate_weight(w, h, gs)
        ref = x @ w.T
        got = x_rot @ w_rot.T
        self.assertTrue(torch.allclose(ref, got, atol=1e-9))

    def test_dequantize_entry_restores_original_basis(self) -> None:
        torch.manual_seed(1)
        gs = 16
        w = torch.randn(32, 64)
        h = icq.build_hadamard(gs)
        w_rot = icq.rotate_weight(w, h, gs)
        q, s = icq.quantize_int8_rowwise(w_rot)
        restored = icq.dequantize_entry_weight(q, s, gs)
        cos = torch.nn.functional.cosine_similarity(
            restored.flatten(), w.flatten(), dim=0
        )
        self.assertGreater(cos.item(), 0.999)


class EagerLinearAccuracyTest(unittest.TestCase):
    def _quantized_output(self, x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
        gs = icq.pick_group_size(linear.in_features)
        weight = linear.weight.detach()
        if gs:
            h = icq.build_hadamard(gs, device=weight.device, dtype=torch.float32)
            weight = icq.rotate_weight(weight.to(torch.float32), h, gs)
        q, s = icq.quantize_int8_rowwise(weight)
        return icq._eager_int8_linear(x, q, s, linear.bias, x.dtype, gs)

    def test_eager_linear_matches_reference_cpu(self) -> None:
        torch.manual_seed(2)
        linear = nn.Linear(256, 128)
        x = torch.randn(4, 256)
        ref = linear(x)
        got = self._quantized_output(x, linear)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0)
        self.assertGreater(cos.item(), 0.995)

    def test_rotation_improves_outlier_weight_quality(self) -> None:
        torch.manual_seed(3)
        weight = torch.randn(128, 256) * 0.02
        weight[:, 7] += 6.0  # single-channel outlier
        x = torch.randn(16, 256)
        ref = x @ weight.T

        q_plain, s_plain = icq.quantize_int8_rowwise(weight)
        plain = icq._eager_int8_linear(x, q_plain, s_plain, None, torch.float32, 0)

        gs = 256
        h = icq.build_hadamard(gs)
        w_rot = icq.rotate_weight(weight, h, gs)
        q_rot, s_rot = icq.quantize_int8_rowwise(w_rot)
        rot = icq._eager_int8_linear(x, q_rot, s_rot, None, torch.float32, gs)

        err_plain = (ref - plain).pow(2).mean().item()
        err_rot = (ref - rot).pow(2).mean().item()
        self.assertLess(err_rot, err_plain)


class ApplyToModelTest(unittest.TestCase):
    def test_patches_decoder_linears_only(self) -> None:
        class Decoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(64, 32)
                self.tokenizer = nn.Sequential(nn.Linear(64, 32))

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder = Decoder()
                self.encoder = nn.Linear(64, 32)

        model = Model()
        entries = icq._build_int8_entries(model, device="cpu")
        self.assertIn("decoder.proj", entries)
        self.assertNotIn("decoder.tokenizer.0", entries)
        self.assertNotIn("encoder", entries)

        patched = icq._apply_entries_to_model(model, entries)
        self.assertEqual(patched, 1)
        self.assertEqual(model.decoder.proj.weight.dtype, torch.int8)

        x = torch.randn(2, 64)
        out = model.decoder.proj(x)
        self.assertEqual(out.shape, (2, 32))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
