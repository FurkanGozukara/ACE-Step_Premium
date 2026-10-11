"""Tests for the INT8 ConvRot weight format and runtime layers."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from acestep.quant.convrot_int8 import (
    ACT_SWIGLU,
    COMFY_FORMAT,
    ConvRotInt8Linear,
    FusedProjection,
    ProjectionSlice,
    comfy_quant_marker,
    dequantize_weight,
    hadamard,
    parse_comfy_marker,
    quantize_weight,
)


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


def _layer(weight: torch.Tensor, bias: torch.Tensor | None = None, **kwargs) -> ConvRotInt8Linear:
    q, scale = quantize_weight(weight, group_size=kwargs.get("group_size", 256))
    return ConvRotInt8Linear.from_quantized(q, scale, bias, **kwargs)


class HadamardTests(unittest.TestCase):
    """The rotation must be its own inverse so stored weights stay in the rotated basis."""

    def test_regular_hadamard_is_symmetric_and_orthogonal(self) -> None:
        for size in (16, 64, 256):
            with self.subTest(size=size):
                h = hadamard(size, dtype=torch.float64)
                self.assertTrue(torch.allclose(h, h.T))
                self.assertTrue(torch.allclose(h @ h, torch.eye(size, dtype=torch.float64), atol=1e-12))

    def test_rejects_sizes_that_are_not_powers_of_four(self) -> None:
        with self.assertRaises(ValueError):
            hadamard(128)


class WeightQuantizationTests(unittest.TestCase):
    """Offline weight quantization accuracy."""

    def test_mse_and_absmax_round_trip_within_int8_error(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(96, 512) * 0.02
        for method in ("mse", "absmax"):
            with self.subTest(method=method):
                q, scale = quantize_weight(weight, method=method)
                self.assertEqual(torch.int8, q.dtype)
                self.assertEqual((96,), tuple(scale.shape))
                self.assertLess(_relative_error(dequantize_weight(q, scale), weight), 0.015)

    def test_mse_clipping_is_not_worse_than_absmax(self) -> None:
        torch.manual_seed(1)
        weight = torch.randn(64, 256)
        weight[:, 3] *= 40.0  # an outlier column, spread out by the rotation
        mse = dequantize_weight(*quantize_weight(weight, method="mse"))
        absmax = dequantize_weight(*quantize_weight(weight, method="absmax"))
        self.assertLessEqual(_relative_error(mse, weight), _relative_error(absmax, weight) + 1e-6)

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            quantize_weight(torch.randn(4, 256), method="bogus")

    def test_comfy_marker_round_trip(self) -> None:
        marker = parse_comfy_marker(comfy_quant_marker(64))
        self.assertEqual({"format": COMFY_FORMAT, "convrot": True, "convrot_groupsize": 64}, marker)


class ConvRotInt8LinearTests(unittest.TestCase):
    """Runtime layer behaviour on CPU (weight-only path) and CUDA (Triton W8A8)."""

    def setUp(self) -> None:
        torch.manual_seed(2)
        self.weight = torch.randn(128, 512) * 0.05
        self.bias = torch.randn(128) * 0.01

    def test_weight_only_matches_dequantized_reference(self) -> None:
        layer = _layer(self.weight, self.bias.clone(), mode="w8a16")
        x = torch.randn(3, 5, 512)
        q, scale = layer.weight, layer.weight_scale
        expected = F.linear(x, dequantize_weight(q, scale), self.bias)
        with torch.no_grad():
            actual = layer(x)
        self.assertEqual(x.shape[:-1] + (128,), actual.shape)
        self.assertLess(_relative_error(actual, expected), 1e-5)
        self.assertLess(_relative_error(actual, F.linear(x, self.weight, self.bias)), 0.015)

    def test_w8a8_without_kernels_uses_exact_weight_only_path(self) -> None:
        fast = _layer(self.weight, mode="w8a8")
        exact = _layer(self.weight, mode="w8a16")
        x = torch.randn(4, 512)
        with torch.no_grad():
            self.assertTrue(torch.equal(fast(x), exact(x)))

    def test_swiglu_layer_consumes_fused_gate_up_input(self) -> None:
        layer = _layer(self.weight, mode="w8a16", act=ACT_SWIGLU)
        gate_up = torch.randn(6, 1024)
        hidden = F.silu(gate_up[:, :512]) * gate_up[:, 512:]
        expected = F.linear(hidden, dequantize_weight(layer.weight, layer.weight_scale))
        with torch.no_grad():
            self.assertLess(_relative_error(layer(gate_up), expected), 1e-5)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 512))

    def test_dtype_moves_keep_int8_codes_and_fp32_scales(self) -> None:
        layer = _layer(self.weight, self.bias.clone(), mode="w8a16").to(torch.bfloat16)
        self.assertEqual(torch.int8, layer.weight.dtype)
        self.assertEqual(torch.float32, layer.weight_scale.dtype)
        self.assertEqual(torch.bfloat16, layer.bias.dtype)
        with torch.no_grad():
            out = layer(torch.randn(2, 512, dtype=torch.bfloat16))
        self.assertEqual(torch.bfloat16, out.dtype)

    def test_fused_projection_serves_each_slice_from_one_gemm(self) -> None:
        weights = [torch.randn(n, 256) * 0.05 for n in (64, 32, 32)]
        fused_layer = _layer(torch.cat(weights), mode="w8a16")
        calls = []
        original_forward = fused_layer.forward
        fused_layer.forward = lambda x: calls.append(1) or original_forward(x)
        parent = FusedProjection(fused_layer, [64, 32, 32])
        slices = [ProjectionSlice(parent, i) for i in range(3)]
        x = torch.randn(2, 7, 256)
        with torch.no_grad():
            outputs = [proj(x) for proj in slices]
            full = original_forward(x)
        self.assertEqual(1, len(calls))
        self.assertTrue(torch.equal(torch.cat(outputs, dim=-1), full))
        with torch.no_grad():
            slices[0](x)
        self.assertEqual(2, len(calls), "a new call after all slices were served must recompute")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the Triton W8A8 path")
    def test_cuda_w8a8_kernel_matches_weight_only_reference(self) -> None:
        from acestep.quant import convrot_kernels

        device = torch.device("cuda")
        if not convrot_kernels.kernels_supported(device):
            self.skipTest("INT8 ConvRot Triton kernels need SM80+")
        layer = _layer(self.weight, self.bias.clone(), mode="w8a8").to(device=device, dtype=torch.bfloat16)
        reference = _layer(self.weight, self.bias.clone(), mode="w8a16").to(device=device)
        x = torch.randn(80, 512, device=device)
        with torch.no_grad():
            expected = reference(x)
            for group_scales in (True, False):
                with self.subTest(group_scales=group_scales):
                    layer.group_scales = group_scales
                    actual = layer(x.to(torch.bfloat16))
                    self.assertLess(_relative_error(actual, expected), 0.02)


if __name__ == "__main__":
    unittest.main()
