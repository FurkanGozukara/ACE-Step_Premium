"""Tests for INT8 ConvRot frozen base weights during LoRA training."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F
from torch import nn

from acestep.quant.convrot_int8 import dequantize_weight
from acestep.quant.training_int8 import apply_int8_convrot_base


class _LoraLinear(nn.Module):
    """Frozen base Linear plus a trainable low-rank update, like a PEFT LoRA layer."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features)
        self.lora_A = nn.Linear(in_features, 4, bias=False)
        self.lora_B = nn.Linear(4, out_features, bias=False)
        self.base_layer.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B(self.lora_A(x))


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.proj = _LoraLinear(256, 64)
        self.decoder.odd = nn.Linear(100, 8).requires_grad_(False)  # K not divisible by 256
        self.decoder.tokenizer = nn.Module()
        self.decoder.tokenizer.proj = nn.Linear(256, 8).requires_grad_(False)
        self.encoder = nn.Linear(256, 8).requires_grad_(False)


class TrainingInt8BaseTests(unittest.TestCase):
    """Only frozen decoder projections are converted, and gradients stay correct."""

    def setUp(self) -> None:
        torch.manual_seed(4)
        self.model = _TinyModel()
        self.original = self.model.decoder.proj.base_layer.weight.detach().clone()
        self.converted = apply_int8_convrot_base(self.model, "cpu")

    def test_converts_only_frozen_decoder_linears(self) -> None:
        self.assertEqual(1, self.converted)
        base = self.model.decoder.proj.base_layer
        self.assertEqual(0, base.weight.numel())
        self.assertEqual(torch.int8, base.int8_weight.dtype)
        self.assertEqual(self.original.shape, base.int8_weight.shape)
        for module in (self.model.decoder.odd, self.model.decoder.tokenizer.proj, self.model.encoder,
                       self.model.decoder.proj.lora_A):
            self.assertIsNone(getattr(module, "int8_weight", None))
        self.assertEqual(0, apply_int8_convrot_base(self.model, "cpu"), "already converted layers are skipped")

    def test_forward_and_input_gradient_use_the_dequantized_weight(self) -> None:
        base = self.model.decoder.proj.base_layer
        weight = dequantize_weight(base.int8_weight, base.int8_weight_scale)
        x = torch.randn(3, 256, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)

        out = self.model.decoder.proj(x)
        ref = F.linear(x_ref, weight, base.bias) + self.model.decoder.proj.lora_B(self.model.decoder.proj.lora_A(x_ref))
        self.assertLess(float((out - ref).norm() / ref.norm()), 1e-5)
        self.assertLess(float((F.linear(x, self.original) - F.linear(x, weight)).norm() / F.linear(x, self.original).norm()), 0.015)

        out.square().sum().backward()
        ref.square().sum().backward()
        self.assertLess(float((x.grad - x_ref.grad).norm() / x_ref.grad.norm()), 1e-5)
        self.assertIsNotNone(self.model.decoder.proj.lora_A.weight.grad)
        self.assertIsNone(base.bias.grad)


if __name__ == "__main__":
    unittest.main()
