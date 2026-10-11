"""Tests for ``acestep.remote_model_loading`` and the guarded ``_init_weights``."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

from acestep.remote_model_loading import (
    ensure_checkpoint_weights_loaded,
    mark_remote_model_class,
)

_MODEL_CODE_VARIANTS = (
    "acestep.models.base.modeling_acestep_v15_base",
    "acestep.models.sft.modeling_acestep_v15_base",
    "acestep.models.turbo.modeling_acestep_v15_turbo",
    "acestep.models.xl_base.modeling_acestep_v15_xl_base",
    "acestep.models.xl_sft.modeling_acestep_v15_xl_base",
    "acestep.models.xl_turbo.modeling_acestep_v15_xl_turbo",
)


class _TinyModel(nn.Module):
    """Small and large Linear layers plus a norm weight, like the DiT's tensor mix."""

    def __init__(self):
        super().__init__()
        self.small = nn.Linear(8, 8)
        self.large = nn.Linear(320, 320)  # 102400 elements: checked as a large tensor
        self.norm_weight = nn.Parameter(torch.randn(8))


def _state(model):
    return {name: tensor.detach().clone().contiguous() for name, tensor in model.state_dict().items()}


def _reset_like_init_weights(model):
    with torch.no_grad():
        for linear in (model.small, model.large):
            linear.weight.normal_(0.0, 0.02)
            linear.bias.zero_()
        model.norm_weight.fill_(1.0)


def _write_config(folder, config):
    Path(folder, "config.json").write_text(json.dumps(config), encoding="utf-8")


class MarkRemoteModelClassTest(unittest.TestCase):
    def test_folder_without_remote_automodel_code_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(mark_remote_model_class(tmp))
            _write_config(tmp, {"model_type": "acestep"})
            self.assertIsNone(mark_remote_model_class(tmp))
            Path(tmp, "config.json").write_text("not json", encoding="utf-8")
            self.assertIsNone(mark_remote_model_class(tmp))

    def test_registers_the_resolved_class_as_remote_code(self):
        class _Remote:
            _auto_class = None

            @classmethod
            def register_for_auto_class(cls, auto_class="AutoModel"):
                cls._auto_class = auto_class

        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, {"auto_map": {"AutoModel": "modeling_x.Model"}})
            with patch(
                "transformers.dynamic_module_utils.get_class_from_dynamic_module",
                return_value=_Remote,
            ) as resolve:
                self.assertIs(_Remote, mark_remote_model_class(tmp))
        resolve.assert_called_once_with("modeling_x.Model", tmp)
        self.assertEqual("AutoModel", _Remote._auto_class)

    def test_resolution_errors_are_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, {"auto_map": {"AutoModel": "modeling_x.Model"}})
            with patch(
                "transformers.dynamic_module_utils.get_class_from_dynamic_module",
                side_effect=OSError("missing modeling file"),
            ):
                self.assertIsNone(mark_remote_model_class(tmp))


class EnsureCheckpointWeightsLoadedTest(unittest.TestCase):
    def test_intact_load_is_left_alone(self):
        model = _TinyModel()
        with tempfile.TemporaryDirectory() as tmp:
            save_file(_state(model), str(Path(tmp, "model.safetensors")))
            self.assertEqual(0, ensure_checkpoint_weights_loaded(model, tmp))

    def test_weights_reset_after_loading_are_reloaded(self):
        model = _TinyModel()
        saved = _state(model)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(saved, str(Path(tmp, "model.safetensors")))
            _reset_like_init_weights(model)
            self.assertEqual(len(saved), ensure_checkpoint_weights_loaded(model, tmp, label="DiT"))
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(saved[name], tensor), name)

    def test_sharded_checkpoint_follows_the_index(self):
        model = _TinyModel()
        saved = _state(model)
        shards = {
            "model-00001-of-00002.safetensors": {k: v for k, v in saved.items() if k.startswith("small.")},
            "model-00002-of-00002.safetensors": {k: v for k, v in saved.items() if not k.startswith("small.")},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for file_name, tensors in shards.items():
                save_file(tensors, str(Path(tmp, file_name)))
            weight_map = {name: file_name for file_name, tensors in shards.items() for name in tensors}
            Path(tmp, "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )
            _reset_like_init_weights(model)
            self.assertEqual(len(saved), ensure_checkpoint_weights_loaded(model, tmp))
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(saved[name], tensor), name)

    def test_folder_without_safetensors_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(0, ensure_checkpoint_weights_loaded(object(), tmp))

    def test_weights_that_cannot_be_reloaded_raise(self):
        class _CopiedStateModel(_TinyModel):
            def state_dict(self, *args, **kwargs):
                return {k: v.clone() for k, v in super().state_dict(*args, **kwargs).items()}

        model = _CopiedStateModel()
        with tempfile.TemporaryDirectory() as tmp:
            save_file(_state(model), str(Path(tmp, "model.safetensors")))
            _reset_like_init_weights(model)
            with self.assertRaises(RuntimeError):
                ensure_checkpoint_weights_loaded(model, tmp)


class GuardedInitWeightsTest(unittest.TestCase):
    """Every model-code variant's ``_init_weights`` must leave loaded tensors alone."""

    def _modules(self, modeling):
        linear = nn.Linear(4, 4)
        norm = modeling.Qwen3RMSNorm(4)
        with torch.no_grad():
            linear.weight.fill_(0.5)
            linear.bias.fill_(0.25)
            norm.weight.fill_(3.0)
        return linear, norm

    def test_loaded_tensors_are_kept(self):
        host = SimpleNamespace(config=SimpleNamespace(initializer_range=0.02))
        for module_name in _MODEL_CODE_VARIANTS:
            with self.subTest(module_name):
                modeling = importlib.import_module(module_name)
                linear, norm = self._modules(modeling)
                for tensor in (linear.weight, linear.bias, norm.weight):
                    tensor._is_hf_initialized = True
                modeling.AceStepPreTrainedModel._init_weights(host, linear)
                modeling.AceStepPreTrainedModel._init_weights(host, norm)
                self.assertTrue(torch.all(linear.weight == 0.5))
                self.assertTrue(torch.all(linear.bias == 0.25))
                self.assertTrue(torch.all(norm.weight == 3.0))

    def test_new_tensors_are_still_initialized(self):
        host = SimpleNamespace(config=SimpleNamespace(initializer_range=0.02))
        for module_name in _MODEL_CODE_VARIANTS:
            with self.subTest(module_name):
                modeling = importlib.import_module(module_name)
                linear, norm = self._modules(modeling)
                modeling.AceStepPreTrainedModel._init_weights(host, linear)
                modeling.AceStepPreTrainedModel._init_weights(host, norm)
                self.assertFalse(torch.all(linear.weight == 0.5))
                self.assertTrue(torch.all(linear.bias == 0.0))
                self.assertTrue(torch.all(norm.weight == 1.0))


if __name__ == "__main__":
    unittest.main()
