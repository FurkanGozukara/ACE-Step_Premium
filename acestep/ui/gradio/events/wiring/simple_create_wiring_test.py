"""Tests for simple Create tab event wiring helpers."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from acestep.model_downloader import (
    DEFAULT_BASE_DIT_MODEL,
    DEFAULT_PREMIUM_DIT_MODEL,
    DEFAULT_TURBO_DIT_MODEL,
)
from acestep.ui.gradio.events.wiring import simple_create_wiring
from acestep.ui.gradio.events.wiring.simple_create_wiring import (
    _apply_simple_model_change,
    _apply_simple_tier_change,
    _extract_generation_status,
    _format_enhancement_status,
    _format_simple_status,
    _negative_prompt_updates_for_model,
    _sync_negative_prompt_value_debounced,
    _stream_simple_generation,
    build_simple_generation_progress_targets,
    build_simple_generation_wrapper_signature,
)


_WIRING_PATH = Path(simple_create_wiring.__file__)


class SimpleCreateWiringStatusTests(unittest.TestCase):
    """Verify compact simple-tab status formatting."""

    def test_extract_generation_status_formats_backend_slot(self):
        """The advanced status slot should be converted for the simple tab."""

        outputs = [None] * 19
        outputs[18] = "Generation Complete"

        self.assertEqual(
            _extract_generation_status(outputs),
            "Generation complete. Outputs are saved.",
        )

    def test_stream_simple_generation_forwards_injected_progress_arg(self):
        """Simple-tab generation should forward live Gradio progress."""

        calls = []
        backend_outputs = [None] * 63
        backend_outputs[18] = "Preparing generation..."

        def fake_backend(*args, **kwargs):
            calls.append((args, kwargs))
            yield tuple(backend_outputs)

        with patch.object(
            simple_create_wiring.res_h,
            "generate_with_batch_management",
            side_effect=fake_backend,
        ):
            outputs = list(
                _stream_simple_generation(
                    "dit",
                    "llm",
                    ("caption", "lyrics", "progress-sentinel"),
                )
            )

        self.assertEqual(
            calls[0][0],
            ("dit", "llm", "caption", "lyrics", "progress-sentinel"),
        )
        self.assertEqual(calls[0][1], {})
        self.assertEqual(outputs[0][-1], "Preparing generated audio files...")

    def test_simple_generation_progress_targets_latest_song_panel(self):
        """Progress should render on the latest-song preview and status."""

        simple_page = {
            "simple_latest_audio": "latest-audio",
            "simple_status": "latest-status",
        }

        self.assertEqual(
            build_simple_generation_progress_targets(simple_page),
            ["latest-audio", "latest-status"],
        )

    def test_simple_generation_wrapper_signature_exposes_progress(self):
        """Gradio should detect and inject backend progress for the wrapper."""

        signature = build_simple_generation_wrapper_signature()
        parameters = signature.parameters

        self.assertNotIn("dit_handler", parameters)
        self.assertNotIn("llm_handler", parameters)
        self.assertIn("progress", parameters)
        self.assertTrue(hasattr(parameters["progress"].default, "track_tqdm"))

    def test_simple_model_selector_uses_user_input_event(self):
        """Simple model defaults must not rerun for mirrored dropdown updates."""

        source = _WIRING_PATH.read_text(encoding="utf-8")
        self.assertIn('simple_page["simple_model_dropdown"].input', source)
        self.assertNotIn('simple_page["simple_model_dropdown"].change', source)

    def test_simple_model_selector_disables_turbo_negative_prompt(self):
        """Simple model changes should update both negative prompt fields."""

        advanced_update, simple_update = _negative_prompt_updates_for_model(
            "acestep-v15-xl-turbo"
        )
        sft_update, _ = _negative_prompt_updates_for_model("acestep-v15-xl-sft")

        self.assertFalse(advanced_update["interactive"])
        self.assertFalse(simple_update["interactive"])
        self.assertIn("CFG 1", simple_update["info"])
        self.assertTrue(sft_update["interactive"])

    def test_negative_prompt_sync_uses_debounced_input_and_blur(self):
        """Negative prompt sync should have a blur fallback without ping-pong."""

        source = _WIRING_PATH.read_text(encoding="utf-8")
        start = source.index("def _register_negative_prompt_sync_handlers")
        end = source.index("def _sync_negative_prompt_value")
        sync_source = source[start:end]

        self.assertIn(".input(", sync_source)
        self.assertIn(".blur(", sync_source)
        self.assertNotIn(".change(", sync_source)
        self.assertIn('queue=False', sync_source)
        self.assertIn('trigger_mode="multiple"', sync_source)

    def test_debounced_negative_prompt_sync_skips_stale_value(self):
        """Older keystroke events should not overwrite the latest value."""

        request = SimpleNamespace(session_hash="negative-sync-test")

        def mark_stale(_seconds):
            simple_create_wiring._NEGATIVE_PROMPT_SYNC_SEQUENCES[
                "negative-sync-test"
            ] = 999_999

        with patch.object(simple_create_wiring.time, "sleep", side_effect=mark_stale):
            result = _sync_negative_prompt_value_debounced("old text", request)

        self.assertIsInstance(result, dict)
        self.assertNotIn("value", result)

    def test_debounced_negative_prompt_sync_returns_latest_value(self):
        """The latest settled keystroke should still sync normally."""

        request = SimpleNamespace(session_hash="negative-sync-latest")
        with patch.object(simple_create_wiring.time, "sleep", return_value=None):
            result = _sync_negative_prompt_value_debounced(
                " low quality ",
                request,
            )

        self.assertEqual(result, "low quality")

    def test_format_status_compacts_initialization_messages(self):
        """Long init logs should keep the phase and final backend line."""

        status = "Initializing DiT service: acestep-v15-xl-sft\nLoaded on cuda:0"

        self.assertEqual(
            _format_simple_status(status),
            "Loading DiT model...\nLoaded on cuda:0",
        )

    def test_format_status_renames_encoding_phase(self):
        """Encoding messages should read naturally on the simple tab."""

        self.assertEqual(
            _format_simple_status("Encoding & Ready: 1/2"),
            "Encoding audio: 1/2",
        )

    def test_format_enhancement_status_is_compact(self):
        """Enhancement completion should use short simple-tab wording."""

        self.assertEqual(
            _format_enhancement_status("metadata ready", "Caption"),
            "Caption enhanced. Review before generating.\nmetadata ready",
        )

    def test_format_enhancement_status_reports_failure(self):
        """Enhancement failures should be visible in the compact status box."""

        self.assertEqual(
            _format_enhancement_status("5Hz LM not initialized", "Lyrics"),
            "Lyrics enhancement failed.\n5Hz LM not initialized",
        )

    def test_simple_model_selector_applies_turbo_defaults(self):
        """Selecting XL Turbo should update config_path and 8-step model controls."""

        result = _apply_simple_model_change("acestep-v15-xl-turbo", "Custom")

        self.assertEqual(result[0].get("value"), DEFAULT_TURBO_DIT_MODEL)
        self.assertEqual(result[1].get("value"), 8)
        self.assertEqual(result[2].get("value"), 1.0)
        self.assertFalse(result[2].get("visible"))
        self.assertTrue(result[9].get("value"))
        self.assertTrue(result[10].get("value"))
        self.assertTrue(result[11].get("value"))
        self.assertTrue(result[12].get("value"))
        self.assertFalse(result[14].get("value"))
        self.assertFalse(result[15].get("value"))
        self.assertTrue(result[16].get("value"))
        self.assertEqual(result[17].get("value"), "double")
        self.assertEqual(result[18].get("value"), 0.02)
        self.assertEqual(result[19].get("value"), 0.06)
        self.assertEqual(result[20].get("value"), "ode")
        self.assertEqual(result[21].get("value"), "heun")
        self.assertEqual(result[22].get("value"), 0.0)
        self.assertEqual(result[23].get("value"), 0.0)
        self.assertEqual(result[24].get("value"), "")
        self.assertEqual(result[25].get("value"), "haar")
        self.assertIn("XL Turbo", result[-1])

    def test_simple_model_selector_applies_sft_defaults(self):
        """Selecting XL SFT should update config_path and stable controls."""

        result = _apply_simple_model_change("acestep-v15-xl-sft", "Custom")

        self.assertEqual(result[0].get("value"), DEFAULT_PREMIUM_DIT_MODEL)
        self.assertEqual(result[1].get("value"), 50)
        self.assertEqual(result[2].get("value"), 7.0)
        self.assertTrue(result[2].get("visible"))
        self.assertFalse(result[3].get("value"))
        self.assertEqual(result[4].get("value"), 3.0)
        self.assertEqual(result[4].get("minimum"), 1.0)
        self.assertEqual(result[4].get("maximum"), 5.0)
        sft_choices = result[8].get("choices")
        self.assertNotIn("Extract", sft_choices)
        self.assertIn(("Extract - unavailable (Base only)", "Extract"), sft_choices)
        sft_mode_values = [
            choice[1] if isinstance(choice, tuple) else choice
            for choice in sft_choices
        ]
        self.assertIn("Lego", sft_mode_values)
        self.assertTrue(result[9].get("value"))
        self.assertTrue(result[10].get("value"))
        self.assertTrue(result[11].get("value"))
        self.assertTrue(result[13].get("value"))
        self.assertFalse(result[14].get("value"))
        self.assertFalse(result[15].get("value"))
        self.assertFalse(result[16].get("value"))
        self.assertEqual(result[17].get("value"), "double")
        self.assertEqual(result[18].get("value"), 0.0)
        self.assertEqual(result[19].get("value"), 0.0)
        self.assertEqual(result[20].get("value"), "ode")
        self.assertEqual(result[21].get("value"), "heun")
        self.assertEqual(result[22].get("value"), 0.0)
        self.assertEqual(result[23].get("value"), 0.0)
        self.assertEqual(result[24].get("value"), "")
        self.assertEqual(result[25].get("value"), "haar")
        self.assertIn("XL SFT", result[-1])

    def test_simple_model_selector_applies_base_defaults(self):
        """Selecting XL Base should update config_path, base modes, and quality controls."""

        result = _apply_simple_model_change("acestep-v15-xl-base", "Custom")

        self.assertEqual(result[0].get("value"), DEFAULT_BASE_DIT_MODEL)
        self.assertEqual(result[1].get("value"), 64)
        self.assertEqual(result[2].get("value"), 7.0)
        self.assertTrue(result[2].get("visible"))
        self.assertFalse(result[3].get("value"))
        self.assertEqual(result[4].get("value"), 3.0)
        self.assertEqual(result[4].get("minimum"), 1.0)
        self.assertEqual(result[4].get("maximum"), 5.0)
        self.assertIn("Extract", result[8].get("choices"))
        self.assertFalse(result[9].get("value"))
        self.assertFalse(result[10].get("value"))
        self.assertTrue(result[11].get("value"))
        self.assertFalse(result[12].get("value"))
        self.assertFalse(result[16].get("value"))
        self.assertEqual(result[17].get("value"), "double")
        self.assertEqual(result[18].get("value"), 0.0)
        self.assertEqual(result[19].get("value"), 0.0)
        self.assertEqual(result[20].get("value"), "ode")
        self.assertEqual(result[21].get("value"), "heun")
        self.assertEqual(result[22].get("value"), 0.0)
        self.assertEqual(result[23].get("value"), 0.0)
        self.assertEqual(result[24].get("value"), "")
        self.assertEqual(result[25].get("value"), "haar")
        self.assertIn("XL Base", result[-1])

    def test_simple_tier_selector_mirrors_vram_preset(self):
        """Selecting a VRAM preset should update advanced and simple VRAM controls."""

        tier_updates = (
            {"value": True},  # offload_to_cpu
            {"value": False},  # offload_dit_to_cpu
            {"value": False},  # compile
            {"value": "int8_convrot"},  # quantization
            {"value": "pt"},  # backend
            {"value": "acestep-5Hz-lm-4B"},  # LM model
            {"value": True},  # init LM
            {"value": 1, "maximum": 1},  # batch
            {"maximum": 480.0},  # duration
            {"value": "gpu info"},  # display
            {"value": "cpu"},  # device
        )

        with patch(
            "acestep.ui.gradio.events.wiring.simple_create_wiring.gen_h.on_tier_change",
            return_value=tier_updates,
        ):
            result = _apply_simple_tier_change("tier6b", llm_handler=object())

        self.assertEqual(result[0].get("value"), "tier6b")
        self.assertEqual(result[1].get("value"), True)
        self.assertEqual(result[4].get("value"), "int8_convrot")
        self.assertEqual(result[5].get("value"), "int8_convrot")
        self.assertEqual(result[7].get("value"), "acestep-5Hz-lm-4B")
        self.assertEqual(result[12].get("value"), 1)
        self.assertEqual(result[13].get("maximum"), 480.0)
        self.assertEqual(result[14].get("value"), "cpu")
        self.assertIsNot(result[4], result[5])
        self.assertIsNot(result[9], result[12])
        self.assertIsNot(result[10], result[13])
        self.assertIn("tier6b", result[-1])


if __name__ == "__main__":
    unittest.main()
