"""Tests for running the installer's HF_model_downloader.py from the app."""

import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from acestep import hf_model_downloader_bridge as bridge
from acestep.core.generation.cancellation import is_generation_active


_FAKE_DOWNLOADER = textwrap.dedent(
    """
    import json
    import sys

    print("ARGS " + json.dumps(sys.argv[1:]))
    sys.stdout.write("model.safetensors: 50%\\rmodel.safetensors: 100%\\n")
    if "broken-model" in sys.argv:
        print("  Failed: 1")
        print("[ERROR] 1 file downloads failed.")
        sys.exit(1)
    print("[SUCCESS] ACE-Step downloads completed successfully.")
    """
)


class FindHfModelDownloaderTests(unittest.TestCase):
    """Locating the installer downloader next to the app folder."""

    def test_finds_script_in_folder_that_contains_the_app(self):
        """The installer layout keeps the script beside the app folder."""

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            app_root = root / "ACE-Step_Premium"
            app_root.mkdir()
            script = root / bridge.HF_MODEL_DOWNLOADER_FILENAME
            script.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {"ACESTEP_PROJECT_ROOT": str(app_root)}), patch.object(
                bridge, "_REPO_ROOT", app_root
            ):
                found = bridge.find_hf_model_downloader()

        self.assertEqual(found, script.resolve())

    def test_returns_none_when_script_is_absent(self):
        """No script means no installer download path."""

        with tempfile.TemporaryDirectory() as tmp_dir:
            app_root = Path(tmp_dir) / "ACE-Step_Premium"
            app_root.mkdir()
            with patch.dict(os.environ, {"ACESTEP_PROJECT_ROOT": str(app_root)}), patch.object(
                bridge, "_REPO_ROOT", app_root
            ):
                self.assertIsNone(bridge.find_hf_model_downloader())
                self.assertIsNone(bridge.run_hf_model_downloader(["vae"], app_root / "models"))


class RunHfModelDownloaderTests(unittest.TestCase):
    """Running the downloader script as a hidden subprocess."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.app_root = root / "ACE-Step_Premium"
        self.app_root.mkdir()
        (root / bridge.HF_MODEL_DOWNLOADER_FILENAME).write_text(
            _FAKE_DOWNLOADER,
            encoding="utf-8",
        )
        env_patch = patch.dict(os.environ, {"ACESTEP_PROJECT_ROOT": str(self.app_root)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def _run(self, keys):
        """Run the bridge and capture the output it mirrors to stdout."""

        captured = io.BytesIO()
        stream = io.TextIOWrapper(captured, encoding="utf-8")
        with patch.object(sys, "stdout", stream):
            result = bridge.run_hf_model_downloader(keys, self.app_root / "models")
            stream.flush()
        return result, captured.getvalue().decode("utf-8")

    def test_passes_targets_and_model_dir_and_mirrors_progress(self):
        """The script gets --model/--dir arguments and its progress reaches the console."""

        result, output = self._run(["ACEStep_1_5_XL_SFT_BF16", "ACEStep_1_5_XL_SFT_BF16"])

        success, message = result
        self.assertTrue(success)
        self.assertIn("ACEStep_1_5_XL_SFT_BF16 ready", message)
        args_line = next(line for line in output.splitlines() if line.startswith("ARGS "))
        self.assertEqual(
            json.loads(args_line[len("ARGS "):]),
            [
                "--model",
                "ACEStep_1_5_XL_SFT_BF16",
                "--dir",
                str((self.app_root / "models").resolve()),
            ],
        )
        self.assertIn("50%\rmodel.safetensors: 100%", output)
        self.assertFalse(is_generation_active())

    def test_reports_failure_with_downloader_summary(self):
        """A failing run returns the downloader's closing lines."""

        result, _output = self._run(["broken-model"])

        success, message = result
        self.assertFalse(success)
        self.assertIn("exit code 1", message)
        self.assertIn("[ERROR] 1 file downloads failed.", message)
        self.assertFalse(is_generation_active())


if __name__ == "__main__":
    unittest.main()
