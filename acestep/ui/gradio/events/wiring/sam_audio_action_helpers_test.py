"""Tests for SAM Audio Segment UI action helpers."""

import unittest
from unittest.mock import patch

from acestep.ui.gradio.events.wiring.sam_audio_action_helpers import apply_vram_preset

_RANKER_UPDATE_INDEX = 3
_JUDGE_ASSETS = "acestep.sam_audio_segment.ranker_availability.local_judge_assets_available"


class ApplyVramPresetTests(unittest.TestCase):
    """Verify SAM VRAM preset updates only select installed rankers."""

    def test_judge_preset_falls_back_when_judge_is_not_installed(self) -> None:
        """The 32GB preset must not select a Judge ranker that is not downloaded."""

        with patch(_JUDGE_ASSETS, return_value=False):
            updates = apply_vram_preset("32gb_quality")

        self.assertEqual("none", updates[_RANKER_UPDATE_INDEX])

    def test_judge_preset_keeps_judge_when_installed(self) -> None:
        """An installed Judge checkpoint keeps the preset's Judge ranker."""

        with patch(_JUDGE_ASSETS, return_value=True):
            updates = apply_vram_preset("32gb_quality")

        self.assertEqual("judge", updates[_RANKER_UPDATE_INDEX])


if __name__ == "__main__":
    unittest.main()
