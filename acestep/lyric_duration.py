"""Lyric-density duration floor shared by LM code planning and DiT metadata."""

from __future__ import annotations

import math
import re
from typing import Optional

from loguru import logger

from acestep.constants import DURATION_MAX


def context_prefers_full_time_tempo(context: str) -> bool:
    """Return whether low BPM is likely a half-time genre guess."""

    text = (context or "").lower()
    return bool(
        re.search(
            r"\b(rap|hip[-\s]?hop|trap|drill|grime|pop[-\s]?rap|808|boom[-\s]?bap|r&b|rnb)\b",
            text,
        )
    )


def stabilize_lm_duration(
    audio_duration: Optional[float],
    lyrics: str,
    caption: str = "",
) -> Optional[float]:
    """Prevent LM auto-duration from underfitting long lyrical songs."""

    if audio_duration is None or audio_duration <= 0:
        return audio_duration
    min_duration = minimum_duration_for_lyrics(lyrics, caption=caption)
    if min_duration is None or audio_duration >= min_duration:
        return audio_duration

    stabilized = float(min(DURATION_MAX, min_duration))
    logger.info(
        "[metadata] Raised LM-derived duration {:.1f}s -> {:.1f}s for lyric density.",
        audio_duration,
        stabilized,
    )
    return stabilized


def minimum_duration_for_lyrics(lyrics: str, caption: str = "") -> Optional[int]:
    """Estimate a conservative minimum duration from lyric density."""

    lyric_text = str(lyrics or "")
    if not lyric_text.strip() or "[instrumental]" in lyric_text.lower():
        return None

    without_tags = re.sub(r"\[[^\]]+\]", " ", lyric_text)
    words = re.findall(r"[A-Za-z0-9']+", without_tags)
    if len(words) < 80:
        return None

    context = " ".join([str(caption or ""), lyric_text])
    max_words_per_second = 2.35 if context_prefers_full_time_tempo(context) else 2.10
    return int(math.ceil(len(words) / max_words_per_second))
