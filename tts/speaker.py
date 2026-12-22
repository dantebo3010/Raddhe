"""Kokoro text-to-speech: check a reply with the guardrail, then speak it sentence by sentence."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cache
from typing import Any

import numpy as np

from tools.pricing_guardrail import check_reply
from tts.spanish_numbers import spell_figures

SAMPLE_RATE = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"
SPANISH_VOICE = "ef_dora"
_KOKORO_LANG = {"en": "a", "es": "e"}  # Kokoro lang codes: American English, Spanish

# Split only on whitespace after . ! ? so "$10,000.50" and "5.0%" stay whole.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


class GuardrailBlockedError(ValueError):
    """Raised when a reply fails the guardrail; nothing is synthesized."""


def split_sentences(text: str) -> list[str]:
    """Split reply text into sentences for streamed synthesis."""
    return [s.strip() for s in _SENTENCE_END_RE.split(text) if s.strip()]


@cache
def _kokoro_pipeline(language: str = "en") -> Callable[..., Any]:
    from kokoro import KPipeline  # imported lazily: loading Kokoro takes seconds

    return KPipeline(lang_code=_KOKORO_LANG[language], repo_id=KOKORO_REPO)


def speak(
    reply_text: str,
    *,
    latest_tool_results: Sequence[Mapping[str, Any]],
    voice: str,
    pipeline: Callable[..., Any] | None = None,
    prior_tool_results: Sequence[Mapping[str, Any]] = (),
    language: str = "en",
) -> Iterator[tuple[str, np.ndarray]]:
    """Check reply_text, then return a stream of (sentence, float32 audio at SAMPLE_RATE)."""
    result = check_reply(
        reply_text,
        latest_tool_results=latest_tool_results,
        prior_tool_results=prior_tool_results,
        language=language,
    )
    if not result.passed:
        raise GuardrailBlockedError(result.reason)
    # The Spanish voice misreads "$25,000" and "4.9%": it hears the words, the page keeps digits.
    spoken = spell_figures if language == "es" else None
    return _synthesize(
        split_sentences(reply_text), voice, pipeline or _kokoro_pipeline(language), spoken
    )


def _synthesize(
    sentences: list[str],
    voice: str,
    pipeline: Callable[..., Any],
    spoken: Callable[[str], str] | None = None,
) -> Iterator[tuple[str, np.ndarray]]:
    for sentence in sentences:
        said = spoken(sentence) if spoken else sentence
        parts = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(said, voice=voice)]
        yield sentence, np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
