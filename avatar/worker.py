"""Stub avatar worker interface using the standard library only."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_DEFAULT_DISCLOSURE_TEXT = (
    "Hello, I am an AI sales assistant, not a human. "
    "You can ask to speak with a human sales representative at any point."
)


@dataclass(frozen=True)
class AudioChunk:
    """Single timestamped chunk of synthesized audio for avatar rendering."""

    samples: bytes
    sample_rate: int
    timestamp_ms: int


@dataclass(frozen=True)
class VideoFrame:
    """Single timestamped video frame carrying a mandatory AI label."""

    image: bytes
    timestamp_ms: int
    ai_label: str


class StubAvatarWorker:
    """Placeholder avatar worker returning a static frame per audio chunk."""

    def __init__(self, ai_label: str, placeholder_image: bytes) -> None:
        if not isinstance(ai_label, str) or not re.search(r"\bAI\b", ai_label, re.IGNORECASE):
            raise ValueError("ai_label must be a string that says 'AI' (Rule 3 disclosure).")
        self.ai_label = ai_label
        self.placeholder_image = placeholder_image

    @property
    def disclosure_text(self) -> str:
        """Return spoken AI disclosure text for the avatar session."""
        return _DEFAULT_DISCLOSURE_TEXT

    def render(self, chunks: Iterable[AudioChunk]) -> list[VideoFrame]:
        """Return one placeholder video frame aligned to each input audio chunk."""
        return [
            VideoFrame(
                image=self.placeholder_image,
                timestamp_ms=chunk.timestamp_ms,
                ai_label=self.ai_label,
            )
            for chunk in chunks
        ]
