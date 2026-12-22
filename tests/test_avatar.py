"""TDD tests for the stub avatar boundary interface in avatar/."""

from __future__ import annotations

import dataclasses
import re

import pytest

from avatar import AudioChunk, StubAvatarWorker, VideoFrame
from session.consent import FORBIDDEN_BIOMETRIC_KEYS

PLACEHOLDER_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
AI_LABEL = "AI Assistant"
MAX_ALIGNMENT_DRIFT_MS = 40


def _make_worker(
    ai_label: str = AI_LABEL,
    placeholder_image: bytes = PLACEHOLDER_PNG_HEADER,
) -> StubAvatarWorker:
    return StubAvatarWorker(ai_label=ai_label, placeholder_image=placeholder_image)


def test_audio_chunks_map_to_video_frames_in_order() -> None:
    worker = _make_worker()
    chunks = [
        AudioChunk(samples=b"\x00\x01", sample_rate=16000, timestamp_ms=0),
        AudioChunk(samples=b"\x02\x03", sample_rate=16000, timestamp_ms=20),
        AudioChunk(samples=b"\x04\x05", sample_rate=16000, timestamp_ms=40),
        AudioChunk(samples=b"\x06\x07", sample_rate=16000, timestamp_ms=60),
    ]

    frames = worker.render(chunks)

    assert len(frames) == len(chunks)
    assert all(isinstance(frame, VideoFrame) for frame in frames)
    assert [frame.timestamp_ms for frame in frames] == [chunk.timestamp_ms for chunk in chunks]
    assert all(frame.image == PLACEHOLDER_PNG_HEADER for frame in frames)


def test_frame_timestamps_stay_aligned_within_40ms() -> None:
    worker = _make_worker()
    chunks = [
        AudioChunk(samples=b"\x00\x00", sample_rate=16000, timestamp_ms=0),
        AudioChunk(samples=b"\x01\x01", sample_rate=16000, timestamp_ms=35),
        AudioChunk(samples=b"\x02\x02", sample_rate=16000, timestamp_ms=120),
        AudioChunk(samples=b"\x03\x03", sample_rate=16000, timestamp_ms=250),
        AudioChunk(samples=b"\x04\x04", sample_rate=16000, timestamp_ms=1000),
    ]

    frames = worker.render(chunks)

    assert len(frames) == len(chunks)
    for chunk, frame in zip(chunks, frames, strict=True):
        assert abs(frame.timestamp_ms - chunk.timestamp_ms) <= MAX_ALIGNMENT_DRIFT_MS


def test_every_frame_has_ai_label_and_worker_exposes_disclosure() -> None:
    worker = _make_worker()
    chunks = [
        AudioChunk(samples=b"\x00\x00", sample_rate=16000, timestamp_ms=0),
        AudioChunk(samples=b"\x01\x01", sample_rate=16000, timestamp_ms=25),
    ]

    frames = worker.render(chunks)

    assert len(frames) == 2
    for frame in frames:
        assert isinstance(frame.ai_label, str)
        assert frame.ai_label.strip() != ""
        assert frame.ai_label == AI_LABEL

    disclosure = worker.disclosure_text
    assert isinstance(disclosure, str)
    assert disclosure.strip() != ""
    assert "ai" in disclosure.lower()


def test_stub_worker_rejects_empty_ai_label() -> None:
    with pytest.raises(ValueError, match="ai_label"):
        StubAvatarWorker(ai_label="   ", placeholder_image=PLACEHOLDER_PNG_HEADER)


def test_video_frame_and_audio_chunk_contain_no_biometric_fields() -> None:
    expected_fields = {
        VideoFrame: ["image", "timestamp_ms", "ai_label"],
        AudioChunk: ["samples", "sample_rate", "timestamp_ms"],
    }
    for cls, expected in expected_fields.items():
        assert dataclasses.is_dataclass(cls)
        field_names = [field.name.lower() for field in dataclasses.fields(cls)]
        assert field_names == expected
        for name in field_names:
            for forbidden in FORBIDDEN_BIOMETRIC_KEYS:
                assert forbidden not in name, (
                    f"Forbidden biometric field term {forbidden!r} in {cls.__name__}.{name}"
                )


def test_empty_audio_input_returns_no_frames() -> None:
    worker = _make_worker()

    assert worker.render([]) == []


def test_audio_chunk_and_video_frame_are_frozen_dataclasses() -> None:
    chunk = AudioChunk(samples=b"\x00\x01", sample_rate=16000, timestamp_ms=10)
    frame = VideoFrame(image=PLACEHOLDER_PNG_HEADER, timestamp_ms=10, ai_label=AI_LABEL)

    assert dataclasses.is_dataclass(chunk)
    assert dataclasses.is_dataclass(frame)

    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.timestamp_ms = 20  # type: ignore[misc]

    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.ai_label = "Human"  # type: ignore[misc]


# M15: the on-screen label and spoken disclosure must actually say "AI"


@pytest.mark.parametrize("label", ["Sales Assistant", "Said hello", "Maintenance desk"])
def test_stub_worker_rejects_label_that_does_not_say_ai(label: str) -> None:
    with pytest.raises(ValueError, match="ai_label"):
        StubAvatarWorker(ai_label=label, placeholder_image=PLACEHOLDER_PNG_HEADER)


@pytest.mark.parametrize("label", ["AI assistant", "AI-generated presenter", "ai sales assistant"])
def test_stub_worker_shows_ai_label_on_every_frame(label: str) -> None:
    worker = StubAvatarWorker(ai_label=label, placeholder_image=PLACEHOLDER_PNG_HEADER)
    chunks = [AudioChunk(samples=b"\x00\x00", sample_rate=16000, timestamp_ms=t) for t in (0, 40)]

    assert [frame.ai_label for frame in worker.render(chunks)] == [label, label]


def test_spoken_disclosure_names_ai_and_offers_human() -> None:
    disclosure = _make_worker().disclosure_text
    assert re.search(r"\bAI\b", disclosure)
    assert "human" in disclosure.lower()
