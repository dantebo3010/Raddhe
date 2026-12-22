"""TDD tests for M10 speech-to-text with VAD (synthetic fixture audio only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from session.consent import ConsentGate, ConsentRequiredError
from session.state import SessionState
from stt import SAMPLE_RATE, save_audio, transcribe, transcribe_file

FIXTURE = Path(__file__).parent / "fixtures" / "test.wav"


def test_fixture_transcript_mentions_suv() -> None:
    text = transcribe_file(FIXTURE)
    assert "suv" in text.lower()


def test_silence_returns_empty_text() -> None:
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    assert transcribe(silence) == ""


def _gate(tmp_path: Path, session_id: str) -> ConsentGate:
    return ConsentGate(
        session_id=session_id, log_dir=tmp_path / "logs", media_dir=tmp_path / "media"
    )


def test_save_audio_without_consent_writes_nothing(tmp_path: Path) -> None:
    gate = _gate(tmp_path, "sess-stt-1")

    with pytest.raises(ConsentRequiredError):
        save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)

    assert not (tmp_path / "media").exists()


def test_save_audio_with_audio_consent_writes_under_session_dir(tmp_path: Path) -> None:
    gate = _gate(tmp_path, "sess-stt-2")
    gate.record_consent(granted=True, scope=["audio"])

    written = save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)

    assert written == tmp_path / "media" / "sess-stt-2" / "turn1.wav"
    assert written.is_file()


def test_revoke_consent_deletes_saved_audio(tmp_path: Path) -> None:
    gate = _gate(tmp_path, "sess-stt-3")
    gate.record_consent(granted=True, scope=["audio"])
    written = save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)

    gate.revoke_consent()

    assert not written.exists()
    assert not (tmp_path / "media" / "sess-stt-3").exists()


@pytest.mark.parametrize("name", ["../escape.wav", "sub/turn1.wav", "/abs.wav", ""])
def test_save_audio_rejects_names_outside_session_dir(tmp_path: Path, name: str) -> None:
    gate = _gate(tmp_path, "sess-stt-4")
    gate.record_consent(granted=True, scope=["audio"])

    with pytest.raises(ValueError):
        save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), name, gate)

    assert not any(p.is_file() for p in tmp_path.rglob("*.wav"))


def test_save_audio_without_media_dir_raises(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-stt-5", log_dir=tmp_path / "logs")
    gate.record_consent(granted=True, scope=["audio"])

    with pytest.raises(ValueError):
        save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)


def test_revoke_deletes_saved_audio_even_if_scrub_callback_fails(tmp_path: Path) -> None:
    def failing_scrub() -> None:
        raise RuntimeError("scrub failed")

    gate = ConsentGate(
        session_id="sess-stt-6",
        log_dir=tmp_path / "logs",
        media_dir=tmp_path / "media",
        on_revoke=failing_scrub,
    )
    gate.record_consent(granted=True, scope=["audio"])
    written = save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)

    with pytest.raises(RuntimeError):
        gate.revoke_consent()

    assert not written.exists()


def test_end_session_deletes_saved_audio(tmp_path: Path) -> None:
    gate = _gate(tmp_path, "sess-stt-7")
    state = SessionState(session_id="sess-stt-7", consent_gate=gate)
    gate.record_consent(granted=True, scope=["audio"])
    written = save_audio(np.zeros(SAMPLE_RATE, dtype=np.float32), "turn1.wav", gate)

    state.end_session()

    assert not written.exists()
    assert not (tmp_path / "media" / "sess-stt-7").exists()


def test_end_session_without_saved_audio_is_safe(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-stt-8", log_dir=tmp_path / "logs")
    state = SessionState(session_id="sess-stt-8", consent_gate=gate)

    state.end_session()

    assert not (tmp_path / "media").exists()


def test_transcribe_passes_the_language_to_whisper(monkeypatch) -> None:
    import stt.transcriber as transcriber

    seen = {}

    class FakeSegment:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeModel:
        def transcribe(self, audio, *, language, vad_filter):
            seen["language"], seen["vad_filter"] = language, vad_filter
            return iter([FakeSegment(" hola"), FakeSegment(" amigo ")]), None

    monkeypatch.setattr(transcriber, "_whisper", lambda: FakeModel())
    monkeypatch.setattr(
        transcriber, "get_speech_timestamps", lambda *a, **k: [{"start": 0, "end": 160}]
    )
    assert transcriber.transcribe(np.zeros(16_000, dtype=np.float32), language="es") == "hola amigo"
    assert seen == {"language": "es", "vad_filter": False}  # Silero already gated the audio
