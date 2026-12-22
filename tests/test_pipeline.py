"""TDD tests for M12: fixture audio -> STT -> session -> stub LLM -> guardrail -> TTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline import run_voice_session
from session.consent import ConsentGate
from session.state import SessionState
from stt import SAMPLE_RATE as STT_RATE
from stt import save_audio
from tools.pricing_guardrail import SAFE_FALLBACK_REPLY
from tools.search_inventory import SearchInventoryInput, search_inventory

FIXTURE = Path(__file__).parent / "fixtures" / "test.wav"


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def __call__(self, text: str, voice: str):
        self.spoken.append(text)
        yield None, None, np.full(10, 0.5, dtype=np.float32)


def _state(tmp_path: Path, session_id: str) -> SessionState:
    return SessionState(
        session_id=session_id, consent_gate=ConsentGate(session_id=session_id, log_dir=tmp_path)
    )


def _fixture_audio() -> np.ndarray:
    samples, rate = sf.read(FIXTURE, dtype="float32")
    assert rate == STT_RATE
    return samples


def test_pipeline_greets_first_then_answers_from_fixture_audio(tmp_path: Path) -> None:
    heard: list[str] = []

    def stub_llm(state: SessionState, user_text: str, feedback: str | None) -> str:
        heard.append(user_text)
        if not state.latest_tool_results:
            result = search_inventory(SearchInventoryInput(query="SUV", max_price_usd=30000))
            state.record_tool_result("search_inventory", result.model_dump())
        car = state.latest_tool_results[0]["result"]["matches"][0]
        return (
            f"I found a {car['year']} {car['make']} {car['model']}, stock {car['stock_number']}, "
            f"listed at ${car['list_price_usd']:,}. Want me to connect you with a human rep?"
        )

    turns = list(
        run_voice_session(
            _state(tmp_path, "sess-pipe-1"), [_fixture_audio()], stub_llm, voice="af_heart"
        )
    )

    assert len(turns) == 2
    greeting, answer = turns
    assert "AI" in greeting.text and "human" in greeting.text
    assert "suv" in heard[0].lower()
    assert "stock TEST-0101" in answer.text and "$20,000" in answer.text
    for turn in turns:
        assert turn.chunks and all(float(np.abs(a).max()) > 0.01 for _, a in turn.chunks)


def test_pipeline_blocks_fake_price_and_speaks_fallback(tmp_path: Path) -> None:
    tts = FakeTTS()

    def lying_llm(state: SessionState, user_text: str, feedback: str | None) -> str:
        return "Great news, that SUV is just $19,999!"

    turns = list(
        run_voice_session(
            _state(tmp_path, "sess-pipe-2"),
            [_fixture_audio()],
            lying_llm,
            voice="v1",
            tts_pipeline=tts,
        )
    )

    assert len(turns) == 2
    assert turns[1].text == SAFE_FALLBACK_REPLY
    assert tts.spoken and not any("19,999" in s for s in tts.spoken)


def test_pipeline_skips_silent_turns(tmp_path: Path) -> None:
    tts = FakeTTS()
    calls: list[str] = []

    def stub_llm(state: SessionState, user_text: str, feedback: str | None) -> str:
        calls.append(user_text)
        return "Hello."

    turns = list(
        run_voice_session(
            _state(tmp_path, "sess-pipe-3"),
            [np.zeros(STT_RATE * 2, dtype=np.float32)],
            stub_llm,
            voice="v1",
            tts_pipeline=tts,
        )
    )

    assert len(turns) == 1
    assert calls == []


def test_pipeline_deletes_saved_audio_when_session_ends(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-pipe-4", log_dir=tmp_path, media_dir=tmp_path / "media")
    state = SessionState(session_id="sess-pipe-4", consent_gate=gate)
    gate.record_consent(granted=True, scope=["audio"])
    saved = save_audio(np.zeros(STT_RATE, dtype=np.float32), "turn1.wav", gate)

    def stub_llm(state: SessionState, user_text: str, feedback: str | None) -> str:
        return "Hello."

    turns = list(
        run_voice_session(
            state,
            [np.zeros(STT_RATE, dtype=np.float32)],
            stub_llm,
            voice="v1",
            tts_pipeline=FakeTTS(),
        )
    )

    assert len(turns) == 1
    assert not saved.exists()


def test_visitor_phrase_with_biometric_or_ssn_word_does_not_crash_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pipeline.voice_session as vs

    calls: list[str] = []

    def stub_llm(state: SessionState, user_text: str, feedback: str | None) -> str:
        calls.append(user_text)
        return "Hello."

    for n, phrase in enumerate(
        ("Does the Strider have biometric entry?", "My social is 123-45-6789.")
    ):
        monkeypatch.setattr(vs, "transcribe", lambda _s, p=phrase, **_: p)
        turns = list(
            run_voice_session(
                _state(tmp_path, f"sess-phrase-{n}"),
                [np.zeros(STT_RATE, dtype=np.float32)],
                stub_llm,
                voice="v1",
                tts_pipeline=FakeTTS(),
            )
        )
        assert len(turns) == 2, phrase
        assert "human sales representative" in turns[1].text
    assert calls == []


def test_spanish_session_speaks_spanish_with_the_spanish_voice(tmp_path: Path) -> None:
    voices: list[str] = []

    class RecordingTTS(FakeTTS):
        def __call__(self, text: str, voice: str):
            voices.append(voice)
            return super().__call__(text, voice)

    tts = RecordingTTS()
    state = SessionState(
        session_id="sess-pipe-es",
        consent_gate=ConsentGate(session_id="sess-pipe-es", log_dir=tmp_path),
        language="es",
    )
    turns = list(run_voice_session(state, [], lambda *_: "", voice="af_heart", tts_pipeline=tts))
    assert "inteligencia artificial" in turns[0].text
    assert voices and set(voices) == {"ef_dora"}
