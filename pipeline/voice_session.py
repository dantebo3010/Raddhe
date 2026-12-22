"""Voice session loop: greet, then per audio turn STT -> session -> LLM -> guardrail -> TTS."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from session.consent import BiometricCaptureForbiddenError, ProhibitedPIIError
from session.state import SessionState
from stt import transcribe
from tools.pricing_guardrail import generate_verified_reply
from tts import speak
from tts.speaker import SPANISH_VOICE

GenerateFn = Callable[[SessionState, str, str | None], str | Mapping[str, Any]]

# Spoken when a visitor says something the session must not store (biometrics, SSN-like numbers).
REFUSAL_TEXT = (
    "I can't take that kind of personal detail here. "
    "A human sales representative can help you with that."
)
REFUSAL_TEXT_ES = (
    "No puedo recibir ese tipo de dato personal aquí. "
    "Un representante de ventas humano puede ayudarle con eso."
)


@dataclass(frozen=True)
class SpokenTurn:
    """One assistant utterance and its synthesized (sentence, audio) chunks."""

    text: str
    chunks: list[tuple[str, np.ndarray]]


def _say(
    text: str,
    latest: Sequence[Mapping[str, Any]],
    prior: Sequence[Mapping[str, Any]],
    voice: str,
    tts_pipeline: Callable[..., Any] | None,
    language: str = "en",
) -> SpokenTurn:
    # shortcut: buffers one utterance's audio; stream chunks once there is a live audio output.
    stream = speak(
        text,
        latest_tool_results=latest,
        prior_tool_results=prior,
        voice=voice,
        pipeline=tts_pipeline,
        language=language,
    )
    return SpokenTurn(text=text, chunks=list(stream))


def run_voice_session(
    state: SessionState,
    audio_turns: Iterable[np.ndarray],
    generate_fn: GenerateFn,
    *,
    voice: str,
    tts_pipeline: Callable[..., Any] | None = None,
) -> Iterator[SpokenTurn]:
    """Speak the AI-disclosing greeting first, then answer each non-silent audio turn.

    Session media is deleted when the loop stops for any reason (end, error, or early close).
    """
    try:
        yield from _run_turns(state, audio_turns, generate_fn, voice, tts_pipeline)
    finally:
        state.end_session()


def _run_turns(
    state: SessionState,
    audio_turns: Iterable[np.ndarray],
    generate_fn: GenerateFn,
    voice: str,
    tts_pipeline: Callable[..., Any] | None,
) -> Iterator[SpokenTurn]:
    lang = state.language
    if lang == "es":
        voice = SPANISH_VOICE  # the English voice can't pronounce Spanish
    refusal = REFUSAL_TEXT_ES if lang == "es" else REFUSAL_TEXT
    yield _say(state.opening_greeting(), [], [], voice, tts_pipeline, lang)
    for samples in audio_turns:
        user_text = transcribe(samples, language=lang)
        if not user_text:
            continue
        try:
            state.begin_turn(user_text)
        except (BiometricCaptureForbiddenError, ProhibitedPIIError):
            yield _say(refusal, [], [], voice, tts_pipeline, lang)
            continue
        outcome = generate_verified_reply(
            lambda feedback, text=user_text: generate_fn(state, text, feedback),
            state.latest_tool_results,
            prior_tool_results=state.prior_tool_results,
            language=lang,
        )
        state.record_assistant_turn(outcome.reply_text)
        yield _say(
            outcome.reply_text,
            state.latest_tool_results,
            state.prior_tool_results,
            voice,
            tts_pipeline,
            lang,
        )
