"""TDD tests for M11 text-to-speech (Kokoro, streamed by sentence, guardrail first)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config.loader import load_tts_voice
from tts import SAMPLE_RATE, GuardrailBlockedError, speak, split_sentences


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, text: str, voice: str):
        self.calls.append((text, voice))
        yield None, None, np.full(100, 0.5, dtype=np.float32)


def test_split_sentences_keeps_decimals_and_prices_whole() -> None:
    text = "Hi there. The price is $10,000.50 at 5.0% APR! Want a human?"
    assert split_sentences(text) == [
        "Hi there.",
        "The price is $10,000.50 at 5.0% APR!",
        "Want a human?",
    ]


def test_speak_streams_one_chunk_per_sentence_with_configured_voice() -> None:
    fake = FakePipeline()

    chunks = list(
        speak("Hello. I'm an AI assistant.", latest_tool_results=[], voice="v1", pipeline=fake)
    )

    assert [sentence for sentence, _ in chunks] == ["Hello.", "I'm an AI assistant."]
    assert fake.calls == [("Hello.", "v1"), ("I'm an AI assistant.", "v1")]
    assert all(audio.dtype == np.float32 and audio.size == 100 for _, audio in chunks)


def test_speak_runs_guardrail_before_any_synthesis() -> None:
    fake = FakePipeline()

    with pytest.raises(GuardrailBlockedError):
        speak("Hello. It's only $9,999 today.", latest_tool_results=[], voice="v1", pipeline=fake)

    assert fake.calls == []


def test_load_tts_voice_reads_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TTS_VOICE", raising=False)
    env = tmp_path / ".env"
    env.write_text("TTS_VOICE=af_heart\n", encoding="utf-8")

    assert load_tts_voice(env) == "af_heart"


def test_load_tts_voice_without_setting_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TTS_VOICE", raising=False)

    with pytest.raises(ValueError):
        load_tts_voice(tmp_path / "missing.env")


def test_speak_with_real_kokoro_produces_audio() -> None:
    chunks = list(speak("Hello. I'm an AI assistant.", latest_tool_results=[], voice="af_heart"))

    assert [sentence for sentence, _ in chunks] == ["Hello.", "I'm an AI assistant."]
    for _, audio in chunks:
        assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
        assert audio.size > SAMPLE_RATE // 10
        assert float(np.abs(audio).max()) > 0.01


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "cero"),
        (1, "uno"),
        (15, "quince"),
        (16, "dieciséis"),
        (21, "veintiuno"),
        (22, "veintidós"),
        (26, "veintiséis"),
        (31, "treinta y uno"),
        (99, "noventa y nueve"),
        (100, "cien"),
        (101, "ciento uno"),
        (500, "quinientos"),
        (700, "setecientos"),
        (900, "novecientos"),
        (1000, "mil"),
        (1001, "mil uno"),
        (2024, "dos mil veinticuatro"),
        (21000, "veintiún mil"),
        (25000, "veinticinco mil"),
        (35000, "treinta y cinco mil"),
        (100000, "cien mil"),
        (101000, "ciento un mil"),
        (999999, "novecientos noventa y nueve mil novecientos noventa y nueve"),
        (1000000, "un millón"),
        (2500000, "dos millones quinientos mil"),
        (
            999999999,
            "novecientos noventa y nueve millones novecientos noventa y nueve mil"
            " novecientos noventa y nueve",
        ),
    ],
)
def test_spanish_integer_words(n: int, words: str) -> None:
    from tts.spanish_numbers import integer_to_spanish

    assert integer_to_spanish(n) == words


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Cuesta $25,000.", "Cuesta veinticinco mil dólares."),
        ("Son 25,000 dólares.", "Son veinticinco mil dólares."),
        ("Cuesta $20,500.50.", "Cuesta veinte mil quinientos dólares con cincuenta centavos."),
        ("Cuesta $1.", "Cuesta un dólar."),
        ("Cuesta $1,000,000.", "Cuesta un millón de dólares."),
        ("La tasa es 4.9%.", "La tasa es cuatro coma nueve por ciento."),
        ("La tasa es 5%.", "La tasa es cinco por ciento."),
        ("Tiene 35,000 millas.", "Tiene treinta y cinco mil millas."),
        ("Es un 2024.", "Es un dos mil veinticuatro."),
        ("Sin cifras aquí.", "Sin cifras aquí."),
    ],
)
def test_spanish_figures_are_spoken_as_words(text: str, spoken: str) -> None:
    from tts.spanish_numbers import spell_figures

    assert spell_figures(text) == spoken


TOOL_PRICE = [{"tool": "get_vehicle_pricing", "result": {"found": True, "list_price_usd": 25000}}]


def test_spanish_speech_says_words_but_yields_digits() -> None:
    fake = FakePipeline()

    chunks = list(
        speak(
            "Cuesta $25,000.",
            latest_tool_results=TOOL_PRICE,
            voice="ef_dora",
            pipeline=fake,
            language="es",
        )
    )

    assert [sentence for sentence, _ in chunks] == ["Cuesta $25,000."]
    assert fake.calls == [("Cuesta veinticinco mil dólares.", "ef_dora")]


def test_english_speech_keeps_digits() -> None:
    fake = FakePipeline()

    list(speak("It is $25,000.", latest_tool_results=TOOL_PRICE, voice="v1", pipeline=fake))

    assert fake.calls == [("It is $25,000.", "v1")]
