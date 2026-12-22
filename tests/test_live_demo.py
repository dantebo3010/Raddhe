"""Device routing for the live demo, so it can talk through a call app (e.g. Google Meet)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np

from pipeline import live_demo


def test_mic_turns_records_from_chosen_input_device(monkeypatch):
    opened: dict = {}

    @contextlib.contextmanager
    def fake_stream(**kwargs):
        opened.update(kwargs)
        kwargs["callback"](np.ones((4, 1), dtype="float32"))
        yield

    answers = iter(["", "", "q"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    monkeypatch.setattr(live_demo.sd, "InputStream", fake_stream)

    turns = list(live_demo.mic_turns(device="meet_sink.monitor"))

    assert opened["device"] == "meet_sink.monitor"
    assert len(turns) == 1


def test_main_plays_replies_on_chosen_output_device(monkeypatch, tmp_path):
    wav = tmp_path / "turn.wav"
    import soundfile as sf

    sf.write(wav, np.zeros(1600, dtype="float32"), live_demo.MIC_RATE)
    played: list = []
    reply = SimpleNamespace(text="Hi, I'm an AI assistant.", chunks=[("Hi", np.zeros(10))])

    monkeypatch.setattr(live_demo, "load_tts_voice", lambda: "af_heart")
    monkeypatch.setattr(live_demo, "load_model_config", lambda: SimpleNamespace(default="m"))
    monkeypatch.setattr(live_demo, "make_ollama_generate", lambda **_: None)
    monkeypatch.setattr(live_demo, "run_voice_session", lambda *a, **k: iter([reply]))
    monkeypatch.setattr(
        live_demo.sd, "play", lambda audio, rate, device=None: played.append(device)
    )
    monkeypatch.setattr(live_demo.sd, "wait", lambda: None)

    assert live_demo.main(["--wav", str(wav), "--output-device", "meet_mic"]) == 0
    assert played == ["meet_mic"]
