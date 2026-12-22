"""Push-to-talk voice demo in the terminal. Not for visitors: synthetic inventory only.

Run: .venv/bin/python -m pipeline.live_demo            (microphone, push to talk)
     .venv/bin/python -m pipeline.live_demo --wav FILE  (one recorded 16 kHz mono turn)
"""

from __future__ import annotations

import argparse
import uuid
from collections.abc import Iterator

import numpy as np
import sounddevice as sd
import soundfile as sf

from config.loader import load_model_config, load_tts_voice
from handoff.router import StubHandoffTarget
from pipeline.ollama_llm import make_ollama_generate
from pipeline.voice_session import run_voice_session
from session.consent import ConsentGate
from session.state import SessionState
from stt import SAMPLE_RATE as MIC_RATE
from tts import SAMPLE_RATE as SPEAKER_RATE


def mic_turns(device: str | None = None) -> Iterator[np.ndarray]:
    """Yield one recording per push-to-talk press; nothing is written to disk."""
    while True:
        if input("\nPress Enter and speak (q + Enter to quit): ").strip().lower() == "q":
            return
        frames: list[np.ndarray] = []
        with sd.InputStream(
            device=device,
            samplerate=MIC_RATE,
            channels=1,
            dtype="float32",
            callback=lambda data, *_, out=frames: out.append(data[:, 0].copy()),
        ):
            input("Listening... press Enter when done.")
        if frames:
            yield np.concatenate(frames)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wav", help="Use this 16 kHz mono file as the only turn.")
    parser.add_argument("--model", help="Local Ollama model (default from config).")
    # Meeting audio on Linux: input/output device "pulse", picked with PULSE_SOURCE / PULSE_SINK.
    parser.add_argument("--input-device", help="Audio input device name (default: system mic).")
    parser.add_argument(
        "--output-device", help="Audio output device name (default: system output)."
    )
    args = parser.parse_args(argv)

    print("RADDHE DEMO: synthetic inventory, local models only.")
    voice = load_tts_voice()
    model = args.model or load_model_config().default
    if args.wav:
        audio, rate = sf.read(args.wav, dtype="float32")
        turns: Iterator[np.ndarray] = iter([audio])
        if rate != MIC_RATE:
            raise SystemExit(f"--wav must be {MIC_RATE} Hz mono, got {rate} Hz.")
    else:
        turns = mic_turns(args.input_device)

    session_id = f"demo-{uuid.uuid4().hex[:8]}"
    state = SessionState(session_id=session_id, consent_gate=ConsentGate(session_id=session_id))
    crm = StubHandoffTarget()
    llm = make_ollama_generate(model=model, handoff_target=crm)

    def heard_then_think(state: SessionState, text: str, feedback: str | None):
        if feedback is None:
            print(f"You: {text}")
        return llm(state, text, feedback)

    print(f"Model: {model} | Voice: {voice}")
    for spoken in run_voice_session(state, turns, heard_then_think, voice=voice):
        print(f"Assistant: {spoken.text}")
        for _, audio in spoken.chunks:
            sd.play(audio, SPEAKER_RATE, device=args.output_device)
            sd.wait()
    if crm.dispatched:
        print(f"Handoff sent to stub CRM: {len(crm.dispatched)} request(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
