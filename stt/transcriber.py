"""Local speech-to-text: Silero VAD gates audio before faster-whisper transcribes it."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from silero_vad import get_speech_timestamps, load_silero_vad

from session.consent import ConsentGate

SAMPLE_RATE = 16_000
WHISPER_MODEL = "large-v3-turbo"  # downloaded from Hugging Face on first use


@cache
def _vad_model():
    # Weights ship inside the silero-vad package; nothing is downloaded.
    return load_silero_vad(onnx=True)


@cache
def _whisper() -> WhisperModel:
    # "auto" picks the CUDA GPU when one is present, else the CPU.
    return WhisperModel(WHISPER_MODEL, device="auto", compute_type="auto")


def _check_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz.")
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Expected mono audio (1-D samples).")
    return audio


def transcribe(samples: np.ndarray, sample_rate: int = SAMPLE_RATE, language: str = "en") -> str:
    """Return the transcript of speech in samples, or "" when VAD finds no speech."""
    audio = _check_audio(samples, sample_rate)
    speech = get_speech_timestamps(torch.from_numpy(audio), _vad_model(), sampling_rate=SAMPLE_RATE)
    if not speech:
        return ""  # Whisper hallucinates text on silence, so never call it here.
    voiced = np.concatenate([audio[s["start"] : s["end"]] for s in speech])
    segments, _ = _whisper().transcribe(voiced, language=language, vad_filter=False)
    return "".join(s.text for s in segments).strip()


def transcribe_file(path: Path) -> str:
    """Transcribe a 16 kHz mono audio file held in memory; nothing is written."""
    samples, sample_rate = sf.read(path, dtype="float32")
    return transcribe(samples, sample_rate)


def save_audio(samples: np.ndarray, name: str, gate: ConsentGate) -> Path:
    """Write audio into the session's media dir, which revoking consent deletes."""
    gate.require_storage_consent("audio")
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"Audio name must be a bare file name, got {name!r}.")
    audio = _check_audio(samples, SAMPLE_RATE)
    path = gate.session_media_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SAMPLE_RATE)
    return path
