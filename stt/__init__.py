"""Speech-to-text with voice activity detection."""

from stt.transcriber import SAMPLE_RATE, save_audio, transcribe, transcribe_file

__all__ = ["SAMPLE_RATE", "save_audio", "transcribe", "transcribe_file"]
