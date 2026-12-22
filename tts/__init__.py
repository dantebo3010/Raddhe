"""Text-to-speech: guardrail-checked replies spoken sentence by sentence."""

from tts.speaker import SAMPLE_RATE, GuardrailBlockedError, speak, split_sentences

__all__ = ["SAMPLE_RATE", "GuardrailBlockedError", "speak", "split_sentences"]
