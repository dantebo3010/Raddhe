"""Typed configuration loader for handoff scoring (config/handoff.json) and local models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator

DEFAULT_HANDOFF_CONFIG_PATH = Path(__file__).resolve().parent / "handoff.json"

_REQUIRED_SIGNALS: frozenset[str] = frozenset(
    {
        "vehicle_identified",
        "budget_range",
        "trade_in_or_financing",
        "test_drive_or_callback",
        "buying_timeline",
    }
)


class ModelConfig(BaseModel):
    """Local Ollama model defaults (no production or US-hosted endpoints)."""

    default: str = "qwen2.5:14b-instruct"
    fast_alternative: str = "qwen2.5:7b-instruct"
    fast_alternative_think: bool = False
    ollama_url: str = "http://localhost:11434/api/chat"

    @field_validator("ollama_url")
    @classmethod
    def validate_local_only_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError("Model endpoint must remain local-only during development.")
        return value


class ReadinessConfig(BaseModel):
    """Provisional handoff scoring config loaded from config/handoff.json."""

    status: str = Field(default="provisional", alias="_status")
    threshold: int = Field(gt=0)
    weights: dict[str, int]
    models: ModelConfig = Field(default_factory=ModelConfig)

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, value: dict[str, int]) -> dict[str, int]:
        missing = _REQUIRED_SIGNALS - set(value.keys())
        if missing:
            raise ValueError(f"Missing required handoff signal weights: {sorted(missing)}")
        for key, weight in value.items():
            if weight < 0:
                raise ValueError(f"Weight for '{key}' must be non-negative (got {weight}).")
        return value


def load_model_config() -> ModelConfig:
    """Return local-only Ollama model defaults."""
    return ModelConfig()


def load_readiness_config(path: Path | None = None) -> ReadinessConfig:
    """Load and validate provisional handoff configuration from config/handoff.json."""
    target = path or DEFAULT_HANDOFF_CONFIG_PATH
    raw: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    return ReadinessConfig.model_validate(raw)


DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_tts_voice(env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Return the Kokoro voice from TTS_VOICE (environment, then .env); no default until M13."""
    voice = os.environ.get("TTS_VOICE") or dotenv_values(env_path).get("TTS_VOICE") or ""
    if not voice.strip():
        raise ValueError("TTS_VOICE is not set; choose a voice (M13) and set it in .env.")
    return voice.strip()
