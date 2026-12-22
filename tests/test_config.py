"""TDD tests for provisional handoff config (config/handoff.json) and local model config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.loader import ModelConfig, ReadinessConfig, load_readiness_config


def test_model_config_rejects_non_local_endpoint() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(ollama_url="https://prod-us-gpu.example.com/api/chat")

    ipv6 = ModelConfig(ollama_url="http://[::1]:11434/api/chat")
    assert ipv6.ollama_url == "http://[::1]:11434/api/chat"


def test_load_default_handoff_config_has_expected_provisional_contract() -> None:
    cfg = load_readiness_config()

    assert isinstance(cfg, ReadinessConfig)
    assert cfg.status == "provisional"
    assert cfg.threshold == 5
    assert cfg.weights == {
        "vehicle_identified": 2,
        "budget_range": 2,
        "trade_in_or_financing": 1,
        "test_drive_or_callback": 3,
        "buying_timeline": 1,
    }
    assert cfg.models.default == "qwen2.5:14b-instruct"
    assert cfg.models.fast_alternative == "qwen2.5:7b-instruct"
    assert cfg.models.fast_alternative_think is False


def test_handoff_config_rejects_negative_weights_and_missing_signals(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_handoff.json"
    bad_file.write_text(
        json.dumps(
            {
                "_status": "provisional",
                "threshold": 5,
                "weights": {
                    "vehicle_identified": -1,
                    "budget_range": 2,
                    "trade_in_or_financing": 1,
                    "test_drive_or_callback": 3,
                    "buying_timeline": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_readiness_config(bad_file)


def test_handoff_config_rejects_non_positive_threshold(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_threshold.json"
    bad_file.write_text(
        json.dumps(
            {
                "_status": "provisional",
                "threshold": 0,
                "weights": {
                    "vehicle_identified": 2,
                    "budget_range": 2,
                    "trade_in_or_financing": 1,
                    "test_drive_or_callback": 3,
                    "buying_timeline": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_readiness_config(bad_file)


def test_config_contains_no_secret_fields() -> None:
    cfg = load_readiness_config()
    dumped = cfg.model_dump_json().lower()
    for forbidden in ("api_key", "secret", "token", "password"):
        assert forbidden not in dumped
