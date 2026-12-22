"""Config-driven handoff readiness scoring against provisional signals in config/handoff.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from session.state import SessionState

DEFAULT_HANDOFF_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "handoff.json"

HandoffTrigger = Literal["none", "readiness_threshold_met", "explicit_human_request"]

_EXPECTED_SIGNALS: tuple[str, ...] = (
    "vehicle_identified",
    "budget_range",
    "trade_in_or_financing",
    "test_drive_or_callback",
    "buying_timeline",
)


class HandoffConfig(BaseModel):
    """Typed handoff scoring thresholds and signal weights loaded from JSON."""

    threshold: int = Field(gt=0)
    weights: dict[str, int]

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, value: dict[str, int]) -> dict[str, int]:
        missing = set(_EXPECTED_SIGNALS) - set(value.keys())
        if missing:
            raise ValueError(f"Missing required handoff signal weights: {sorted(missing)}")
        for key, weight in value.items():
            if weight < 0:
                raise ValueError(f"Weight for '{key}' must be non-negative (got {weight}).")
        return value


class HandoffScoreResult(BaseModel):
    """Result of scoring session signals against config/handoff.json."""

    score: int
    threshold: int
    ready_for_handoff: bool
    reason: Literal["none", "threshold_met", "explicit_human_request"]
    breakdown: dict[str, int]
    signals_matched: tuple[str, ...]
    missing_signals: tuple[str, ...]

    @property
    def should_handoff(self) -> bool:
        return self.ready_for_handoff


def load_handoff_config(
    config_path: Path | None = None,
) -> tuple[dict[str, Any], HandoffConfig]:
    """Load raw JSON metadata and validated HandoffConfig from disk."""
    target = config_path or DEFAULT_HANDOFF_CONFIG_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    cfg = HandoffConfig.model_validate(
        {
            "threshold": raw["threshold"],
            "weights": raw["weights"],
        }
    )
    return raw, cfg


def score_handoff(
    state: SessionState,
    *,
    config_path: Path | None = None,
) -> HandoffScoreResult:
    """Evaluate readiness score from config/handoff.json; explicit human request always passes."""
    _, cfg = load_handoff_config(config_path)

    active_signals = {
        "vehicle_identified": bool(state.vehicles_discussed) or state.vehicle_interest.is_known,
        "budget_range": state.budget.is_known,
        "trade_in_or_financing": state.asked_trade_in_or_financing,
        "test_drive_or_callback": state.requested_test_drive_or_callback,
        "buying_timeline": bool(state.buying_timeline and state.buying_timeline.strip()),
    }

    breakdown = {
        name: (cfg.weights[name] if active_signals[name] else 0) for name in _EXPECTED_SIGNALS
    }
    matched = tuple(name for name in _EXPECTED_SIGNALS if active_signals[name])
    missing = tuple(name for name in _EXPECTED_SIGNALS if not active_signals[name])
    total = sum(breakdown.values())

    if state.human_handoff_requested:
        return HandoffScoreResult(
            score=total,
            threshold=cfg.threshold,
            ready_for_handoff=True,
            reason="explicit_human_request",
            breakdown=breakdown,
            signals_matched=matched,
            missing_signals=missing,
        )

    if total >= cfg.threshold:
        return HandoffScoreResult(
            score=total,
            threshold=cfg.threshold,
            ready_for_handoff=True,
            reason="threshold_met",
            breakdown=breakdown,
            signals_matched=matched,
            missing_signals=missing,
        )

    return HandoffScoreResult(
        score=total,
        threshold=cfg.threshold,
        ready_for_handoff=False,
        reason="none",
        breakdown=breakdown,
        signals_matched=matched,
        missing_signals=missing,
    )
