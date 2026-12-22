"""Handoff readiness scoring and CRM-agnostic routing package."""

from handoff.router import (
    HandoffDecision,
    HandoffPayload,
    HandoffTarget,
    StubHandoffTarget,
    build_handoff_payload,
    evaluate_handoff,
)
from handoff.score import (
    HandoffConfig,
    HandoffScoreResult,
    HandoffTrigger,
    load_handoff_config,
    score_handoff,
)

__all__ = [
    "HandoffConfig",
    "HandoffDecision",
    "HandoffPayload",
    "HandoffScoreResult",
    "HandoffTarget",
    "HandoffTrigger",
    "StubHandoffTarget",
    "build_handoff_payload",
    "evaluate_handoff",
    "load_handoff_config",
    "score_handoff",
]
