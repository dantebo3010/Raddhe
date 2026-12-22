"""CRM-agnostic handoff router enforcing Rule 7 human access and Rule 4 consent boundaries."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from handoff.score import HandoffScoreResult, HandoffTrigger, score_handoff
from session.consent import assert_no_biometrics, assert_no_prohibited_pii
from session.state import SessionState


class HandoffTarget(Protocol):
    """Protocol for CRM or human-rep queue adapters (stubbed until CRM is chosen)."""

    def dispatch(self, payload: dict[str, Any]) -> str:
        """Send a CRM-agnostic handoff payload and return an external/stub ticket ID."""


class StubHandoffTarget:
    """In-memory CRM-agnostic stub target; makes zero external network calls."""

    def __init__(self) -> None:
        self.dispatched: list[dict[str, Any]] = []

    def dispatch(self, payload: dict[str, Any]) -> str:
        self.dispatched.append(payload)
        return f"STUB-HANDOFF-{len(self.dispatched):04d}"


class HandoffPayload(BaseModel):
    """Structured CRM-agnostic handoff envelope respecting visitor consent boundaries."""

    schema_version: Literal["1.0"] = "1.0"
    crm_target: Literal["unassigned"] = "unassigned"
    handoff_id: str
    session_id: str
    created_at_utc: datetime
    trigger: HandoffTrigger
    reason: str | None = None
    ai_disclosed: bool
    human_handoff_offered: bool
    readiness: HandoffScoreResult
    consent_status: str
    consent_timestamp_utc: datetime | None = None
    qualification_summary: dict[str, Any]
    personal_data_included: bool
    personal_context: dict[str, Any] | None = None


class HandoffDecision(BaseModel):
    """Result of evaluating whether to hand off the visitor to a human representative."""

    should_handoff: bool
    trigger: HandoffTrigger
    assessment: HandoffScoreResult
    payload: HandoffPayload
    dispatch_id: str | None = None


def qualification_summary(state: SessionState) -> dict[str, Any]:
    """Structured session facts only: no transcript text, no free-text notes, no contact data."""
    return {
        "language": state.language,  # the rep should know to greet a Spanish visitor in Spanish
        "budget": state.budget.model_dump(exclude={"raw_note"}),
        "vehicle_interest": state.vehicle_interest.model_dump(),
        "vehicles_discussed": list(state.vehicles_discussed),
        "questions_answered_count": len(state.questions_answered),
        "open_objections_count": len(state.open_objections),
    }


def build_handoff_payload(
    state: SessionState,
    assessment: HandoffScoreResult,
    *,
    trigger: HandoffTrigger,
    reason: str | None = None,
) -> HandoffPayload:
    """Construct a consent-checked, biometric-free handoff payload."""
    can_contact = state.consent_gate.is_scope_allowed("contact")
    can_transcript = state.consent_gate.is_scope_allowed("transcript")
    consented = can_contact or can_transcript

    personal_context: dict[str, Any] | None = None
    if consented:
        visitor_data = state.stored_personal_data if can_contact else None
        if visitor_data and not can_transcript and "transcript" in visitor_data:
            visitor_data = {k: v for k, v in visitor_data.items() if k != "transcript"}
        personal_context = {
            "visitor_data": visitor_data,
            "turns": list(state.turns) if can_transcript else [],
        }
        assert_no_biometrics(personal_context)
        assert_no_prohibited_pii(personal_context)

    consent_rec = state.consent
    return HandoffPayload(
        handoff_id=f"ho-{uuid.uuid4().hex[:10]}",
        session_id=state.session_id,
        created_at_utc=datetime.now(UTC),
        trigger=trigger,
        reason=reason,
        ai_disclosed=state.ai_disclosed,
        human_handoff_offered=state.human_handoff_offered,
        readiness=assessment,
        consent_status=consent_rec.status.value,
        consent_timestamp_utc=consent_rec.granted_at if consented else None,
        qualification_summary=qualification_summary(state),
        personal_data_included=consented,
        personal_context=personal_context,
    )


def evaluate_handoff(
    state: SessionState,
    *,
    config_path: Path | None = None,
    explicit_human_request: bool = False,
    reason: str | None = None,
    target: HandoffTarget | None = None,
) -> HandoffDecision:
    """Evaluate readiness on config/handoff.json and Rule 7 human access."""
    if explicit_human_request:
        state.request_human()

    assessment = score_handoff(state, config_path=config_path)

    if explicit_human_request or state.human_handoff_requested:
        trigger: HandoffTrigger = "explicit_human_request"
        should_handoff = True
    elif assessment.ready_for_handoff:
        trigger = "readiness_threshold_met"
        should_handoff = True
    else:
        trigger = "none"
        should_handoff = False

    payload = build_handoff_payload(
        state,
        assessment,
        trigger=trigger,
        reason=reason,
    )

    dispatch_id: str | None = None
    if should_handoff and target is not None:
        dispatch_id = target.dispatch(payload.model_dump(mode="json"))

    return HandoffDecision(
        should_handoff=should_handoff,
        trigger=trigger,
        assessment=assessment,
        payload=payload,
        dispatch_id=dispatch_id,
    )
