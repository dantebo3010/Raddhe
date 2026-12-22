"""TDD tests for SessionState and ConsentRecord (single source of truth via ConsentGate)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from session.consent import ConsentGate, ConsentRecord, ConsentRequiredError, ConsentStatus
from session.state import SessionState, validate_ai_identity_reply


def test_new_session_has_no_consent_and_is_readonly_view(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="test-sess-001", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-001", consent_gate=gate)

    assert state.consent is gate.record
    assert state.consent.status == ConsentStatus.PENDING
    assert state.consent.granted is False
    assert state.consent.granted_at is None

    with pytest.raises(AttributeError):
        state.consent = ConsentRecord(session_id="test-sess-001")  # type: ignore[misc]


def test_consent_record_requires_utc_timestamp(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ConsentRecord(session_id="test-sess-002", recorded_at=None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        ConsentRecord(
            session_id="test-sess-002",
            recorded_at=datetime(2026, 12, 18, 12, 0),
        )

    gate = ConsentGate(session_id="test-sess-002", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-002", consent_gate=gate)
    with pytest.raises(ValueError):
        state.record_consent(granted=True, timestamp=None)


def test_consent_is_recorded_only_once(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="test-sess-003", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-003", consent_gate=gate)

    first = state.record_consent(granted=True, timestamp=datetime.now(UTC))
    assert isinstance(first, ConsentRecord)
    assert first.granted is True
    assert state.consent is first
    assert gate.record is first

    with pytest.raises(ValueError, match="already"):
        state.record_consent(granted=False, timestamp=datetime.now(UTC))

    with pytest.raises(ValueError, match="already"):
        gate.record_consent(granted=False, timestamp=datetime.now(UTC))


def test_personal_data_blocked_before_consent_and_after_refusal(tmp_path: Path) -> None:
    gate_pending = ConsentGate(session_id="test-sess-004a", log_dir=tmp_path)
    pending_state = SessionState(session_id="test-sess-004a", consent_gate=gate_pending)

    with pytest.raises(ConsentRequiredError):
        pending_state.store_visitor_data(
            visitor_name="Test Visitor",
            visitor_phone="512-555-0100",
        )

    gate_refused = ConsentGate(session_id="test-sess-004b", log_dir=tmp_path)
    refused_state = SessionState(session_id="test-sess-004b", consent_gate=gate_refused)
    refused = refused_state.record_consent(granted=False, timestamp=datetime.now(UTC))
    assert refused.granted is False
    assert refused.status == ConsentStatus.DECLINED

    with pytest.raises(ConsentRequiredError):
        refused_state.store_visitor_data(
            visitor_name="Test Visitor",
            visitor_email="visitor@example.com",
        )


def test_budget_ranges_must_be_ordered(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="test-sess-005", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-005", consent_gate=gate)

    with pytest.raises(ValueError):
        state.set_budget(min_usd=35000, max_usd=25000)

    state.set_budget(min_usd=22000, max_usd=30000)
    assert state.budget.min_usd == 22000
    assert state.budget.max_usd == 30000


def test_vehicles_are_not_duplicated(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="test-sess-006", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-006", consent_gate=gate)

    state.add_vehicle("TEST-0001")
    state.add_vehicle("test-0001")
    state.set_vehicle_interest(stock_number="TEST-0001")
    state.add_vehicle("TEST-0002")

    assert state.vehicles_discussed == ["TEST-0001", "TEST-0002"]


def test_questions_are_marked_answered_once(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="test-sess-007", log_dir=tmp_path)
    state = SessionState(session_id="test-sess-007", consent_gate=gate)

    state.record_question_answered("What warranty does CPO include?")
    state.record_question_answered("  what warranty does cpo include?  ")
    state.record_question_answered("Do you accept trade-ins?")

    assert len(state.questions_answered) == 2
    assert state.questions_answered == [
        "What warranty does CPO include?",
        "Do you accept trade-ins?",
    ]


def test_spanish_session_greets_in_spanish_with_ai_disclosure() -> None:
    state = SessionState(session_id="sess-es-1", language="es")
    greeting = state.opening_greeting()
    assert state.language == "es"
    assert "inteligencia artificial" in greeting
    assert "representante" in greeting  # Rule 7: a human is offered from the start
    assert state.ai_disclosed and state.human_handoff_offered


def test_session_refuses_an_unknown_language() -> None:
    with pytest.raises(ValueError):
        SessionState(session_id="sess-xx-1", language="fr")


@pytest.mark.parametrize(
    "reply",
    ["Soy humana, no te preocupes.", "Soy una persona real.", "No soy una IA.", "No soy un bot."],
)
def test_spanish_human_claims_are_rejected(reply: str) -> None:
    ok, _ = validate_ai_identity_reply(reply)
    assert not ok


@pytest.mark.parametrize(
    "reply",
    [
        "No soy una persona, soy una asistente de inteligencia artificial.",
        "No, no soy humana. Soy una IA.",
        "no soy un ser humano; soy una asistente virtual.",
    ],
)
def test_spanish_denials_of_being_human_pass(reply: str) -> None:
    ok, reason = validate_ai_identity_reply(reply)
    assert ok, reason
