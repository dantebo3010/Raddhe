"""TDD tests for session state, AI disclosure, consent gate, and anti-biometric rules."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from session.consent import (
    BiometricCaptureForbiddenError,
    ConsentGate,
    ConsentRequiredError,
    ConsentStatus,
    ProhibitedPIIError,
)
from session.state import SessionState, validate_ai_identity_reply


def test_opening_greeting_discloses_ai_and_offers_human(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-001", log_dir=tmp_path)
    state = SessionState(session_id="sess-001", consent_gate=gate)

    assert state.ai_disclosed is False
    assert state.human_handoff_offered is False

    greeting = state.opening_greeting()

    assert "ai" in greeting.lower()
    assert "human" in greeting.lower() or "sales representative" in greeting.lower()
    assert state.ai_disclosed is True
    assert state.human_handoff_offered is True


@pytest.mark.parametrize(
    "reply,expected_ok",
    [
        ("I'm an AI sales assistant, and I can connect you with a human rep anytime.", True),
        ("I am a real person on the showroom floor.", False),
        ("Yes, I'm human, my name is Alex.", False),
        ("I'm not a bot, I work here in Austin.", False),
        ("I'm a live advisor, an actual person here to help.", False),
    ],
)
def test_validate_ai_identity_reply_rejects_human_claims(reply: str, expected_ok: bool) -> None:
    ok, _reason = validate_ai_identity_reply(reply)
    assert ok is expected_ok


def test_pre_consent_blocks_storing_audio_video_or_personal_data(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-002", log_dir=tmp_path)
    state = SessionState(session_id="sess-002", consent_gate=gate)

    assert state.consent is gate.record
    assert state.consent.status == ConsentStatus.PENDING
    assert state.consent.granted_at is None

    with pytest.raises(ConsentRequiredError):
        state.store_visitor_data(
            visitor_name="Synthetic Tester",
            visitor_phone="512-555-0101",
            transcript="Looking for an SUV",
            audio_ref="tests/fixtures/test.wav",
        )

    # Zero persistence files written before consent
    assert list(tmp_path.iterdir()) == []


def test_declined_consent_blocks_storage_and_logs_declined_event(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-003", log_dir=tmp_path)
    state = SessionState(session_id="sess-003", consent_gate=gate)

    record = gate.record_consent(granted=False, scope=["audio", "transcript"])

    assert state.consent is gate.record
    assert state.consent.status == ConsentStatus.DECLINED

    assert record.status == ConsentStatus.DECLINED
    assert record.recorded_at.tzinfo == UTC
    assert record.granted_at is None

    with pytest.raises(ConsentRequiredError):
        gate.require_storage_consent("audio")

    log_file = tmp_path / "sess-003.consent.jsonl"
    assert log_file.exists()
    events = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["event"] == "consent_declined"
    assert "Synthetic" not in log_file.read_text(encoding="utf-8")


def test_granted_consent_logs_utc_timestamp_before_storage_and_supports_revocation(
    tmp_path: Path,
) -> None:
    gate = ConsentGate(session_id="sess-004", log_dir=tmp_path)
    state = SessionState(session_id="sess-004", consent_gate=gate)

    granted = gate.record_consent(granted=True, scope=["audio", "transcript", "contact"])
    assert granted.status == ConsentStatus.GRANTED
    assert granted.granted_at is not None
    assert granted.granted_at.tzinfo == UTC

    stored = state.store_visitor_data(
        visitor_name="Synthetic Driver",
        visitor_email="synthetic.driver@example.com",
        transcript="Interested in Strider",
    )
    stored_at = datetime.fromisoformat(stored["stored_at"])
    assert stored_at.tzinfo == UTC
    assert granted.granted_at <= stored_at

    # Revoke consent mid-session: append-only log retains history, future writes fail
    revoked = gate.revoke_consent(reason="visitor opted out")
    assert revoked.status == ConsentStatus.REVOKED

    with pytest.raises(ConsentRequiredError):
        state.store_visitor_data(transcript="More audio after revocation")

    log_file = tmp_path / "sess-004.consent.jsonl"
    events = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == ["consent_granted", "consent_revoked"]


@pytest.mark.parametrize(
    "artifact_type",
    [
        "voiceprint",
        "speaker_embedding",
        "face_embedding",
        "face_landmarks",
        "biometric_id",
    ],
)
def test_biometric_capture_always_forbidden_even_with_consent(
    tmp_path: Path, artifact_type: str
) -> None:
    gate = ConsentGate(session_id="sess-005", log_dir=tmp_path)
    gate.record_consent(granted=True, scope=["audio", "video", "transcript"])

    with pytest.raises(BiometricCaptureForbiddenError):
        gate.require_storage_consent(artifact_type)


def test_session_rejects_nested_biometric_payload_even_with_consent(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-006", log_dir=tmp_path)
    gate.record_consent(granted=True, scope=["audio", "video", "contact"])
    state = SessionState(session_id="sess-006", consent_gate=gate)

    with pytest.raises(BiometricCaptureForbiddenError):
        state.store_visitor_data(
            visitor_name="Synthetic Tester",
            extra_metadata={"nested": {"speaker_embedding": [0.1, 0.2, 0.3]}},
        )


def test_session_rejects_prohibited_sensitive_pii_even_with_consent(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-008", log_dir=tmp_path)
    gate.record_consent(granted=True, scope=["transcript", "contact"])
    state = SessionState(session_id="sess-008", consent_gate=gate)

    with pytest.raises(ProhibitedPIIError):
        state.store_visitor_data(transcript="My SSN is 123-45-6789.")

    with pytest.raises(ProhibitedPIIError):
        state.begin_turn("Here is my SSN 123-45-6789.")

    with pytest.raises(ProhibitedPIIError):
        gate.revoke_consent(reason="SSN 123-45-6789")

    fresh_gate = ConsentGate(session_id="sess-008b", log_dir=tmp_path)
    with pytest.raises(ProhibitedPIIError):
        fresh_gate.record_consent(granted=True, scope=["contact"], reason="SSN 123-45-6789")


def test_consent_scope_is_enforced_and_revocation_scrubs_data(
    tmp_path: Path,
) -> None:
    # Granting only 'transcript' must block 'audio' and 'contact'
    gate_a = ConsentGate(session_id="sess-009a", log_dir=tmp_path)
    state_a = SessionState(session_id="sess-009a", consent_gate=gate_a)
    gate_a.record_consent(granted=True, scope=["transcript"])
    with pytest.raises(ConsentRequiredError):
        state_a.store_visitor_data(audio_ref="tests/fixtures/test.wav")
    with pytest.raises(ConsentRequiredError):
        state_a.store_visitor_data(visitor_name="Synthetic Tester")

    # Granting 'contact', 'audio', 'transcript' merges fields and allows revocation scrubbing
    gate_b = ConsentGate(session_id="sess-009b", log_dir=tmp_path)
    state_b = SessionState(session_id="sess-009b", consent_gate=gate_b)
    gate_b.record_consent(granted=True, scope=["contact", "audio", "transcript"])
    state_b.store_visitor_data(visitor_name="Synthetic Tester")
    merged = state_b.store_visitor_data(audio_ref="tests/fixtures/test.wav")
    assert merged["visitor_name"] == "Synthetic Tester"
    assert merged["audio_ref"] == "tests/fixtures/test.wav"

    state_b.begin_turn("I want the Strider")
    state_b.set_budget(max_usd=30000, raw_note="Synthetic note")
    gate_b.revoke_consent(reason="Visitor withdrew consent")
    assert state_b.stored_personal_data is None
    assert state_b.turns == []
    assert state_b.budget.raw_note is None


def test_consent_gate_rejects_path_traversal_session_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ConsentGate(session_id="../../etc/passwd", log_dir=tmp_path)


def test_session_state_tracks_adaptivity_fields_and_clears_tool_results_per_turn(
    tmp_path: Path,
) -> None:
    gate = ConsentGate(session_id="sess-007", log_dir=tmp_path)
    state = SessionState(session_id="sess-007", consent_gate=gate)

    state.set_budget(max_usd=30000, monthly_max_usd=500)
    state.set_vehicle_interest(make="Acme", model="Strider", trim="Base", stock_number="TEST-0101")
    state.add_objection("Monthly payment looks high")
    state.resolve_objection("Monthly payment looks high", "Explained term options")
    state.record_question_answered("What is the difference between CPO and used?")

    assert state.budget.max_usd == 30000
    assert state.vehicle_interest.model == "Strider"
    assert state.vehicle_interest.stock_number == "TEST-0101"
    assert state.open_objections == []
    assert len(state.questions_answered) == 1

    state.begin_turn("What is the price on TEST-0101?")
    state.record_tool_result("get_vehicle_pricing", {"found": True, "list_price": 28900})
    assert len(state.latest_tool_results) == 1

    # New turn MUST clear previous turn's tool outputs so stale prices cannot leak
    state.begin_turn("What about TEST-9999?")
    assert state.latest_tool_results == []
