"""TDD tests for readiness scoring (config/handoff.json) and consent-safe CRM-agnostic handoff."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoff.router import (
    HandoffDecision,
    HandoffTarget,
    StubHandoffTarget,
    evaluate_handoff,
    qualification_summary,
)
from handoff.score import HandoffScoreResult, load_handoff_config, score_handoff
from session.consent import ConsentGate
from session.state import SessionState


def test_handoff_config_loads_provisional_weights_and_threshold() -> None:
    raw, cfg = load_handoff_config()

    assert raw["_status"] == "provisional"
    assert cfg.threshold == 5
    assert cfg.weights == {
        "vehicle_identified": 2,
        "budget_range": 2,
        "trade_in_or_financing": 1,
        "test_drive_or_callback": 3,
        "buying_timeline": 1,
    }


def test_readiness_score_on_empty_session_is_zero(tmp_path: Path) -> None:
    state = SessionState(
        session_id="handoff-001",
        consent_gate=ConsentGate(session_id="handoff-001", log_dir=tmp_path),
    )

    assessment = score_handoff(state)
    assert isinstance(assessment, HandoffScoreResult)
    assert isinstance(assessment, HandoffScoreResult)
    assert assessment.score == 0
    assert assessment.threshold == 5
    assert assessment.ready_for_handoff is False
    assert set(assessment.missing_signals) == {
        "vehicle_identified",
        "budget_range",
        "trade_in_or_financing",
        "test_drive_or_callback",
        "buying_timeline",
    }


def test_readiness_score_transitions_across_signals_and_threshold(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="handoff-002", log_dir=tmp_path)
    state = SessionState(session_id="handoff-002", consent_gate=gate)

    # Vehicle identified (+2) -> score 2 < 5
    state.add_vehicle("TEST-0001")
    s1 = score_handoff(state)
    assert s1.score == 2
    assert s1.ready_for_handoff is False
    assert "vehicle_identified" not in s1.missing_signals
    assert "budget_range" in s1.missing_signals

    # + Budget range (+2) -> score 4 < 5
    state.set_budget(min_usd=25000, max_usd=35000)
    s2 = score_handoff(state)
    assert s2.score == 4
    assert s2.ready_for_handoff is False

    # + Trade-in or financing asked (+1) -> score 5 >= 5 (crosses threshold)
    state.asked_trade_in_or_financing = True
    s3 = score_handoff(state)
    assert s3.score == 5
    assert s3.ready_for_handoff is True
    assert s3.reason == "threshold_met"

    # + Test drive / callback (+3) -> score 8 >= 5
    state.requested_test_drive_or_callback = True
    s4 = score_handoff(state)
    assert s4.score == 8
    assert s4.ready_for_handoff is True

    # + Buying timeline (+1) -> score 9 >= 5, no missing signals
    state.buying_timeline = "this weekend"
    s5 = score_handoff(state)
    assert s5.score == 9
    assert s5.ready_for_handoff is True
    assert s5.missing_signals == ()


@pytest.mark.parametrize(
    "signal_setup,expected_score,expected_handoff",
    [
        ({}, 0, False),
        ({"vehicle": True}, 2, False),
        ({"budget": True}, 2, False),
        ({"trade_or_fin": True}, 1, False),
        ({"test_drive": True}, 3, False),
        ({"timeline": True}, 1, False),
        ({"vehicle": True, "budget": True}, 4, False),
        ({"vehicle": True, "budget": True, "trade_or_fin": True}, 5, True),
        ({"vehicle": True, "test_drive": True}, 5, True),
        (
            {
                "vehicle": True,
                "budget": True,
                "trade_or_fin": True,
                "test_drive": True,
                "timeline": True,
            },
            9,
            True,
        ),
    ],
)
def test_readiness_signals_and_threshold(
    tmp_path: Path,
    signal_setup: dict[str, bool],
    expected_score: int,
    expected_handoff: bool,
) -> None:
    gate = ConsentGate(session_id="test-score-01", log_dir=tmp_path)
    state = SessionState(session_id="test-score-01", consent_gate=gate)

    if signal_setup.get("vehicle"):
        state.add_vehicle("TEST-0001")
    if signal_setup.get("budget"):
        state.set_budget(min_usd=25000, max_usd=35000)
    if signal_setup.get("trade_or_fin"):
        state.asked_trade_in_or_financing = True
    if signal_setup.get("test_drive"):
        state.requested_test_drive_or_callback = True
    if signal_setup.get("timeline"):
        state.buying_timeline = "this month"

    result = score_handoff(state)
    assert isinstance(result, HandoffScoreResult)
    assert result.score == expected_score
    assert result.threshold == 5
    assert result.ready_for_handoff is expected_handoff
    assert result.should_handoff is expected_handoff


def test_weights_and_threshold_come_from_config_file_not_hardcoded(tmp_path: Path) -> None:
    custom_cfg = tmp_path / "handoff.json"
    custom_cfg.write_text(
        json.dumps(
            {
                "_status": "provisional",
                "threshold": 10,
                "weights": {
                    "vehicle_identified": 6,
                    "budget_range": 4,
                    "trade_in_or_financing": 1,
                    "test_drive_or_callback": 1,
                    "buying_timeline": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    gate = ConsentGate(session_id="test-score-02", log_dir=tmp_path)
    state = SessionState(session_id="test-score-02", consent_gate=gate)
    state.add_vehicle("TEST-0001")

    below = score_handoff(state, config_path=custom_cfg)
    assert below.score == 6
    assert below.threshold == 10
    assert below.ready_for_handoff is False

    state.set_budget(min_usd=20000, max_usd=30000)
    at_threshold = score_handoff(state, config_path=custom_cfg)
    assert at_threshold.score == 10
    assert at_threshold.ready_for_handoff is True


def test_explicit_human_request_always_triggers_handoff_even_at_zero_score_and_declined_consent(
    tmp_path: Path,
) -> None:
    gate = ConsentGate(session_id="handoff-003", log_dir=tmp_path)
    gate.record_consent(granted=False, scope=["audio"])
    state = SessionState(session_id="handoff-003", consent_gate=gate)

    decision = evaluate_handoff(
        state,
        explicit_human_request=True,
        reason="Visitor asked to speak with a sales rep immediately.",
    )
    assert isinstance(decision, HandoffDecision)
    assert decision.should_handoff is True
    assert decision.trigger == "explicit_human_request"
    assert decision.assessment.score == 0
    assert decision.assessment.threshold == 5
    assert decision.assessment.ready_for_handoff is True
    assert decision.payload.personal_data_included is False
    assert decision.payload.personal_context is None


def test_handoff_payload_omits_personal_data_until_consent_granted_and_drops_on_revocation(
    tmp_path: Path,
) -> None:
    # 1. Qualified without consent -> handoff allowed, personal_context omitted
    gate_a = ConsentGate(session_id="handoff-004a", log_dir=tmp_path)
    unconsented_state = SessionState(session_id="handoff-004a", consent_gate=gate_a)
    unconsented_state.opening_greeting()
    unconsented_state.add_vehicle("TEST-0001")
    unconsented_state.set_budget(max_usd=30000)
    unconsented_state.asked_trade_in_or_financing = True

    unconsented = evaluate_handoff(unconsented_state)
    assert unconsented.should_handoff is True
    assert unconsented.trigger == "readiness_threshold_met"
    assert unconsented.assessment.score == 5
    assert unconsented.payload.personal_data_included is False
    assert unconsented.payload.personal_context is None

    # 2. Qualified with audio-only consent -> personal_context STILL omitted
    gate_b = ConsentGate(session_id="handoff-004b", log_dir=tmp_path)
    audio_state = SessionState(session_id="handoff-004b", consent_gate=gate_b)
    audio_state.opening_greeting()
    audio_state.add_vehicle("TEST-0001")
    audio_state.set_budget(max_usd=30000)
    audio_state.asked_trade_in_or_financing = True
    audio_state.record_consent(granted=True, scope=["audio"])

    partial_consent = evaluate_handoff(audio_state)
    assert partial_consent.payload.personal_data_included is False
    assert partial_consent.payload.personal_context is None

    # 3. Grant transcript + contact consent -> personal_context included, then dropped on revoke
    gate_c = ConsentGate(session_id="handoff-004c", log_dir=tmp_path)
    consented_state = SessionState(session_id="handoff-004c", consent_gate=gate_c)
    consented_state.opening_greeting()
    consented_state.add_vehicle("TEST-0001")
    consented_state.set_budget(max_usd=30000)
    consented_state.asked_trade_in_or_financing = True
    consented_state.record_consent(granted=True, scope=["transcript", "contact"])
    consented_state.begin_turn("Yes, my name is Synthetic Buyer.")
    consented_state.store_visitor_data(
        visitor_name="Synthetic Buyer",
        visitor_email="synthetic@example.com",
    )

    consented = evaluate_handoff(consented_state)
    assert consented.payload.personal_data_included is True
    assert consented.payload.personal_context is not None
    assert consented.payload.personal_context["visitor_data"]["visitor_name"] == "Synthetic Buyer"
    assert consented.payload.consent_timestamp_utc is not None

    # Revoke consent -> future handoff payload excludes personal_context again
    gate_c.revoke_consent(reason="Visitor opted out")
    after_revoke = evaluate_handoff(consented_state)
    assert after_revoke.payload.personal_data_included is False
    assert after_revoke.payload.personal_context is None


def test_swappable_handoff_target_receives_crm_agnostic_payload(tmp_path: Path) -> None:
    class FakeCRMTarget(HandoffTarget):
        def __init__(self) -> None:
            self.received: list[dict] = []

        def dispatch(self, payload: dict) -> str:
            self.received.append(payload)
            return "CRM-STUB-001"

    gate = ConsentGate(session_id="handoff-005", log_dir=tmp_path)
    state = SessionState(session_id="handoff-005", consent_gate=gate)
    target = FakeCRMTarget()

    decision = evaluate_handoff(
        state,
        explicit_human_request=True,
        target=target,
    )
    assert decision.dispatch_id == "CRM-STUB-001"
    assert len(target.received) == 1
    assert target.received[0]["crm_target"] == "unassigned"

    # Default StubHandoffTarget works too
    stub_decision = evaluate_handoff(
        state,
        explicit_human_request=True,
        target=StubHandoffTarget(),
    )
    assert stub_decision.dispatch_id is not None


def test_qualification_summary_holds_no_free_text() -> None:
    state = SessionState(session_id="demo-abc12345")
    state.set_budget(max_usd=30000, raw_note="my name is Sam, call me")
    state.add_vehicle("STK-1001")

    summary = qualification_summary(state)

    assert summary["budget"]["max_usd"] == 30000
    assert summary["vehicles_discussed"] == ["STK-1001"]
    assert "Sam" not in json.dumps(summary)  # raw notes never leave the session


def test_qualification_summary_names_the_visitors_language() -> None:
    assert qualification_summary(SessionState(session_id="demo-abc12345"))["language"] == "en"
    spanish = SessionState(session_id="demo-abc12346", language="es")
    assert qualification_summary(spanish)["language"] == "es"
