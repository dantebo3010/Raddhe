"""TDD tests for M5: production turn context (verified stock numbers, prior tool results)."""

from __future__ import annotations

from pathlib import Path

from session.consent import ConsentGate
from session.state import SessionState
from session.turn_context import build_turn_messages
from tools.pricing_guardrail import check_reply

_PRICING = {
    "found": True,
    "stock_number": "TEST-0001",
    "year": 2024,
    "make": "Acme",
    "model": "Falcon",
    "list_price_usd": 10000,
    "apr_percent": "5.0",
}


def _state(tmp_path: Path, session_id: str) -> SessionState:
    return SessionState(
        session_id=session_id, consent_gate=ConsentGate(session_id=session_id, log_dir=tmp_path)
    )


def test_build_turn_messages_without_vehicles_is_history_plus_user(tmp_path: Path) -> None:
    state = _state(tmp_path, "sess-tc-1")
    history = [{"role": "system", "content": "sys"}]

    messages = build_turn_messages(history, "Hi there", state)

    assert messages == [*history, {"role": "user", "content": "Hi there"}]


def test_build_turn_messages_lists_verified_stocks_without_figures(tmp_path: Path) -> None:
    state = _state(tmp_path, "sess-tc-2")
    state.begin_turn("Tell me about the Acme Falcon")
    state.record_tool_result("get_vehicle_pricing", _PRICING)
    history = [{"role": "system", "content": "sys"}]

    messages = build_turn_messages(history, "What does it cost?", state)

    assert history == [{"role": "system", "content": "sys"}]  # not mutated
    assert len(messages) == len(history) + 2
    assert messages[-1] == {"role": "user", "content": "What does it cost?"}
    note = messages[-2]
    assert note["role"] == "system"
    assert "TEST-0001" in note["content"]
    assert "10000" not in note["content"] and "$" not in note["content"]
    assert "2024" not in note["content"]


def test_begin_turn_moves_latest_tool_results_to_prior(tmp_path: Path) -> None:
    state = _state(tmp_path, "sess-tc-3")
    state.begin_turn("Tell me about the Acme Falcon")
    state.record_tool_result("get_vehicle_pricing", _PRICING)

    state.begin_turn("Is it white?")

    assert state.latest_tool_results == []
    assert state.prior_tool_results == [{"tool": "get_vehicle_pricing", "result": _PRICING}]


def test_prior_turn_year_passes_but_prior_price_blocks(tmp_path: Path) -> None:
    state = _state(tmp_path, "sess-tc-4")
    state.begin_turn("Tell me about the Acme Falcon")
    state.record_tool_result("get_vehicle_pricing", _PRICING)
    state.begin_turn("Is it white?")

    def check(reply: str) -> bool:
        return check_reply(
            reply,
            latest_tool_results=state.latest_tool_results,
            prior_tool_results=state.prior_tool_results,
        ).passed

    assert check("Yes, this 2024 Acme Falcon is white.") is True
    assert check("Yes, and it's still $10,000.") is False
