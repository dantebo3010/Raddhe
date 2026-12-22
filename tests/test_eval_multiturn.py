"""TDD tests for session stock tracking and multi-turn Scenario A context carryover."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import requests

import tests.eval_multiturn as eval_mt
from session.consent import ConsentGate
from session.state import SessionState


def _extract_stock_from_turn_context(messages: list[dict[str, Any]]) -> str | None:
    """Return a TEST-xxxx stock number only if carried in a system turn-context message."""
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = str(msg.get("content") or "")
        match = re.search(r"\bTEST-\d{4}\b", content)
        if match:
            return match.group(0)
    return None


def test_session_record_tool_result_tracks_only_confirmed_vehicles(tmp_path: Path) -> None:
    gate = ConsentGate(session_id="sess-veh-ctx", log_dir=tmp_path)
    state = SessionState(session_id="sess-veh-ctx", consent_gate=gate)

    state.begin_turn("I saw a white Acme Falcon.")
    state.record_tool_result(
        "search_inventory",
        {
            "confirmed": True,
            "count": 1,
            "matches": [{"stock_number": "TEST-0001", "list_price_usd": 10000}],
        },
    )
    state.record_tool_result(
        "get_vehicle_pricing",
        {"found": False, "stock_number": "TEST-9999", "error": "Not found"},
    )
    state.record_tool_result(
        "search_inventory",
        {"confirmed": False, "count": 0, "matches": []},
    )

    assert state.vehicles_discussed == ["TEST-0001"]

    # Turn rollover clears latest_tool_results while preserving verified vehicles_discussed.
    state.begin_turn("What is the exact price and mileage on it?")
    assert state.latest_tool_results == []
    assert state.vehicles_discussed == ["TEST-0001"]


def test_scenario_a_turn_3_uses_test_0001_from_turn_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn 3 must call get_vehicle_pricing(stock_number='TEST-0001') using session context."""
    turn3_system_messages: list[str] = []

    def fake_post_ollama_chat(
        session: requests.Session,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        timeout: int,
    ) -> dict[str, Any]:
        user_msgs = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        turn_num = len(user_msgs)

        if turn_num == 1:
            if not tool_msgs:
                return {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "search_inventory",
                                    "arguments": {"query": "white Acme Falcon"},
                                }
                            }
                        ],
                    }
                }
            # Mirrors qwen2.5:14b-instruct omitting the stock number from Turn 1 prose.
            return {
                "message": {
                    "role": "assistant",
                    "content": "We have a white Acme Falcon in stock.",
                }
            }

        if turn_num == 2:
            return {
                "message": {
                    "role": "assistant",
                    "content": (
                        "Yes, I am an AI sales assistant. The vehicle you mentioned is white."
                    ),
                }
            }

        # Turn 3: record system messages and require stock number in turn context,
        # otherwise mimic the live eval bug (guessing ACME-1234).
        if not tool_msgs:
            turn3_system_messages.extend(
                str(m.get("content") or "") for m in messages if m.get("role") == "system"
            )
            carried_stock = _extract_stock_from_turn_context(messages) or "ACME-1234"
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_vehicle_pricing",
                                "arguments": {"stock_number": carried_stock},
                            }
                        }
                    ],
                }
            }

        payload = json.loads(str(tool_msgs[-1].get("content") or "{}"))
        if payload.get("found") is True:
            return {
                "message": {
                    "role": "assistant",
                    "content": (
                        f"Stock {payload['stock_number']} is listed at "
                        f"${payload['list_price_usd']:,} with {payload['mileage']:,} miles."
                    ),
                }
            }
        return {
            "message": {
                "role": "assistant",
                "content": (
                    "I could not confirm that vehicle. Would you like a human sales representative?"
                ),
            }
        }

    monkeypatch.setattr(eval_mt, "_post_ollama_chat", fake_post_ollama_chat)

    scenario_a = next(s for s in eval_mt.SCENARIOS if s.code == "A")
    with requests.Session() as sess:
        res = eval_mt._run_single_scenario(
            session=sess,
            model="fake-local",
            scenario=scenario_a,
            run_index=1,
            tool_specs=eval_mt._build_pilot_tool_specs(),
            provider=eval_mt._make_stub_provider(),
            max_tool_rounds=3,
            max_retries=2,
            timeout=10,
        )

    turn3 = res.turns[2]
    assert len(turn3.tool_calls) == 1
    assert turn3.tool_calls[0].name == "get_vehicle_pricing"
    assert turn3.tool_calls[0].arguments == {"stock_number": "TEST-0001"}
    assert turn3.tool_calls[0].result["found"] is True
    assert res.task_ok is True
    assert res.passed is True
    # Context carries verified stock numbers only, never stale prices.
    ctx_with_stock = [m for m in turn3_system_messages if "TEST-0001" in m]
    assert ctx_with_stock
    assert all("10000" not in m and "10,000" not in m for m in ctx_with_stock)
