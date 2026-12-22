"""TDD tests for the production Ollama tool-calling loop (fake HTTP, no live model)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from handoff.router import StubHandoffTarget
from pipeline.ollama_llm import SYSTEM_PROMPT, make_ollama_generate
from session.consent import ConsentGate
from session.state import SessionState


class FakeOllama:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        return self.replies[min(len(self.payloads), len(self.replies)) - 1]


def _tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}],
        }
    }


def _answer(text: str) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": text}}


def _state(tmp_path: Path) -> SessionState:
    state = SessionState(
        session_id="sess-llm", consent_gate=ConsentGate(session_id="sess-llm", log_dir=tmp_path)
    )
    state.begin_turn("Any SUVs under 30 thousand?")
    return state


def test_tool_call_runs_tool_records_result_and_returns_answer(tmp_path: Path) -> None:
    fake = FakeOllama(
        [
            _tool_call("search_inventory", {"query": "SUV", "max_price_usd": 30000}),
            _answer("We have two SUVs. Want a human rep?"),
        ]
    )
    state = _state(tmp_path)

    raw = make_ollama_generate(post=fake)(state, "Any SUVs under 30 thousand?", None)

    assert raw["message"]["content"] == "We have two SUVs. Want a human rep?"
    assert [r["tool"] for r in state.latest_tool_results] == ["search_inventory"]
    assert state.latest_tool_results[0]["result"]["confirmed"] is True
    first = fake.payloads[0]
    assert first["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert first["messages"][-1] == {"role": "user", "content": "Any SUVs under 30 thousand?"}
    names = {t["function"]["name"] for t in first["tools"]}
    assert names == {"search_inventory", "get_vehicle_pricing", "request_human_handoff"}
    assert fake.payloads[1]["messages"][-1]["role"] == "tool"


def test_unknown_tool_is_not_run_and_returns_error(tmp_path: Path) -> None:
    fake = FakeOllama([_tool_call("delete_inventory", {}), _answer("I can't do that.")])
    state = _state(tmp_path)

    make_ollama_generate(post=fake)(state, "hi", None)

    assert len(state.latest_tool_results) == 1
    result = state.latest_tool_results[0]["result"]
    assert result["confirmed"] is False and "not available" in result["error"]


def test_bad_tool_arguments_return_error_instead_of_raising(tmp_path: Path) -> None:
    fake = FakeOllama([_tool_call("get_vehicle_pricing", {"stock": 5}), _answer("Sorry.")])
    state = _state(tmp_path)

    make_ollama_generate(post=fake)(state, "price?", None)

    assert len(state.latest_tool_results) == 1
    assert state.latest_tool_results[0]["result"]["confirmed"] is False


def test_tool_rounds_are_capped_then_tools_are_withheld(tmp_path: Path) -> None:
    fake = FakeOllama([_tool_call("search_inventory", {"query": "SUV"})])
    state = _state(tmp_path)

    make_ollama_generate(post=fake, max_tool_rounds=3)(state, "SUV?", None)

    assert len(fake.payloads) == 4
    assert all("tools" in p for p in fake.payloads[:3])
    assert "tools" not in fake.payloads[3]


def test_guardrail_feedback_is_sent_as_last_system_message(tmp_path: Path) -> None:
    fake = FakeOllama([_answer("ok")])
    state = _state(tmp_path)

    make_ollama_generate(post=fake)(state, "hi", "Previous reply rejected.")

    assert len(fake.payloads) == 1
    assert fake.payloads[0]["messages"][-1] == {
        "role": "system",
        "content": "Previous reply rejected.",
    }


def test_handoff_tool_call_dispatches_to_crm_target(tmp_path: Path) -> None:
    target = StubHandoffTarget()
    fake = FakeOllama(
        [
            _tool_call("request_human_handoff", {"reason": "Visitor asked for a person"}),
            _answer("Connecting you with a human sales representative now."),
        ]
    )
    state = _state(tmp_path)

    make_ollama_generate(post=fake, handoff_target=target)(state, "Get me a human", None)

    assert state.human_handoff_requested is True
    assert len(target.dispatched) == 1
    assert target.dispatched[0]["trigger"] == "explicit_human_request"
    assert target.dispatched[0]["reason"] == "visitor_requested_human"


def test_handoff_tool_call_without_target_dispatches_nothing(tmp_path: Path) -> None:
    fake = FakeOllama(
        [
            _tool_call("request_human_handoff", {"reason": "Visitor asked for a person"}),
            _answer("Connecting you now."),
        ]
    )
    state = _state(tmp_path)

    make_ollama_generate(post=fake)(state, "Get me a human", None)

    assert state.latest_tool_results[0]["result"]["handoff_requested"] is True


def test_handoff_never_sends_model_free_text_to_crm(tmp_path: Path) -> None:
    target = StubHandoffTarget()
    fake = FakeOllama(
        [
            _tool_call("request_human_handoff", {"reason": "Call Jane at 512-555-0100"}),
            _answer("Connecting you now."),
        ]
    )
    state = _state(tmp_path)

    make_ollama_generate(post=fake, handoff_target=target)(state, "Get me a human", None)

    assert len(target.dispatched) == 1
    sent = json.dumps(target.dispatched[0])
    assert "555" not in sent and "Jane" not in sent


def test_repeated_handoff_requests_send_one_crm_ticket(tmp_path: Path) -> None:
    from tools.pricing_guardrail import generate_verified_reply

    target = StubHandoffTarget()
    handoff_call = _tool_call("request_human_handoff", {"reason": "wants a person"})
    fake = FakeOllama([handoff_call])  # the model asks for a human on every attempt
    state = _state(tmp_path)
    gen = make_ollama_generate(post=fake, handoff_target=target)

    generate_verified_reply(lambda fb: gen(state, "human please", fb), state.latest_tool_results)

    assert len(target.dispatched) == 1


def test_failed_crm_dispatch_is_retried_on_next_request(tmp_path: Path) -> None:
    class FlakyTarget:
        def __init__(self) -> None:
            self.calls = 0
            self.dispatched: list[dict[str, Any]] = []

        def dispatch(self, payload: dict[str, Any]) -> str:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("CRM down")
            self.dispatched.append(payload)
            return "T-1"

    target = FlakyTarget()
    fake = FakeOllama([_tool_call("request_human_handoff", {"reason": "wants a person"})])
    state = _state(tmp_path)
    gen = make_ollama_generate(post=fake, handoff_target=target)

    with pytest.raises(ConnectionError):
        gen(state, "human please", None)
    gen(state, "human please again", None)

    assert len(target.dispatched) == 1


def test_guardrail_retry_does_not_rerun_tools_when_results_exist(tmp_path: Path) -> None:
    from tools.pricing_guardrail import generate_verified_reply

    fake = FakeOllama(
        [
            _tool_call("search_inventory", {"query": "SUV"}),
            _answer("It is $9,999 today."),
            _answer("We have SUVs that fit your budget."),
        ]
    )
    state = _state(tmp_path)
    gen = make_ollama_generate(post=fake)

    generate_verified_reply(lambda fb: gen(state, "SUV?", fb), state.latest_tool_results)

    assert len(fake.payloads) == 3
    assert "tools" not in fake.payloads[2]


def test_run_tool_uses_the_provider_it_is_given() -> None:
    from pipeline.ollama_llm import run_tool
    from tools.inventory_provider import (
        FinancingTerm,
        InventoryRecord,
        StubInventoryProvider,
    )

    record = InventoryRecord(
        stock_number="TEST-0001",
        year=2024,
        make="Acme",
        model="Falcon",
        trim="Base",
        body_style="Sedan",
        color="White",
        condition="Used",
        mileage=1000,
        list_price_usd=10000,
    )
    provider = StubInventoryProvider(
        records=(record,),
        financing=(
            FinancingTerm(
                condition="Used", term_months=60, apr_percent=__import__("decimal").Decimal("5.0")
            ),
        ),
    )

    import inspect

    assert "provider" in inspect.signature(run_tool).parameters
    out = run_tool("get_vehicle_pricing", {"stock_number": "TEST-0001"}, provider=provider)

    assert out["found"] is True and out["list_price_usd"] == 10000


def test_no_second_ticket_when_the_session_already_dispatched_one(tmp_path: Path) -> None:
    """The dashboard button and a spoken request share one ticket per session."""
    target = StubHandoffTarget()
    state = _state(tmp_path)
    state.handoff_dispatch_id = "STUB-HANDOFF-0001"  # the "Talk to a human" button already sent one
    fake = FakeOllama([_tool_call("request_human_handoff", {"reason": "wants a person"})])
    gen = make_ollama_generate(post=fake, handoff_target=target)

    gen(state, "can I talk to a person?", None)

    assert target.dispatched == []


def test_spoken_handoff_records_the_ticket_on_the_session(tmp_path: Path) -> None:
    target = StubHandoffTarget()
    state = _state(tmp_path)
    fake = FakeOllama([_tool_call("request_human_handoff", {"reason": "wants a person"})])
    gen = make_ollama_generate(post=fake, handoff_target=target)

    gen(state, "can I talk to a person?", None)

    assert state.handoff_dispatch_id == "STUB-HANDOFF-0001"


def test_spanish_session_tells_the_model_to_reply_in_spanish_with_digits() -> None:
    sent = []

    def post(payload):
        sent.append(payload)
        return {"message": {"role": "assistant", "content": "Hola."}}

    generate = make_ollama_generate(model="m", post=post)
    generate(SessionState(session_id="sess-llm-es", language="es"), "Hola", None)
    system = " ".join(m["content"] for m in sent[0]["messages"] if m["role"] == "system")
    assert "Spanish" in system and "digits" in system
