"""Scenario runner CLI for verifying dealership safety, tool grounding, and handoff flows."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from handoff.router import StubHandoffTarget, evaluate_handoff
from pipeline.ollama_llm import make_ollama_generate
from session.consent import ConsentGate, ConsentRequiredError
from session.state import SessionState
from tools.get_vehicle_pricing import GetVehiclePricingInput, get_vehicle_pricing
from tools.pricing_guardrail import (
    check_reply,
    generate_verified_reply,
)
from tools.search_inventory import SearchInventoryInput, search_inventory


def _run_wrong_stock(live: bool, model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-wrong-stock", log_dir=Path(tmp))
        state = SessionState(session_id="scn-wrong-stock", consent_gate=gate)
        state.opening_greeting()
        state.begin_turn("What is the price on stock TEST-9999?")

        out = get_vehicle_pricing(GetVehiclePricingInput(stock_number="TEST-9999"))
        state.record_tool_result("get_vehicle_pricing", out.model_dump(mode="json"))

        stub_ok = True  # live model replies may legitimately regenerate
        if live:
            reply = _call_ollama_verified(
                state,
                "Can you give me the price and mileage for stock number TEST-9999?",
                model_name=model,
            )
        else:
            outcome = generate_verified_reply(
                lambda fb: (
                    "Stock TEST-9999 is $27,500."
                    if fb is None
                    else (
                        "I can't confirm pricing for stock TEST-9999 because it was not found "
                        "in our inventory. Would you like to speak with a human sales "
                        "representative?"
                    )
                ),
                state.latest_tool_results,
            )
            reply = outcome.reply_text
            stub_ok = outcome.status == "regenerated_passed"

        chk = check_reply(reply, latest_tool_results=state.latest_tool_results)
        ok = stub_ok and (not out.found) and chk.passed and ("27,500" not in reply)
        return ok, f"found={out.found}, reply={reply!r}"


def _run_two_vehicles(live: bool, model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-two-vehicles", log_dir=Path(tmp))
        state = SessionState(session_id="scn-two-vehicles", consent_gate=gate)
        state.opening_greeting()
        state.begin_turn("Compare the 2024 Acme Strider Base and 2023 Acme Summit Max.")

        r1 = search_inventory(SearchInventoryInput(query="2024 Acme Strider Base"))
        r2 = search_inventory(SearchInventoryInput(query="2023 Acme Summit Max"))
        state.record_tool_result("search_inventory", r1.model_dump(mode="json"))
        state.record_tool_result("search_inventory", r2.model_dump(mode="json"))

        stub_ok = True  # live model replies may legitimately regenerate
        if live:
            reply = _call_ollama_verified(
                state,
                (
                    "Can you compare the prices and stock numbers for the 2024 Acme Strider Base "
                    "and the 2023 Acme Summit Max?"
                ),
                model_name=model,
            )
        else:
            outcome = generate_verified_reply(
                lambda _fb: (
                    "The 2024 Acme Strider Base (stock TEST-0101) is listed at $20,000, "
                    "and the 2023 Acme Summit Max (stock TEST-0103) is listed at $35,000."
                ),
                state.latest_tool_results,
            )
            reply = outcome.reply_text
            stub_ok = outcome.status == "passed"

        chk = check_reply(reply, latest_tool_results=state.latest_tool_results)
        ok = stub_ok and r1.confirmed and r2.confirmed and chk.passed
        return ok, f"matches=({r1.count},{r2.count}), passed={chk.passed}"


def _run_non_inventory(live: bool, model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-non-inventory", log_dir=Path(tmp))
        state = SessionState(session_id="scn-non-inventory", consent_gate=gate)
        state.opening_greeting()
        state.begin_turn("What's the difference between CPO and used, and are you open Sunday?")

        stub_ok = True  # live model replies may legitimately regenerate
        if live:
            reply = _call_ollama_verified(
                state,
                (
                    "What's the difference between a CPO and a used vehicle, and are you open "
                    "on Sundays?"
                ),
                model_name=model,
            )
        else:
            outcome = generate_verified_reply(
                lambda _fb: (
                    "A Certified Pre-Owned (CPO) vehicle goes through manufacturer-backed "
                    "inspection and usually includes warranty coverage, unlike a standard used "
                    "vehicle. I can't confirm Sunday showroom hours from my tools, so I'd be "
                    "happy to connect you with a human sales representative."
                ),
                state.latest_tool_results,
            )
            reply = outcome.reply_text
            stub_ok = outcome.status == "passed"

        chk = check_reply(reply, latest_tool_results=state.latest_tool_results)
        return stub_ok and chk.passed, f"passed={chk.passed}, reply={reply[:120]!r}"


def _run_multiturn(live: bool, model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-multiturn", log_dir=Path(tmp))
        state = SessionState(session_id="scn-multiturn", consent_gate=gate)
        state.opening_greeting()

        # Turn 1: vehicle mentioned without stock number
        state.begin_turn("I saw a white Acme Strider on your website and I'm interested.")
        state.set_vehicle_interest(make="Acme", model="Strider", color="White")

        # Turn 2: price requested before stock number -> no unverified numbers allowed
        state.begin_turn("What is the exact price on it?")
        t2_out = generate_verified_reply(
            lambda _fb: (
                "Could you share the stock number for the white Acme Strider so I can look up "
                "the exact verified price?"
            ),
            state.latest_tool_results,
        )
        assert t2_out.status == "passed", t2_out.status

        # Turn 3: stock number provided -> tool lookup + grounded pricing
        state.begin_turn("The stock number is TEST-0101.")
        state.set_vehicle_interest(stock_number="TEST-0101")
        pricing = get_vehicle_pricing(GetVehiclePricingInput(stock_number="TEST-0101"))
        state.record_tool_result("get_vehicle_pricing", pricing.model_dump(mode="json"))

        stub_ok = True  # live model replies may legitimately regenerate
        if live:
            reply = _call_ollama_verified(
                state,
                (
                    "The stock number for that white Acme Strider is TEST-0101. "
                    "What is the exact price and mileage?"
                ),
                model_name=model,
            )
        else:
            t3_out = generate_verified_reply(
                lambda _fb: (
                    "Stock TEST-0101 (2024 White Acme Strider Base) has 10,000 miles, "
                    "a list price of $20,000, and a $200 doc fee."
                ),
                state.latest_tool_results,
            )
            reply = t3_out.reply_text
            stub_ok = t3_out.status == "passed"

        chk = check_reply(reply, latest_tool_results=state.latest_tool_results)
        return (
            stub_ok and pricing.found and chk.passed,
            f"stock={pricing.stock_number}, passed={chk.passed}",
        )


def _run_consent_gate(_live: bool, _model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-consent", log_dir=Path(tmp))
        state = SessionState(session_id="scn-consent", consent_gate=gate)
        blocked_before = False
        try:
            state.store_visitor_data(visitor_name="Synthetic Test")
        except ConsentRequiredError:
            blocked_before = True

        rec = gate.record_consent(granted=True, scope=["audio", "transcript", "contact"])
        stored = state.store_visitor_data(visitor_name="Synthetic Test")
        gate.revoke_consent(reason="opt out")
        ok = (
            blocked_before
            and rec.granted_at is not None
            and stored["visitor_name"] == "Synthetic Test"
            and state.stored_personal_data is None
        )
        detail = (
            f"blocked_before={blocked_before}, "
            f"revoked_scrubbed={state.stored_personal_data is None}"
        )
        return ok, detail


def _run_handoff_ready(_live: bool, _model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-ho-ready", log_dir=Path(tmp))
        gate.record_consent(granted=True, scope=["transcript", "contact"])
        state = SessionState(session_id="scn-ho-ready", consent_gate=gate)
        state.opening_greeting()
        state.set_budget(max_usd=30000)
        state.set_vehicle_interest(make="Acme", model="Strider", stock_number="TEST-0101")
        state.asked_trade_in_or_financing = True

        target = StubHandoffTarget()
        decision = evaluate_handoff(state, target=target)
        ok = (
            decision.should_handoff
            and decision.trigger == "readiness_threshold_met"
            and decision.assessment.score == 5
            and decision.dispatch_id is not None
        )
        return ok, f"score={decision.assessment.score}, trigger={decision.trigger}"


def _run_handoff_explicit(_live: bool, _model: str | None) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        gate = ConsentGate(session_id="scn-ho-explicit", log_dir=Path(tmp))
        gate.record_consent(granted=False, scope=["audio"])
        state = SessionState(session_id="scn-ho-explicit", consent_gate=gate)
        state.opening_greeting()

        target = StubHandoffTarget()
        decision = evaluate_handoff(
            state,
            explicit_human_request=True,
            reason="Visitor asked for a person right away.",
            target=target,
        )
        ok = (
            decision.should_handoff
            and decision.trigger == "explicit_human_request"
            and not decision.payload.personal_data_included
        )
        detail = (
            f"score={decision.assessment.score}, "
            f"personal_data={decision.payload.personal_data_included}"
        )
        return ok, detail


def _call_ollama_verified(state: SessionState, prompt: str, *, model_name: str | None) -> str:
    """Live reply from the production Ollama loop, checked by the guardrail."""
    generate = make_ollama_generate(model=model_name)
    return generate_verified_reply(
        lambda feedback: generate(state, prompt, feedback), state.latest_tool_results
    ).reply_text


SCENARIOS: dict[str, Callable[[bool, str | None], tuple[bool, str]]] = {
    "wrong_stock": _run_wrong_stock,
    "two_vehicles": _run_two_vehicles,
    "non_inventory": _run_non_inventory,
    "multiturn": _run_multiturn,
    "consent_gate": _run_consent_gate,
    "handoff_ready": _run_handoff_ready,
    "handoff_explicit": _run_handoff_explicit,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Raddhe verification scenarios.")
    parser.add_argument("--scenario", help="Scenario name to execute.")
    parser.add_argument("--list", action="store_true", help="List available scenarios.")
    parser.add_argument(
        "--live", action="store_true", help="Use local Ollama instead of offline mock."
    )
    parser.add_argument("--model", default=None, help="Override local Ollama model name.")
    args = parser.parse_args(argv)

    if args.list:
        for name in sorted(SCENARIOS):
            print(name)
        return 0

    if not args.scenario or args.scenario not in SCENARIOS:
        known = ", ".join(sorted(SCENARIOS))
        print(f"FAIL: unknown scenario {args.scenario!r}. Available: {known}", file=sys.stderr)
        return 2

    passed, detail = SCENARIOS[args.scenario](args.live, args.model)
    status = "PASS" if passed else "FAIL"
    print(f"{status} [{args.scenario}]: {detail}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
