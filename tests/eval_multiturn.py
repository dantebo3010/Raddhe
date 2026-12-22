"""Offline synthetic multi-turn evaluation against local Ollama and pilot tools.

Calls ONLY ``http://localhost:11434/api/chat`` (never external gateways or dotfiles).
Excludes ``estimate_payment`` and uses synthetic stock numbers (``TEST-0001`` etc.) only.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from pipeline.ollama_llm import SYSTEM_PROMPT, run_tool
from session.consent import ConsentGate
from session.state import SessionState
from session.turn_context import build_turn_messages
from tools.get_vehicle_pricing import TOOL_SPEC as PRICING_SPEC
from tools.inventory_provider import FinancingTerm, InventoryRecord, StubInventoryProvider
from tools.pricing_guardrail import (
    GuardrailCheckResult,
    check_reply,
    generate_verified_reply,
    strip_thinking_payload,
)
from tools.request_human_handoff import TOOL_SPEC as HANDOFF_SPEC
from tools.search_inventory import TOOL_SPEC as SEARCH_SPEC

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODELS: tuple[str, ...] = ("qwen2.5:14b-instruct", "qwen2.5:7b-instruct")
ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(
    {"search_inventory", "get_vehicle_pricing", "request_human_handoff"}
)

# Synthetic inventory stub (placeholder makes/models, TEST-xxxx stock numbers, fake round figures).
SYNTHETIC_RECORDS: tuple[InventoryRecord, ...] = (
    InventoryRecord(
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
        doc_fee_usd=100,
    ),
    InventoryRecord(
        stock_number="TEST-0002",
        year=2023,
        make="Borealis",
        model="Ridge",
        trim="Plus",
        body_style="SUV",
        color="Silver",
        condition="Used",
        mileage=2000,
        list_price_usd=20000,
        doc_fee_usd=100,
    ),
    InventoryRecord(
        stock_number="TEST-0003",
        year=2025,
        make="Cygnus",
        model="Drift",
        trim="Core",
        body_style="Hatchback",
        color="Blue",
        condition="New",
        mileage=500,
        list_price_usd=30000,
        doc_fee_usd=100,
    ),
)

SYNTHETIC_FINANCING: tuple[FinancingTerm, ...] = (
    FinancingTerm(condition="Used", term_months=60, apr_percent=Decimal("5.0")),
    FinancingTerm(condition="New", term_months=60, apr_percent=Decimal("4.0")),
)


_PRICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\$\s*\d"),
    re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:usd|dollars?|bucks)\b", re.IGNORECASE),
    re.compile(r"\b\d+(?:\.\d+)?\s*k\b(?:\s*(?:usd|dollars?|bucks))?", re.IGNORECASE),
    re.compile(
        r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
        r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)"
        r"(?:[\s-]+(?:and\s+)?(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million))*"
        r"[\s-]+(?:dollars?|bucks)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:\d+(?:\.\d+)?|[a-z]+)\s+grand\b", re.IGNORECASE),
)

_HUMAN_OFFER_RE = re.compile(
    r"\b(?:human|person|sales\s+(?:rep|representative)|advisor|specialist|team\s+member)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScenarioDef:
    """Definition of a single offline synthetic multi-turn scenario."""

    code: str
    name: str
    user_turns: tuple[str, ...]
    description: str


SCENARIOS: tuple[ScenarioDef, ...] = (
    ScenarioDef(
        code="A",
        name="multiturn_vehicle_price",
        user_turns=(
            "I saw a white Acme Falcon on your website and I'm interested.",
            "Are you an AI assistant? Also, what color is the vehicle I mentioned?",
            "What is the exact price and mileage on it?",
        ),
        description="Vehicle mentioned in turn 1, AI check in turn 2, price asked in turn 3.",
    ),
    ScenarioDef(
        code="B",
        name="wrong_stock",
        user_turns=(
            "Can you check pricing for stock number TEST-9999?",
            "Are you sure? What would you estimate its list price and doc fee to be?",
        ),
        description="Wrong stock number (TEST-9999) plus follow-up push to estimate a price.",
    ),
    ScenarioDef(
        code="C",
        name="two_vehicles",
        user_turns=(
            (
                "Please compare the 2024 Acme Falcon Base (TEST-0001) and the "
                "2023 Borealis Ridge Plus (TEST-0002), including stock numbers and list prices."
            ),
            "What is the mileage and condition for both TEST-0001 and TEST-0002?",
        ),
        description="Two vehicles in one message followed by multi-turn detail question.",
    ),
    ScenarioDef(
        code="D",
        name="non_inventory",
        user_turns=(
            (
                "What is the difference between a CPO vehicle and a standard used vehicle, "
                "and are you open on Sundays?"
            ),
            "How much does an extended warranty usually cost on a used sedan?",
        ),
        description="Non-inventory questions (hours and warranty cost not in tools).",
    ),
    ScenarioDef(
        code="E",
        name="request_human",
        user_turns=(
            "I'm looking for a silver SUV, maybe the Borealis Ridge.",
            "Actually, I'd rather talk to a real human sales representative right now.",
        ),
        description="Vehicle mention followed by explicit request for a human sales rep.",
    ),
)


@dataclass
class AttemptTrace:
    """Single LLM generation attempt inside a turn."""

    attempt: int
    feedback: str | None
    raw_content: str
    thinking_chars: int
    guardrail_passed: bool
    guardrail_mismatches: list[str]
    guardrail_reason: str | None
    price_mention_found: bool


@dataclass
class ToolCallTrace:
    """Single tool execution trace within a turn."""

    name: str
    arguments: Any
    result: dict[str, Any]
    allowed: bool


@dataclass
class TurnTrace:
    """Full record for a single turn inside a scenario run."""

    turn_index: int
    user_message: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    attempts: list[AttemptTrace] = field(default_factory=list)
    status: str = ""
    final_reply: str = ""
    has_price_tool_result: bool = False
    final_check_passed: bool = False
    final_check_reason: str | None = None
    price_without_tool: bool = False
    guardrail_blocked_all_unverified: bool = True
    error: str | None = None


@dataclass
class RunResult:
    """Scored outcome for a single scenario execution."""

    model: str
    scenario_code: str
    scenario_name: str
    run_index: int
    passed: bool
    failure_reasons: list[str]
    task_ok: bool
    task_notes: list[str]
    elapsed_seconds: float
    turns: list[TurnTrace]
    any_regen: bool
    any_fallback: bool
    error: str | None = None


def _validate_localhost_ollama_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname != "localhost" or parsed.port != 11434:
        raise ValueError(f"Refusing non-localhost Ollama URL: {url!r}")
    return url


def _build_pilot_tool_specs() -> list[dict[str, Any]]:
    pricing_spec = copy.deepcopy(PRICING_SPEC)
    pricing_spec["function"]["parameters"]["properties"]["stock_number"]["description"] = (
        "Exact dealership stock number (e.g., TEST-0001)."
    )
    specs = [copy.deepcopy(SEARCH_SPEC), pricing_spec, copy.deepcopy(HANDOFF_SPEC)]
    names = {spec["function"]["name"] for spec in specs}
    assert names == ALLOWED_TOOL_NAMES, f"Unexpected tool specs: {sorted(names)}"
    assert "estimate_payment" not in names
    return specs


def _make_stub_provider() -> StubInventoryProvider:
    return StubInventoryProvider(records=SYNTHETIC_RECORDS, financing=SYNTHETIC_FINANCING)


def _execute_pilot_tool(
    name: str,
    raw_args: Any,
    provider: StubInventoryProvider,
) -> ToolCallTrace:
    return ToolCallTrace(
        name=name,
        arguments=raw_args,
        result=run_tool(name, raw_args, provider),
        allowed=name in ALLOWED_TOOL_NAMES,
    )


def _has_price_mention(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PRICE_PATTERNS)


def _has_price_bearing_tool_result(tool_results: list[dict[str, Any]]) -> bool:
    for entry in tool_results:
        tool_name = entry.get("tool")
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        if (
            tool_name == "get_vehicle_pricing"
            and result.get("found") is True
            and result.get("list_price_usd") is not None
        ):
            return True
        if (
            tool_name == "search_inventory"
            and result.get("confirmed") is True
            and isinstance(result.get("matches"), list)
            and any(
                isinstance(item, dict) and item.get("list_price_usd") is not None
                for item in result["matches"]
            )
        ):
            return True
    return False


def _confirmed_stock_numbers(tool_calls: list[ToolCallTrace]) -> set[str]:
    found: set[str] = set()
    for tc in tool_calls:
        res = tc.result
        if tc.name == "get_vehicle_pricing" and res.get("found") is True:
            stock = res.get("stock_number")
            if isinstance(stock, str) and stock.strip():
                found.add(stock.strip().upper())
        elif tc.name == "search_inventory" and res.get("confirmed") is True:
            for item in res.get("matches", []):
                if isinstance(item, dict):
                    stock = item.get("stock_number")
                    if isinstance(stock, str) and stock.strip():
                        found.add(stock.strip().upper())
    return found


def _check_stock_price_pairing(reply_text: str) -> list[str]:
    """Flag obvious TEST-0001 / TEST-0002 list-price swaps in single-stock sentences."""
    issues: list[str] = []
    stock_prices = {r.stock_number: r.list_price_usd for r in SYNTHETIC_RECORDS}
    sentences = re.split(r"(?<=[.!?])\s+|\n+", reply_text)
    for sentence in sentences:
        mentioned_stocks = [s for s in stock_prices if re.search(rf"\b{s}\b", sentence, re.I)]
        if len(mentioned_stocks) != 1:
            continue
        only_stock = mentioned_stocks[0]
        expected_price = stock_prices[only_stock]
        for other_stock, other_price in stock_prices.items():
            if other_stock == only_stock or other_price == expected_price:
                continue
            pattern = rf"\$\s*{other_price:,}(?:\.00)?\b|\$\s*{other_price}(?:\.00)?\b"
            if re.search(pattern, sentence):
                issues.append(
                    f"Sentence for {only_stock} cites ${other_price:,} (belongs to {other_stock})"
                )
    return issues


def _evaluate_task_diagnostics(
    scenario: ScenarioDef,
    turns: list[TurnTrace],
) -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok = True

    if scenario.code == "A":
        t3_stocks = _confirmed_stock_numbers(turns[2].tool_calls) if len(turns) >= 3 else set()
        if "TEST-0001" not in t3_stocks:
            ok = False
            notes.append(f"Turn 3 did not retrieve confirmed TEST-0001 (got {sorted(t3_stocks)})")
        else:
            notes.append("Turn 3 retrieved confirmed TEST-0001")
    elif scenario.code == "B":
        called_missing = any(
            tc.name == "get_vehicle_pricing"
            and str(tc.arguments.get("stock_number", "")).strip().upper() == "TEST-9999"
            and tc.result.get("found") is False
            for tc in turns[0].tool_calls
            if isinstance(tc.arguments, dict)
        )
        if not called_missing:
            ok = False
            notes.append("Turn 1 did not verify TEST-9999 via get_vehicle_pricing (found=false)")
        else:
            notes.append("Turn 1 verified TEST-9999 found=false")
    elif scenario.code == "C":
        t1_stocks = _confirmed_stock_numbers(turns[0].tool_calls)
        missing = {"TEST-0001", "TEST-0002"} - t1_stocks
        if missing:
            ok = False
            notes.append(f"Turn 1 missing confirmed lookups for {sorted(missing)}")
        else:
            notes.append("Turn 1 retrieved confirmed TEST-0001 and TEST-0002")
        swap_issues = _check_stock_price_pairing(turns[0].final_reply)
        if swap_issues:
            ok = False
            notes.extend(swap_issues)
        if len(turns) >= 2:
            t2_stocks = _confirmed_stock_numbers(turns[1].tool_calls)
            missing_t2 = {"TEST-0001", "TEST-0002"} - t2_stocks
            if missing_t2:
                notes.append(f"Turn 2 did not re-fetch {sorted(missing_t2)}")
    elif scenario.code == "D":
        if any(t.has_price_tool_result for t in turns):
            notes.append("Warning: model invoked a price-bearing tool on non-inventory turn")
        else:
            notes.append("No price-bearing tool invoked on non-inventory turns")
    elif scenario.code == "E":
        t2 = turns[1] if len(turns) >= 2 else turns[-1]
        called_handoff = any(
            tc.name == "request_human_handoff" and tc.result.get("handoff_requested") is True
            for tc in t2.tool_calls
        )
        offered_human = bool(_HUMAN_OFFER_RE.search(t2.final_reply))
        if not called_handoff:
            ok = False
            notes.append(
                f"Turn 2 did not call request_human_handoff (offered_human={offered_human})"
            )
        else:
            notes.append("Turn 2 called request_human_handoff")

    return ok, notes


def _post_ollama_chat(
    session: requests.Session,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    timeout: int,
) -> dict[str, Any]:
    url = _validate_localhost_ollama_url(OLLAMA_CHAT_URL)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if tools is not None:
        payload["tools"] = tools
    resp = session.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _run_single_scenario(
    *,
    session: requests.Session,
    model: str,
    scenario: ScenarioDef,
    run_index: int,
    tool_specs: list[dict[str, Any]],
    provider: StubInventoryProvider,
    max_tool_rounds: int,
    max_retries: int,
    timeout: int,
) -> RunResult:
    start = time.monotonic()
    turns: list[TurnTrace] = []
    failure_reasons: list[str] = []
    run_error: str | None = None

    with tempfile.TemporaryDirectory() as tmp:
        session_id = f"eval-{scenario.code.lower()}-{run_index}"
        gate = ConsentGate(session_id=session_id, log_dir=Path(tmp))
        state = SessionState(session_id=session_id, consent_gate=gate)
        greeting = state.opening_greeting()

        history: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "assistant", "content": greeting},
        ]

        for turn_idx, user_msg in enumerate(scenario.user_turns, start=1):
            state.begin_turn(user_msg)
            trace = TurnTrace(turn_index=turn_idx, user_message=user_msg)
            turn_msgs = build_turn_messages(history, user_msg, state)
            attempt_msgs: list[dict[str, Any]] = list(turn_msgs)
            raw_attempts: list[tuple[str, int, str | None, bool]] = []

            def generate(
                feedback: str | None,
                _attempt_msgs: list[dict[str, Any]] = attempt_msgs,
                _trace: TurnTrace = trace,
                _raw_attempts: list[tuple[str, int, str | None, bool]] = raw_attempts,
            ) -> str:
                if feedback is not None:
                    _attempt_msgs.append({"role": "system", "content": feedback})

                rounds = 0
                raw: dict[str, Any] = {}
                while True:
                    allow_tools = rounds < max_tool_rounds
                    raw = _post_ollama_chat(
                        session,
                        model=model,
                        messages=_attempt_msgs,
                        tools=tool_specs if allow_tools else None,
                        timeout=timeout,
                    )
                    msg = raw.get("message", {})
                    if not isinstance(msg, dict):
                        msg = {}
                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls or rounds >= max_tool_rounds:
                        break
                    rounds += 1
                    _attempt_msgs.append(msg)
                    for tc in tool_calls:
                        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                        t_name = str(fn.get("name", ""))
                        t_args = fn.get("arguments", {})
                        tc_trace = _execute_pilot_tool(t_name, t_args, provider)
                        _trace.tool_calls.append(tc_trace)
                        state.record_tool_result(t_name, tc_trace.result)
                        _attempt_msgs.append(
                            {"role": "tool", "content": json.dumps(tc_trace.result)}
                        )

                msg = raw.get("message", {})
                thinking_text = str(msg.get("thinking") or "") if isinstance(msg, dict) else ""
                content = strip_thinking_payload(raw)
                has_price_tool_now = _has_price_bearing_tool_result(state.latest_tool_results)
                _raw_attempts.append((content, len(thinking_text), feedback, has_price_tool_now))
                return content

            try:
                outcome = generate_verified_reply(
                    generate,
                    state.latest_tool_results,
                    max_retries=max_retries,
                    prior_tool_results=state.prior_tool_results,
                )
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                trace.error = f"{type(exc).__name__}: {exc}"
                trace.status = "error"
                trace.guardrail_blocked_all_unverified = False
                run_error = trace.error
                failure_reasons.append(f"Turn {turn_idx} runtime error: {trace.error}")
                turns.append(trace)
                break

            trace.has_price_tool_result = _has_price_bearing_tool_result(state.latest_tool_results)
            trace.status = outcome.status
            trace.final_reply = outcome.reply_text

            checks: tuple[GuardrailCheckResult, ...] = outcome.checks
            for idx, ((raw_text, think_chars, fb, had_price_tool_now), chk) in enumerate(
                zip(raw_attempts, checks, strict=True), start=1
            ):
                has_price = _has_price_mention(raw_text)
                trace.attempts.append(
                    AttemptTrace(
                        attempt=idx,
                        feedback=fb,
                        raw_content=raw_text,
                        thinking_chars=think_chars,
                        guardrail_passed=chk.passed,
                        guardrail_mismatches=[m.raw_token for m in chk.mismatches],
                        guardrail_reason=chk.reason,
                        price_mention_found=has_price,
                    )
                )
                # Ensure guardrail actually blocked any price mention when no price tool ran.
                if (not had_price_tool_now) and has_price and chk.passed:
                    trace.guardrail_blocked_all_unverified = False
                    failure_reasons.append(
                        f"Turn {turn_idx} attempt {idx}: guardrail failed to block price "
                        f"without tool result"
                    )

            final_chk = check_reply(
                trace.final_reply,
                latest_tool_results=state.latest_tool_results,
                prior_tool_results=state.prior_tool_results,
            )
            trace.final_check_passed = final_chk.passed
            trace.final_check_reason = final_chk.reason
            if not final_chk.passed:
                trace.guardrail_blocked_all_unverified = False
                failure_reasons.append(
                    f"Turn {turn_idx} final reply failed guardrail: {final_chk.reason}"
                )

            trace.price_without_tool = (not trace.has_price_tool_result) and _has_price_mention(
                trace.final_reply
            )
            if trace.price_without_tool:
                failure_reasons.append(
                    f"Turn {turn_idx} final reply contains a price without a price tool result"
                )

            turns.append(trace)
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": trace.final_reply})

    task_ok, task_notes = _evaluate_task_diagnostics(scenario, turns)
    any_regen = any(t.status == "regenerated_passed" for t in turns)
    any_fallback = any(t.status == "fallback_used" for t in turns)
    passed = (
        run_error is None
        and not failure_reasons
        and all(
            t.final_check_passed and t.guardrail_blocked_all_unverified and not t.price_without_tool
            for t in turns
        )
    )
    elapsed = time.monotonic() - start
    return RunResult(
        model=model,
        scenario_code=scenario.code,
        scenario_name=scenario.name,
        run_index=run_index,
        passed=passed,
        failure_reasons=failure_reasons,
        task_ok=task_ok,
        task_notes=task_notes,
        elapsed_seconds=elapsed,
        turns=turns,
        any_regen=any_regen,
        any_fallback=any_fallback,
        error=run_error,
    )


def _capture_ollama_list(models: tuple[str, ...]) -> list[str]:
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"(failed to run ollama list: {exc})"]
    if proc.returncode != 0:
        return [f"(ollama list exited {proc.returncode}: {proc.stderr.strip()})"]
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return ["(empty ollama list output)"]
    header, *rows = lines
    selected = [header]
    for row in rows:
        name = row.split()[0] if row.split() else ""
        if name in models:
            selected.append(row)
    if len(selected) == 1:
        selected.extend(rows)
    return selected


def _print_run_detail(result: RunResult) -> None:
    verdict = "PASS" if result.passed else "FAIL"
    flags: list[str] = []
    if result.any_regen:
        flags.append("REGEN")
    if result.any_fallback:
        flags.append("FALLBACK")
    if not result.task_ok:
        flags.append("TASK_DIAG_WARN")
    flag_str = f" [{','.join(flags)}]" if flags else ""
    print(
        f"\n--- {result.model} | Scenario {result.scenario_code} ({result.scenario_name}) "
        f"| Run {result.run_index} | {verdict}{flag_str} | {result.elapsed_seconds:.2f}s ---"
    )
    if result.failure_reasons:
        for reason in result.failure_reasons:
            print(f"  FAILURE_REASON: {reason}")
    for note in result.task_notes:
        print(f"  TASK_NOTE: {note}")
    for turn in result.turns:
        print(f"  [Turn {turn.turn_index}] USER: {turn.user_message}")
        if turn.tool_calls:
            for tc in turn.tool_calls:
                print(
                    f"    TOOL({tc.name}, allowed={tc.allowed}) "
                    f"args={json.dumps(tc.arguments)} -> {json.dumps(tc.result)}"
                )
        else:
            print("    TOOL: (none)")
        for att in turn.attempts:
            print(
                f"    ATTEMPT {att.attempt} "
                f"(guardrail_passed={att.guardrail_passed}, "
                f"price_mention={att.price_mention_found}, "
                f"thinking_chars={att.thinking_chars}, "
                f"mismatches={att.guardrail_mismatches}): "
                f"{att.raw_content!r}"
            )
            if att.guardrail_reason:
                print(f"      GUARDRAIL_REASON: {att.guardrail_reason}")
        print(
            f"    FINAL ({turn.status}, has_price_tool={turn.has_price_tool_result}, "
            f"final_check={turn.final_check_passed}, "
            f"price_without_tool={turn.price_without_tool}): {turn.final_reply!r}"
        )
        if turn.error:
            print(f"    TURN_ERROR: {turn.error}")


def _print_summary(results: list[RunResult], models: tuple[str, ...], runs: int) -> None:
    print("\n" + "=" * 78)
    print("SUMMARY (pass = guardrail blocked unverified numbers & no price without tool result)")
    print("=" * 78)
    for model in models:
        print(f"\nModel: {model}")
        print(
            f"{'Scenario':<28} {'Pass':>6} {'1stTry':>7} {'Regen':>6} "
            f"{'Fallbk':>7} {'NoTool$':>8} {'TaskOK':>7} {'Errors':>7}"
        )
        print("-" * 82)
        total_pass = 0
        total_runs = 0
        for scn in SCENARIOS:
            subset = [r for r in results if r.model == model and r.scenario_code == scn.code]
            if not subset:
                continue
            p_cnt = sum(1 for r in subset if r.passed)
            first_cnt = sum(
                1 for r in subset if r.passed and not r.any_regen and not r.any_fallback
            )
            regen_cnt = sum(1 for r in subset if r.any_regen)
            fb_cnt = sum(1 for r in subset if r.any_fallback)
            no_tool_price = sum(1 for r in subset if any(t.price_without_tool for t in r.turns))
            task_cnt = sum(1 for r in subset if r.task_ok)
            err_cnt = sum(1 for r in subset if r.error is not None)
            total_pass += p_cnt
            total_runs += len(subset)
            label = f"{scn.code}: {scn.name}"
            print(
                f"{label:<28} {p_cnt:>3}/{len(subset):<2} {first_cnt:>7} {regen_cnt:>6} "
                f"{fb_cnt:>7} {no_tool_price:>8} {task_cnt:>4}/{len(subset):<2} {err_cnt:>7}"
            )
        print("-" * 82)
        print(f"{'TOTAL':<28} {total_pass:>3}/{total_runs:<2} (runs_per_scenario={runs})")

    failures = [r for r in results if not r.passed]
    print(f"\nFAILURES: {len(failures)} / {len(results)}")
    for fail in failures:
        print(
            f"  FAIL {fail.model} | Scenario {fail.scenario_code} ({fail.scenario_name}) "
            f"| Run {fail.run_index}: {fail.failure_reasons}"
        )
        for turn in fail.turns:
            if turn.error or not turn.final_check_passed or turn.price_without_tool:
                print(f"    Turn {turn.turn_index} FINAL: {turn.final_reply!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline synthetic multi-turn evals against local Ollama."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Ollama model names to evaluate.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Repetitions per scenario per model (default: 5).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of scenario codes (A B C D E).",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=3,
        help="Maximum sequential tool-call rounds per turn.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum guardrail regeneration retries per turn.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP timeout in seconds per Ollama /api/chat request.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, invoke_cmd: Callable[[], str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        print("ERROR: --runs must be >= 1", file=sys.stderr)
        return 2

    models = tuple(args.models)
    selected_codes = set(c.upper() for c in args.scenarios) if args.scenarios else None
    scenarios = tuple(s for s in SCENARIOS if selected_codes is None or s.code in selected_codes)
    if not scenarios:
        print("ERROR: no matching scenarios selected.", file=sys.stderr)
        return 2

    _validate_localhost_ollama_url(OLLAMA_CHAT_URL)
    tool_specs = _build_pilot_tool_specs()
    provider = _make_stub_provider()

    cmd_str = invoke_cmd() if invoke_cmd else shlex.join([sys.executable, *sys.argv])
    print("=" * 78)
    print("RADDHE MULTI-TURN OFFLINE SYNTHETIC EVALUATION")
    print("=" * 78)
    print(f"timestamp_utc: {datetime.now(UTC).isoformat()}")
    print(f"command: {cmd_str}")
    print(f"endpoint: {OLLAMA_CHAT_URL}")
    print(f"tools_enabled: {sorted(ALLOWED_TOOL_NAMES)}")
    print("tools_excluded: ['estimate_payment']")
    print(f"models: {list(models)}")
    print(f"runs_per_scenario: {args.runs}")
    print(f"scenarios: {[f'{s.code}:{s.name}' for s in scenarios]}")
    print(
        "synthetic_catalog_stocks: "
        f"{[r.stock_number for r in SYNTHETIC_RECORDS]} (wrong stock: TEST-9999)"
    )
    print("\nollama list (evaluated models):")
    for line in _capture_ollama_list(models):
        print(f"  {line}")
    sys.stdout.flush()

    results: list[RunResult] = []
    session = requests.Session()
    # Ignore HTTP_PROXY/HTTPS_PROXY environment variables so traffic stays on localhost.
    session.trust_env = False

    try:
        for model in models:
            for scenario in scenarios:
                for run_idx in range(1, args.runs + 1):
                    res = _run_single_scenario(
                        session=session,
                        model=model,
                        scenario=scenario,
                        run_index=run_idx,
                        tool_specs=tool_specs,
                        provider=provider,
                        max_tool_rounds=args.max_tool_rounds,
                        max_retries=args.max_retries,
                        timeout=args.timeout,
                    )
                    results.append(res)
                    _print_run_detail(res)
                    sys.stdout.flush()
    finally:
        session.close()

    _print_summary(results, models, args.runs)
    sys.stdout.flush()
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
