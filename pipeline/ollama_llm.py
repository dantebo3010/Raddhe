"""Local Ollama chat with tool calling, shaped as a GenerateFn for run_voice_session."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import requests
from pydantic import BaseModel, ValidationError

from config.loader import load_model_config
from handoff.router import HandoffTarget, evaluate_handoff
from session.state import SessionState
from session.turn_context import build_turn_messages
from tools.get_vehicle_pricing import TOOL_SPEC as PRICING_SPEC
from tools.get_vehicle_pricing import GetVehiclePricingInput, get_vehicle_pricing
from tools.inventory_provider import InventoryProvider
from tools.request_human_handoff import TOOL_SPEC as HANDOFF_SPEC
from tools.request_human_handoff import RequestHumanHandoffInput, request_human_handoff
from tools.search_inventory import TOOL_SPEC as SEARCH_SPEC
from tools.search_inventory import SearchInventoryInput, search_inventory

SYSTEM_PROMPT = (
    "You are Raddhe, an AI sales assistant for an auto dealership. "
    "Disclose that you are an AI and never claim to be human. "
    "Never use pressure tactics, urgency, or scarcity language. "
    "Offer to connect the visitor with a human sales representative anytime. "
    "You only have access to search_inventory, get_vehicle_pricing, and request_human_handoff. "
    "Always call a tool in the current turn before stating any price, fee, mileage, year, APR, "
    "or inventory count. Never invent or estimate numbers from memory or prior turns. "
    "If a tool returns no match or found=false, say you cannot confirm the figure and offer "
    "a human sales representative. Keep replies short enough to speak aloud."
)

# Appended for Spanish sessions: the guardrail checks digits, so figures must never be words.
SPANISH_PROMPT = (
    "The visitor chose Spanish. Reply only in Spanish, and still say you are an AI. "
    "Write every number as digits in US format, for example $25,000 or 4.9%, never as words."
)

# Same three tools the eval enables; estimate_payment stays off until counsel review.
_TOOLS: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel]]] = {
    "search_inventory": (SearchInventoryInput, search_inventory),
    "get_vehicle_pricing": (GetVehiclePricingInput, get_vehicle_pricing),
    "request_human_handoff": (RequestHumanHandoffInput, request_human_handoff),
}
TOOL_SPECS: list[dict[str, Any]] = [SEARCH_SPEC, PRICING_SPEC, HANDOFF_SPEC]

Post = Callable[[dict[str, Any]], dict[str, Any]]


def run_tool(name: str, raw_args: Any, provider: InventoryProvider | None = None) -> dict[str, Any]:
    """Run one model-requested tool; anything invalid becomes an error result, never a raise."""
    if name not in _TOOLS:
        return {"confirmed": False, "error": f"Tool not available: {name}"}
    args = raw_args
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return {"confirmed": False, "error": f"Invalid JSON tool arguments: {exc}"}
    input_model, fn = _TOOLS[name]
    try:
        payload = input_model.model_validate(args)
    except ValidationError as exc:
        return {
            "confirmed": False,
            "error": f"Invalid tool arguments: {exc.error_count()} error(s)",
        }
    if name == "request_human_handoff":
        return fn(payload).model_dump(mode="json")
    return fn(payload, provider=provider).model_dump(mode="json")


def _local_post() -> Post:
    cfg = load_model_config()  # validates the URL is localhost-only
    session = requests.Session()
    session.trust_env = False  # ignore proxy env vars so traffic stays on this machine

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        response = session.post(cfg.ollama_url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()

    return post


def make_ollama_generate(
    *,
    post: Post | None = None,
    model: str | None = None,
    max_tool_rounds: int = 3,
    handoff_target: HandoffTarget | None = None,
) -> Callable[[SessionState, str, str | None], dict[str, Any]]:
    """Return a GenerateFn that chats with local Ollama and runs requested tools.

    handoff_target is the CRM seam: a confirmed request_human_handoff call is dispatched to it
    through evaluate_handoff (consent-aware payload). None keeps handoffs local.
    """
    send = post or _local_post()
    model_name = model or load_model_config().default

    def generate(state: SessionState, user_text: str, feedback: str | None) -> dict[str, Any]:
        # Earlier turns exist only with transcript consent; the stock-number note covers the rest.
        history = [{"role": t["role"], "content": t["content"]} for t in state.turns[:-1]]
        system = SYSTEM_PROMPT + (" " + SPANISH_PROMPT if state.language == "es" else "")
        messages = [{"role": "system", "content": system}]
        messages += build_turn_messages(history, user_text, state)
        if feedback is not None:
            messages.append({"role": "system", "content": feedback})

        rounds = 0
        while True:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": list(messages),
                "stream": False,
            }
            # A guardrail retry answers from the results already fetched this turn.
            retrying_with_results = feedback is not None and bool(state.latest_tool_results)
            if rounds < max_tool_rounds and not retrying_with_results:
                payload["tools"] = TOOL_SPECS
            raw = send(payload)
            message = raw.get("message") or {}
            calls = message.get("tool_calls") or []
            if not calls or rounds >= max_tool_rounds:
                return raw
            rounds += 1
            messages.append(message)
            for call in calls:
                fn = call.get("function", {}) if isinstance(call, dict) else {}
                name = str(fn.get("name", ""))
                result = run_tool(name, fn.get("arguments", {}))
                state.record_tool_result(name, result)
                if name == "request_human_handoff" and result.get("handoff_requested"):
                    if state.handoff_dispatch_id is not None:
                        # One ticket per session, shared with the dashboard's "Talk to a human".
                        messages.append({"role": "tool", "content": json.dumps(result)})
                        continue
                    decision = evaluate_handoff(
                        state,
                        explicit_human_request=True,
                        # Fixed code: model free text may carry visitor PII across the CRM boundary.
                        reason="visitor_requested_human",
                        target=handoff_target,
                    )
                    # Set only after the CRM accepts, so a failed send is retried.
                    state.handoff_dispatch_id = decision.dispatch_id
                messages.append({"role": "tool", "content": json.dumps(result)})

    return generate
