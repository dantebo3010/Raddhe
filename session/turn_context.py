"""Builds per-turn model messages that carry verified stock numbers, never stale figures."""

from __future__ import annotations

from typing import Any

from session.state import SessionState


def build_turn_messages(
    history: list[dict[str, Any]],
    user_message: str,
    state: SessionState,
) -> list[dict[str, Any]]:
    """Build active-turn messages carrying verified stock numbers only (no stale figures)."""
    messages = list(history)
    if state.vehicles_discussed:
        stocks = ", ".join(state.vehicles_discussed)
        messages.append(
            {
                "role": "system",
                "content": (
                    "Verified stock numbers previously discussed in this session: "
                    f"{stocks}. Never guess or invent stock numbers. When answering about "
                    "a previously discussed vehicle, call get_vehicle_pricing with its exact "
                    "stock number from this list in the current turn before stating any figure."
                ),
            }
        )
    messages.append({"role": "user", "content": user_message})
    return messages
