"""Tool: request a handoff to a human dealership sales representative."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RequestHumanHandoffInput(BaseModel):
    """Input schema for requesting human sales rep assistance."""

    reason: str = Field(min_length=1, description="Why the visitor wants or needs a human rep.")


class RequestHumanHandoffOutput(BaseModel):
    """Typed output schema confirming human handoff request."""

    handoff_requested: bool
    reason: str
    message: str


TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "request_human_handoff",
        "description": "Offer or trigger an immediate handoff to a human sales representative.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Summary of why the visitor wants a human representative.",
                }
            },
            "required": ["reason"],
        },
    },
}


def request_human_handoff(payload: RequestHumanHandoffInput) -> RequestHumanHandoffOutput:
    """Confirm human handoff availability without requiring readiness score or consent."""
    return RequestHumanHandoffOutput(
        handoff_requested=True,
        reason=payload.reason.strip(),
        message="I can connect you with a human sales representative right away.",
    )
