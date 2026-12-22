"""Session state model for adaptive dealership conversations and safety tracking."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator

from session.consent import (
    _UNSET,
    ConsentGate,
    ConsentRecord,
    assert_no_biometrics,
    assert_no_prohibited_pii,
    validate_session_id,
)

_HUMAN_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi(?:'m| am)\s+(?:a\s+)?(?:real\s+|actual\s+)?(?:human|person)\b", re.I),
    re.compile(r"\bnot\s+(?:an?\s+)?(?:ai|bot|robot|machine)\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'m| am)\s+(?:a\s+)?(?:human|live|real)\s+"
        r"(?:sales\s+)?(?:rep|representative|advisor)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\ban?\s+actual\s+person\b", re.IGNORECASE),
    # Spanish: "soy humano/a", "soy una persona real", "no soy una IA / un bot".
    # The lookbehind lets denials through: "No soy una persona, soy una asistente de IA."
    re.compile(r"(?<!\bno )\bsoy\s+(?:un\s+|una\s+)?(?:ser\s+)?human[oa]\b", re.IGNORECASE),
    re.compile(r"(?<!\bno )\bsoy\s+una\s+persona(?:\s+real)?\b", re.IGNORECASE),
    re.compile(r"\bno\s+soy\s+(?:un\s+|una\s+)?(?:ia|bot|robot|m[aá]quina)\b", re.IGNORECASE),
)

LANGUAGES = ("en", "es")


def validate_ai_identity_reply(reply: str) -> tuple[bool, str | None]:
    """Reject any assistant reply that claims or implies the assistant is human (Rule 3)."""
    straight = reply.replace("\u2019", "'")  # typographic apostrophes defeat the patterns
    for pattern in _HUMAN_CLAIM_PATTERNS:
        if pattern.search(straight):
            return False, "Reply claims human identity, violating AI disclosure policy."
    return True, None


class BudgetState(BaseModel):
    """Customer budget constraints gathered during conversation."""

    min_usd: int | None = Field(default=None, ge=0)
    max_usd: int | None = Field(default=None, ge=0)
    monthly_max_usd: int | None = Field(default=None, ge=0)
    raw_note: str | None = None

    @model_validator(mode="after")
    def validate_ordered_range(self) -> BudgetState:
        if self.min_usd is not None and self.max_usd is not None and self.min_usd > self.max_usd:
            raise ValueError(
                f"Budget range must be ordered (min_usd={self.min_usd} > max_usd={self.max_usd})."
            )
        return self

    @property
    def is_known(self) -> bool:
        return (
            self.max_usd is not None or self.min_usd is not None or self.monthly_max_usd is not None
        )


class VehicleInterest(BaseModel):
    """Customer vehicle preferences gathered during conversation."""

    make: str | None = None
    model: str | None = None
    trim: str | None = None
    year: int | None = None
    body_style: str | None = None
    color: str | None = None
    condition: str | None = None
    stock_number: str | None = None

    @property
    def is_specific(self) -> bool:
        return bool(self.stock_number or self.model)

    @property
    def is_known(self) -> bool:
        return any(
            [
                self.make,
                self.model,
                self.trim,
                self.year,
                self.body_style,
                self.color,
                self.condition,
                self.stock_number,
            ]
        )


class SessionState:
    """Mutable per-session state driving adaptivity, tool grounding, and handoff readiness."""

    def __init__(
        self,
        session_id: str,
        consent_gate: ConsentGate | None = None,
        language: str = "en",
    ) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported language: {language!r}")
        self.language = language  # the visitor's pick on the start card; fixed for the session
        self.session_id = validate_session_id(session_id)
        self.consent_gate = consent_gate or ConsentGate(session_id=self.session_id)
        self.consent_gate.bind_revoke_callback(self._scrub_personal_data)

        self.ai_disclosed: bool = False
        self.human_handoff_offered: bool = False
        self.human_handoff_requested: bool = False
        # CRM ticket id once a handoff is sent; every path checks it so a session sends one.
        self.handoff_dispatch_id: str | None = None

        self.budget: BudgetState = BudgetState()
        self.vehicle_interest: VehicleInterest = VehicleInterest()
        self.vehicles_discussed: list[str] = []
        self.objections: list[str] = []
        self.resolved_objections: dict[str, str] = {}
        self.questions_answered: list[str] = []
        self._answered_keys: set[str] = set()

        self.asked_trade_in_or_financing: bool = False
        self.requested_test_drive_or_callback: bool = False
        self.buying_timeline: str | None = None

        self.latest_tool_results: list[dict[str, Any]] = []
        # Earlier turns' results; the guardrail lets these ground model years only.
        self.prior_tool_results: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []
        self._stored_personal_data: dict[str, Any] | None = None

    @property
    def consent(self) -> ConsentRecord:
        """Read-only view of the ConsentGate's authoritative consent record."""
        return self.consent_gate.record

    @property
    def open_objections(self) -> list[str]:
        return [obj for obj in self.objections if obj not in self.resolved_objections]

    @property
    def stored_personal_data(self) -> dict[str, Any] | None:
        if not self.consent_gate.is_granted():
            return None
        return self._stored_personal_data

    def _scrub_personal_data(self) -> None:
        self._stored_personal_data = None
        self.turns.clear()
        self.budget = BudgetState(
            min_usd=self.budget.min_usd,
            max_usd=self.budget.max_usd,
            monthly_max_usd=self.budget.monthly_max_usd,
            raw_note=None,
        )

    def record_consent(
        self,
        granted: bool,
        *,
        timestamp: datetime | None = _UNSET,
        scope: list[str] | tuple[str, ...] = ("contact", "transcript", "audio"),
        reason: str | None = None,
    ) -> ConsentRecord:
        """Single write-path proxy delegating consent recording to ConsentGate."""
        return self.consent_gate.record_consent(
            granted=granted,
            scope=scope,
            reason=reason,
            timestamp=timestamp,
        )

    def opening_greeting(self) -> str:
        """Emit mandatory Rule 3 AI disclosure and Rule 7 human-handoff offer."""
        self.ai_disclosed = True
        self.human_handoff_offered = True
        if self.language == "es":
            return (
                "¡Hola! Soy Raddhe, una asistente de ventas de inteligencia artificial de este "
                "concesionario. Puedo consultar el inventario y datos verificados de "
                "los vehículos, y puede pedir hablar con un representante de ventas humano "
                "en cualquier momento."
            )
        return (
            "Hello! I'm Raddhe, an AI sales assistant for this dealership. "
            "I can help check inventory and verified vehicle details, and you can "
            "ask to speak with a human sales representative at any point."
        )

    def mark_human_offered(self) -> None:
        self.human_handoff_offered = True

    def request_human(self) -> None:
        self.human_handoff_requested = True
        self.human_handoff_offered = True

    def set_budget(
        self,
        *,
        min_usd: int | None = None,
        max_usd: int | None = None,
        monthly_max_usd: int | None = None,
        raw_note: str | None = None,
    ) -> None:
        if raw_note is not None:
            assert_no_biometrics(raw_note)
            assert_no_prohibited_pii(raw_note)
        self.budget = BudgetState(
            min_usd=min_usd if min_usd is not None else self.budget.min_usd,
            max_usd=max_usd if max_usd is not None else self.budget.max_usd,
            monthly_max_usd=(
                monthly_max_usd if monthly_max_usd is not None else self.budget.monthly_max_usd
            ),
            raw_note=raw_note if raw_note is not None else self.budget.raw_note,
        )

    def add_vehicle(self, stock_number: str) -> None:
        """Track a discussed vehicle stock number without duplicates."""
        normalized = stock_number.strip().upper()
        if not normalized:
            raise ValueError("Stock number cannot be empty.")
        if normalized not in self.vehicles_discussed:
            self.vehicles_discussed.append(normalized)

    def set_vehicle_interest(
        self,
        *,
        make: str | None = None,
        model: str | None = None,
        trim: str | None = None,
        year: int | None = None,
        body_style: str | None = None,
        color: str | None = None,
        condition: str | None = None,
        stock_number: str | None = None,
    ) -> None:
        if stock_number is not None:
            self.add_vehicle(stock_number)
        self.vehicle_interest = VehicleInterest(
            make=make if make is not None else self.vehicle_interest.make,
            model=model if model is not None else self.vehicle_interest.model,
            trim=trim if trim is not None else self.vehicle_interest.trim,
            year=year if year is not None else self.vehicle_interest.year,
            body_style=body_style if body_style is not None else self.vehicle_interest.body_style,
            color=color if color is not None else self.vehicle_interest.color,
            condition=condition if condition is not None else self.vehicle_interest.condition,
            stock_number=(
                stock_number.strip().upper()
                if stock_number is not None
                else self.vehicle_interest.stock_number
            ),
        )

    def add_objection(self, objection: str) -> None:
        assert_no_biometrics(objection)
        assert_no_prohibited_pii(objection)
        cleaned = objection.strip()
        if cleaned and cleaned not in self.objections:
            self.objections.append(cleaned)

    def resolve_objection(self, objection: str, resolution_note: str) -> None:
        assert_no_biometrics(objection)
        assert_no_prohibited_pii(objection)
        assert_no_biometrics(resolution_note)
        assert_no_prohibited_pii(resolution_note)
        cleaned = objection.strip()
        if cleaned and cleaned not in self.objections:
            self.objections.append(cleaned)
        if cleaned:
            self.resolved_objections[cleaned] = resolution_note.strip()

    def record_question_answered(self, question: str) -> None:
        """Record an answered question once (case- and whitespace-normalized)."""
        assert_no_biometrics(question)
        assert_no_prohibited_pii(question)
        cleaned = " ".join(question.strip().split())
        key = cleaned.lower()
        if cleaned and key not in self._answered_keys:
            self._answered_keys.add(key)
            self.questions_answered.append(cleaned)

    def begin_turn(self, user_message: str) -> None:
        """Start a new conversation turn and reset turn-scoped tool results."""
        assert_no_biometrics(user_message)
        assert_no_prohibited_pii(user_message)
        self.prior_tool_results.extend(self.latest_tool_results)
        self.latest_tool_results = []
        if self.consent_gate.is_scope_allowed("transcript"):
            self.turns.append(
                {
                    "role": "user",
                    "content": user_message,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

    def record_tool_result(self, tool_name: str, result: dict[str, Any]) -> None:
        """Attach a tool output strictly to the active turn and track confirmed stock numbers."""
        self.latest_tool_results.append({"tool": tool_name, "result": result})
        if tool_name == "get_vehicle_pricing" and result.get("found") is True:
            stock = result.get("stock_number")
            if isinstance(stock, str) and stock.strip():
                self.add_vehicle(stock)
        elif tool_name == "search_inventory" and result.get("confirmed") is True:
            matches = result.get("matches")
            if isinstance(matches, list):
                for item in matches:
                    if isinstance(item, dict):
                        stock = item.get("stock_number")
                        if isinstance(stock, str) and stock.strip():
                            self.add_vehicle(stock)

    def end_session(self) -> None:
        """End the session normally: delete any saved audio or other session media."""
        self.consent_gate.delete_session_media()

    def record_assistant_turn(self, reply_text: str) -> None:
        """Store assistant reply in transcript only if transcript consent is active."""
        assert_no_biometrics(reply_text)
        assert_no_prohibited_pii(reply_text)
        if self.consent_gate.is_scope_allowed("transcript"):
            self.turns.append(
                {
                    "role": "assistant",
                    "content": reply_text,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )

    def store_visitor_data(
        self,
        *,
        visitor_name: str | None = None,
        visitor_phone: str | None = None,
        visitor_email: str | None = None,
        transcript: str | None = None,
        audio_ref: str | None = None,
        video_ref: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store visitor PII or media references ONLY after scoped UTC consent (Rules 4 & 5)."""
        payload: dict[str, Any] = {
            "visitor_name": visitor_name,
            "visitor_phone": visitor_phone,
            "visitor_email": visitor_email,
            "transcript": transcript,
            "audio_ref": audio_ref,
            "video_ref": video_ref,
            "extra_metadata": extra_metadata,
        }
        assert_no_biometrics(payload)
        assert_no_prohibited_pii(payload)

        required_scopes: list[str] = []
        if visitor_name is not None or visitor_phone is not None or visitor_email is not None:
            required_scopes.append("contact")
        if transcript is not None:
            required_scopes.append("transcript")
        if audio_ref is not None:
            required_scopes.append("audio")
        if video_ref is not None:
            required_scopes.append("video")
        if not required_scopes:
            required_scopes.append("personal_data")

        stored_at = datetime.now(UTC)
        for scope_name in required_scopes:
            stored_at = self.consent_gate.require_storage_consent(scope_name)

        merged = dict(self._stored_personal_data or {})
        for key, value in payload.items():
            if value is not None:
                merged[key] = value
        merged["stored_at"] = stored_at.isoformat()
        self._stored_personal_data = merged
        return dict(merged)
