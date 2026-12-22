"""Tool: estimate monthly vehicle payment strictly from InventoryProvider pricing/terms."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, Field

from tools.inventory_provider import InventoryProvider, get_inventory_provider


class EstimatePaymentInput(BaseModel):
    """Input schema for estimating monthly financing payment."""

    stock_number: str = Field(min_length=1)
    down_payment_usd: int = Field(default=0, ge=0)
    term_months: int = Field(default=60, ge=12, le=84)


class EstimatePaymentOutput(BaseModel):
    """Typed output schema for financing estimate."""

    confirmed: bool
    stock_number: str
    list_price_usd: int | None = None
    down_payment_usd: int
    financed_amount_usd: int | None = None
    term_months: int
    apr_percent: Decimal | None = None
    estimated_monthly_usd: int | None = None
    disclaimer: str = "Estimate excludes taxes, title, registration, and final credit approval."
    cannot_confirm_reason: str | None = None


TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "estimate_payment",
        "description": "Estimate monthly payment for a specific stock number using verified rates.",
        "parameters": {
            "type": "object",
            "properties": {
                "stock_number": {"type": "string"},
                "down_payment_usd": {"type": "integer"},
                "term_months": {"type": "integer"},
            },
            "required": ["stock_number"],
        },
    },
}


def estimate_payment(
    payload: EstimatePaymentInput,
    provider: InventoryProvider | None = None,
) -> EstimatePaymentOutput:
    """Calculate monthly payment strictly from provider vehicle price and financing terms."""
    active_provider = provider or get_inventory_provider()
    normalized = payload.stock_number.strip().upper()
    record = active_provider.get_vehicle(normalized)
    if record is None:
        return EstimatePaymentOutput(
            confirmed=False,
            stock_number=normalized,
            down_payment_usd=payload.down_payment_usd,
            term_months=payload.term_months,
            cannot_confirm_reason=f"Stock number {normalized} was not found.",
        )

    if record.list_price_usd <= 0:
        return EstimatePaymentOutput(
            confirmed=False,
            stock_number=normalized,
            down_payment_usd=payload.down_payment_usd,
            term_months=payload.term_months,
            cannot_confirm_reason="Vehicle price is unavailable.",
        )

    if payload.down_payment_usd > record.list_price_usd:
        return EstimatePaymentOutput(
            confirmed=False,
            stock_number=normalized,
            list_price_usd=record.list_price_usd,
            down_payment_usd=payload.down_payment_usd,
            term_months=payload.term_months,
            cannot_confirm_reason="Down payment exceeds list price.",
        )

    terms = active_provider.get_financing_terms(record.condition)
    matching = [t for t in terms if t.term_months == payload.term_months]
    selected_term = matching[0] if matching else None
    if selected_term is None or selected_term.apr_percent < 0:
        return EstimatePaymentOutput(
            confirmed=False,
            stock_number=record.stock_number,
            list_price_usd=record.list_price_usd,
            down_payment_usd=payload.down_payment_usd,
            term_months=payload.term_months,
            cannot_confirm_reason=(
                f"{payload.term_months}-month financing term is unavailable for "
                f"{record.condition} vehicles."
            ),
        )

    principal_int = record.list_price_usd - payload.down_payment_usd
    principal = Decimal(principal_int)
    if principal_int == 0:
        monthly = 0
    elif selected_term.apr_percent == Decimal("0"):
        monthly = int(
            (principal / Decimal(selected_term.term_months)).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
    else:
        monthly_rate = selected_term.apr_percent / Decimal(100) / Decimal(12)
        n = selected_term.term_months
        factor = (Decimal(1) + monthly_rate) ** n
        payment_dec = principal * (monthly_rate * factor) / (factor - Decimal(1))
        monthly = int(payment_dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    return EstimatePaymentOutput(
        confirmed=True,
        stock_number=record.stock_number,
        list_price_usd=record.list_price_usd,
        down_payment_usd=payload.down_payment_usd,
        financed_amount_usd=principal_int,
        term_months=selected_term.term_months,
        apr_percent=selected_term.apr_percent,
        estimated_monthly_usd=monthly,
    )
