"""Tool: fetch exact vehicle pricing and details by dealership stock number."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from tools.inventory_provider import InventoryProvider, get_inventory_provider


class GetVehiclePricingInput(BaseModel):
    """Input schema requiring an explicit stock number."""

    stock_number: str = Field(min_length=1, description="Dealership stock number (e.g. TEST-0101).")


class GetVehiclePricingOutput(BaseModel):
    """Typed output schema for single-vehicle verified pricing."""

    found: bool
    stock_number: str
    year: int | None = None
    make: str | None = None
    model: str | None = None
    trim: str | None = None
    color: str | None = None
    condition: str | None = None
    mileage: int | None = None
    list_price_usd: int | None = None
    doc_fee_usd: int | None = None
    apr_percent: Decimal | None = None
    apr_term_months: int | None = None
    error: str | None = None


TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_vehicle_pricing",
        "description": "Get exact pricing and details for a specific stock number.",
        "parameters": {
            "type": "object",
            "properties": {
                "stock_number": {
                    "type": "string",
                    "description": "Exact dealership stock number (e.g., TEST-0101).",
                }
            },
            "required": ["stock_number"],
        },
    },
}


def get_vehicle_pricing(
    payload: GetVehiclePricingInput,
    provider: InventoryProvider | None = None,
) -> GetVehiclePricingOutput:
    """Look up verified vehicle pricing using the configured InventoryProvider."""
    normalized = payload.stock_number.strip().upper()
    if not normalized:
        return GetVehiclePricingOutput(
            found=False,
            stock_number=payload.stock_number,
            error="Stock number is required to confirm vehicle pricing.",
        )

    active_provider = provider or get_inventory_provider()
    record = active_provider.get_vehicle(normalized)
    if record is None:
        return GetVehiclePricingOutput(
            found=False,
            stock_number=normalized,
            error=f"Stock number {normalized} was not found in current inventory.",
        )

    terms = active_provider.get_financing_terms(record.condition)
    default_apr = terms[0].apr_percent if terms else None
    default_term = terms[0].term_months if terms else None

    return GetVehiclePricingOutput(
        found=True,
        stock_number=record.stock_number,
        year=record.year,
        make=record.make,
        model=record.model,
        trim=record.trim,
        color=record.color,
        condition=record.condition,
        mileage=record.mileage,
        list_price_usd=record.list_price_usd,
        doc_fee_usd=record.doc_fee_usd,
        apr_percent=default_apr,
        apr_term_months=default_term,
    )
