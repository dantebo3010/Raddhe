"""Tool: search synthetic dealership inventory with typed input/output schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from tools.inventory_provider import InventoryProvider, get_inventory_provider


class SearchInventoryInput(BaseModel):
    """Input schema for searching available dealership inventory."""

    query: str = Field(default="", description="Keywords such as make, model, trim, or SUV.")
    max_price_usd: int | None = Field(
        default=None, ge=0, description="Optional maximum list price in USD."
    )
    limit: int = Field(default=5, ge=1, le=20)


class VehicleSummary(BaseModel):
    """Summary fields returned for a matching inventory unit."""

    stock_number: str
    year: int
    make: str
    model: str
    trim: str
    body_style: str
    color: str
    condition: str
    list_price_usd: int


class SearchInventoryOutput(BaseModel):
    """Typed output schema for inventory search results."""

    confirmed: bool
    count: int
    matches: list[VehicleSummary]
    applied_max_price_usd: int | None = None
    cannot_confirm_reason: str | None = None


TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_inventory",
        "description": "Search available dealership inventory by keywords and optional max price.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Make, model, trim, or body style."},
                "max_price_usd": {"type": "integer", "description": "Maximum price in USD."},
            },
            "required": ["query"],
        },
    },
}


def search_inventory(
    payload: SearchInventoryInput,
    provider: InventoryProvider | None = None,
) -> SearchInventoryOutput:
    """Search inventory via the active InventoryProvider."""
    active_provider = provider or get_inventory_provider()
    records = active_provider.search_vehicles(
        query=payload.query,
        max_price_usd=payload.max_price_usd,
        limit=payload.limit,
    )
    summaries = [
        VehicleSummary(
            stock_number=r.stock_number,
            year=r.year,
            make=r.make,
            model=r.model,
            trim=r.trim,
            body_style=r.body_style,
            color=r.color,
            condition=r.condition,
            list_price_usd=r.list_price_usd,
        )
        for r in records
    ]
    if not summaries:
        return SearchInventoryOutput(
            confirmed=False,
            count=0,
            matches=[],
            applied_max_price_usd=payload.max_price_usd,
            cannot_confirm_reason="No matching vehicles found in current inventory.",
        )
    return SearchInventoryOutput(
        confirmed=True,
        count=len(summaries),
        matches=summaries,
        applied_max_price_usd=payload.max_price_usd,
    )
