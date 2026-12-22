"""Swappable inventory data provider interface and synthetic dealership stub.

To connect a real DMS or inventory feed later, replace or implement
``InventoryProvider`` in this file and return it from ``get_inventory_provider()``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel


class InventoryRecord(BaseModel):
    """Canonical vehicle record returned by an inventory source."""

    stock_number: str
    year: int
    make: str
    model: str
    trim: str
    body_style: str = "SUV"
    color: str
    condition: Literal["New", "Used", "CPO"]
    mileage: int
    list_price_usd: int
    doc_fee_usd: int = 200


class FinancingTerm(BaseModel):
    """Canonical financing term offered for a vehicle condition."""

    condition: str
    term_months: int
    apr_percent: Decimal


class InventoryProvider(Protocol):
    """Boundary protocol for dealership inventory and financing lookups."""

    def search_vehicles(
        self,
        *,
        query: str = "",
        max_price_usd: int | None = None,
        limit: int = 5,
    ) -> list[InventoryRecord]:
        """Search vehicles matching query and optional maximum price."""

    def get_vehicle(self, stock_number: str) -> InventoryRecord | None:
        """Fetch exact vehicle record by dealership stock number."""

    def get_financing_terms(self, condition: str) -> list[FinancingTerm]:
        """Fetch available financing terms for a given vehicle condition."""


_SYNTHETIC_CATALOG: tuple[InventoryRecord, ...] = (
    InventoryRecord(
        stock_number="TEST-0101",
        year=2024,
        make="Acme",
        model="Strider",
        trim="Base",
        body_style="SUV",
        color="White",
        condition="CPO",
        mileage=10000,
        list_price_usd=20000,
        doc_fee_usd=200,
    ),
    InventoryRecord(
        stock_number="TEST-0102",
        year=2023,
        make="Borealis",
        model="Ridge",
        trim="Plus",
        body_style="SUV",
        color="Silver",
        condition="Used",
        mileage=20000,
        list_price_usd=25000,
        doc_fee_usd=200,
    ),
    InventoryRecord(
        stock_number="TEST-0103",
        year=2023,
        make="Acme",
        model="Summit",
        trim="Max",
        body_style="SUV",
        color="Gray",
        condition="CPO",
        mileage=30000,
        list_price_usd=35000,
        doc_fee_usd=200,
    ),
)

_SYNTHETIC_FINANCING: tuple[FinancingTerm, ...] = (
    FinancingTerm(condition="CPO", term_months=60, apr_percent=Decimal("5.0")),
    FinancingTerm(condition="CPO", term_months=72, apr_percent=Decimal("5.5")),
    FinancingTerm(condition="Used", term_months=60, apr_percent=Decimal("6.0")),
    FinancingTerm(condition="New", term_months=60, apr_percent=Decimal("4.0")),
)


class StubInventoryProvider:
    """Synthetic dealership inventory stub (no external DMS/CRM connection)."""

    def __init__(
        self,
        records: tuple[InventoryRecord, ...] = _SYNTHETIC_CATALOG,
        financing: tuple[FinancingTerm, ...] = _SYNTHETIC_FINANCING,
    ) -> None:
        self._records = records
        self._financing = financing

    def search_vehicles(
        self,
        *,
        query: str = "",
        max_price_usd: int | None = None,
        limit: int = 5,
    ) -> list[InventoryRecord]:
        tokens = [tok.lower() for tok in query.strip().split() if tok.strip()]
        matches: list[InventoryRecord] = []
        for item in self._records:
            haystack = (
                f"{item.stock_number} {item.year} {item.make} {item.model} "
                f"{item.trim} {item.body_style} {item.color} {item.condition}"
            ).lower()
            if tokens and not all(tok in haystack for tok in tokens):
                continue
            if max_price_usd is not None and item.list_price_usd > max_price_usd:
                continue
            matches.append(item)
        return matches[:limit]

    def get_vehicle(self, stock_number: str) -> InventoryRecord | None:
        normalized = stock_number.strip().upper()
        if not normalized:
            return None
        for item in self._records:
            if item.stock_number.upper() == normalized:
                return item
        return None

    def get_financing_terms(self, condition: str) -> list[FinancingTerm]:
        normalized = condition.strip().lower()
        return [t for t in self._financing if t.condition.lower() == normalized]


def get_inventory_provider() -> InventoryProvider:
    """Return the active inventory provider (stub until DMS API is integrated)."""
    return StubInventoryProvider()
