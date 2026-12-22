"""TDD tests for CLI scenario harness (python -m tests.harness --scenario <name>)."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_stock",
        "two_vehicles",
        "non_inventory",
        "multiturn",
        "consent_gate",
        "handoff_ready",
        "handoff_explicit",
    ],
)
def test_cli_harness_runs_offline_scenarios(scenario: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tests.harness", "--scenario", scenario],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PASS" in proc.stdout


def test_cli_harness_rejects_unknown_scenario() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tests.harness", "--scenario", "does_not_exist"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_offline_scenarios_fail_when_stub_reply_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bump every catalog price so the harness's fixed stub replies quote stale figures.
    import importlib

    from tests import harness
    from tools.inventory_provider import _SYNTHETIC_CATALOG, StubInventoryProvider

    # tools/__init__ re-exports same-named functions, so fetch the modules themselves.
    pricing_mod = importlib.import_module("tools.get_vehicle_pricing")
    search_mod = importlib.import_module("tools.search_inventory")

    stale = StubInventoryProvider(
        records=tuple(
            r.model_copy(update={"list_price_usd": r.list_price_usd + 1000})
            for r in _SYNTHETIC_CATALOG
        )
    )
    monkeypatch.setattr(search_mod, "get_inventory_provider", lambda: stale)
    monkeypatch.setattr(pricing_mod, "get_inventory_provider", lambda: stale)

    assert harness._run_two_vehicles(False, None)[0] is False
    assert harness._run_multiturn(False, None)[0] is False
