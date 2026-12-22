"""TDD tests for swappable inventory tools and the pricing/number guardrail."""

from __future__ import annotations

from decimal import Decimal

import pytest

from tools.estimate_payment import EstimatePaymentInput, estimate_payment
from tools.get_vehicle_pricing import GetVehiclePricingInput, get_vehicle_pricing
from tools.inventory_provider import (
    FinancingTerm,
    InventoryProvider,
    InventoryRecord,
    StubInventoryProvider,
)
from tools.pricing_guardrail import (
    EMPTY_REPLY_FALLBACK,
    check_reply,
    generate_verified_reply,
    strip_thinking_payload,
)
from tools.request_human_handoff import RequestHumanHandoffInput, request_human_handoff
from tools.search_inventory import SearchInventoryInput, search_inventory


class FakeCustomDMSProvider(InventoryProvider):
    """Minimal custom provider verifying one-file DMS swappability."""

    def search_vehicles(
        self,
        *,
        query: str = "",
        max_price_usd: int | None = None,
        limit: int = 5,
    ) -> list[InventoryRecord]:
        items = [
            InventoryRecord(
                stock_number="DMS-777",
                year=2025,
                make="Cobalt",
                model="H-150",
                trim="XLT",
                color="Blue",
                condition="New",
                mileage=12,
                list_price_usd=49500,
                doc_fee_usd=225,
            )
        ]
        out = []
        for item in items:
            haystack = f"{item.year} {item.make} {item.model} {item.trim}".lower()
            if query.lower() in haystack and (
                max_price_usd is None or item.list_price_usd <= max_price_usd
            ):
                out.append(item)
        return out[:limit]

    def get_vehicle(self, stock_number: str) -> InventoryRecord | None:
        if stock_number.upper() == "DMS-777":
            return self.search_vehicles()[0]
        return None

    def get_financing_terms(self, condition: str) -> list[FinancingTerm]:
        return [FinancingTerm(condition=condition, term_months=60, apr_percent=Decimal("0.0"))]


def test_custom_inventory_provider_swaps_cleanly_across_tools() -> None:
    provider = FakeCustomDMSProvider()

    search_out = search_inventory(SearchInventoryInput(query="H-150"), provider=provider)
    assert search_out.confirmed is True
    assert search_out.count == 1
    assert search_out.matches[0].stock_number == "DMS-777"

    price_out = get_vehicle_pricing(
        GetVehiclePricingInput(stock_number="DMS-777"), provider=provider
    )
    assert price_out.found is True
    assert price_out.list_price_usd == 49500

    pay_out = estimate_payment(
        EstimatePaymentInput(stock_number="DMS-777", down_payment_usd=9500, term_months=60),
        provider=provider,
    )
    assert pay_out.confirmed is True
    assert pay_out.apr_percent == Decimal("0.0")
    assert pay_out.financed_amount_usd == 40000


def test_stub_search_and_pricing_handle_hits_and_wrong_stock() -> None:
    provider = StubInventoryProvider()

    suvs = search_inventory(
        SearchInventoryInput(query="SUV", max_price_usd=30000), provider=provider
    )
    assert suvs.confirmed is True
    assert suvs.applied_max_price_usd == 30000
    assert suvs.count >= 1
    assert all(m.list_price_usd <= 30000 for m in suvs.matches)

    missing_search = search_inventory(SearchInventoryInput(query="Submarine"), provider=provider)
    assert missing_search.confirmed is False
    assert missing_search.count == 0
    assert missing_search.matches == []

    wrong_stock = get_vehicle_pricing(
        GetVehiclePricingInput(stock_number="TEST-9999"), provider=provider
    )
    assert wrong_stock.found is False
    assert wrong_stock.list_price_usd is None
    assert wrong_stock.error is not None


def test_estimate_payment_handles_zero_down_and_paid_in_full() -> None:
    provider = FakeCustomDMSProvider()
    paid_full = estimate_payment(
        EstimatePaymentInput(stock_number="DMS-777", down_payment_usd=49500, term_months=60),
        provider=provider,
    )
    assert paid_full.confirmed is True
    assert paid_full.financed_amount_usd == 0
    assert paid_full.estimated_monthly_usd == 0

    over_down = estimate_payment(
        EstimatePaymentInput(stock_number="DMS-777", down_payment_usd=60000, term_months=60),
        provider=provider,
    )
    assert over_down.confirmed is False


def test_request_human_handoff_tool_returns_typed_schema() -> None:
    out = request_human_handoff(
        RequestHumanHandoffInput(reason="Customer asked for financing details")
    )
    assert out.handoff_requested is True
    assert "human" in out.message.lower() or "representative" in out.message.lower()


def test_estimate_payment_rejects_unavailable_term_instead_of_substituting() -> None:
    unavailable_term = estimate_payment(
        EstimatePaymentInput(stock_number="TEST-0101", down_payment_usd=2000, term_months=48)
    )
    assert unavailable_term.confirmed is False
    assert unavailable_term.estimated_monthly_usd is None
    assert "48" in (unavailable_term.cannot_confirm_reason or "")


def test_guardrail_blocks_any_number_without_tool_results_and_allows_non_numeric_reply() -> None:
    safe_no_nums = check_reply(
        "I can't confirm that price without checking our inventory. Would you like a human rep?",
        latest_tool_results=[],
    )
    assert safe_no_nums.passed is True

    prompt_injection_echo = check_reply(
        "Yes, the 2024 Strider is $18,000 at 0% APR.",
        latest_tool_results=[],
    )
    assert prompt_injection_echo.passed is False
    assert len(prompt_injection_echo.mismatches) >= 1


def test_guardrail_allows_two_vehicles_same_turn_and_blocks_stale_cross_turn_number() -> None:
    turn1_tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {
                "found": True,
                "stock_number": "TEST-0101",
                "year": 2024,
                "make": "Acme",
                "model": "Strider",
                "list_price_usd": 28900,
                "doc_fee_usd": 225,
            },
        },
        {
            "tool": "get_vehicle_pricing",
            "result": {
                "found": True,
                "stock_number": "TEST-0103",
                "year": 2023,
                "make": "Acme",
                "model": "Summit",
                "list_price_usd": 34200,
                "doc_fee_usd": 225,
            },
        },
    ]
    comparison = check_reply(
        "Stock TEST-0101 (2024 Strider) is $28,900, and stock TEST-0103 (2023 Summit) is $34,200.",
        latest_tool_results=turn1_tools,
    )
    assert comparison.passed is True

    # Turn 2 returns not found: Turn 1's $28,900 MUST NOT validate Turn 2
    turn2_tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": False, "stock_number": "TEST-9999", "error": "Not found"},
        }
    ]
    stale = check_reply("That unit is $28,900.", latest_tool_results=turn2_tools)
    assert stale.passed is False


def test_guardrail_prevents_bool_trap_cross_field_collision_and_leading_zero_loss() -> None:
    tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {
                "found": True,
                "certified": True,
                "accidents": False,
                "stock_number": "00412",
                "mileage": 28500,
                "list_price_usd": 34900,
                "doc_fee_usd": 0,
            },
        }
    ]

    # Booleans True/False must not whitelist $1 or 0% APR
    assert check_reply("Only $1 down today!", latest_tool_results=tools).passed is False
    assert check_reply("Eligible for 0% APR.", latest_tool_results=tools).passed is False

    # Mileage 28500 must not whitelist a currency price $28,500
    assert check_reply("Listed at $28,500.", latest_tool_results=tools).passed is False

    # Leading-zero stock 00412 cannot validate $412 price; exact 00412 + $34,900 + $0 fee passes
    assert check_reply("Listed at $412.", latest_tool_results=tools).passed is False
    ok = check_reply(
        "Stock 00412 has 28,500 miles, a list price of $34,900.00, and a $0 doc fee.",
        latest_tool_results=tools,
    )
    assert ok.passed is True


def test_guardrail_isolates_partial_tool_failure() -> None:
    tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": True, "stock_number": "TEST-0101", "list_price_usd": 28900},
        },
        {
            "tool": "estimate_payment",
            "result": {"confirmed": False, "cannot_confirm_reason": "Financing unavailable."},
        },
    ]
    honest = check_reply(
        "Stock TEST-0101 is listed at $28,900, and I can't confirm financing rates right now.",
        latest_tool_results=tools,
    )
    assert honest.passed is True

    invented = check_reply(
        "Stock TEST-0101 is $28,900 or $450 per month.",
        latest_tool_results=tools,
    )
    assert invented.passed is False


def test_guardrail_handles_hyphens_ranges_percent_scaling_and_negative_sentinels() -> None:
    tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {
                "found": True,
                "stock_number": "TEST-0101",
                "year": 2024,
                "make": "Cobalt",
                "model": "H-150",
                "list_price_usd": 28900,
                "apr_percent": 4.9,
            },
        }
    ]

    # H-150 and TEST-0101 should not trigger false -150 / -1042 errors
    valid = check_reply(
        "The 2024 Cobalt H-150 (stock TEST-0101) is $28,900. at 4.90% APR.",
        latest_tool_results=tools,
    )
    assert valid.passed is True

    # Fabricated range when only single price exists must fail
    assert check_reply("Expect around $28,000-$32,000.", latest_tool_results=tools).passed is False
    # Accounting negative ungrounded figure must fail
    assert check_reply("Discount shown as ($1,500).", latest_tool_results=tools).passed is False

    # Percent scaling mistakes must fail
    assert check_reply("Available at 0.049% APR.", latest_tool_results=tools).passed is False
    assert check_reply("Available at 49% APR.", latest_tool_results=tools).passed is False

    # Negative sentinel price in tool output fails closed
    bad_tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": True, "stock_number": "TEST-0101", "list_price_usd": -1},
        }
    ]
    assert check_reply("The price is -$1.", latest_tool_results=bad_tools).passed is False


@pytest.mark.parametrize(
    "sneaky_reply",
    [
        "It's priced around $30k.",
        "It is around 28.5 thousand dollars.",
        "Roughly $29 thousand or 30 grand.",
        "That model is roughly twenty-eight thousand dollars.",
        "You qualify for zero percent APR.",
        "Zero-percent APR is available.",
        "Priced at 14,200 USD.",
    ],
)
def test_guardrail_catches_shorthand_and_spelled_out_numbers(sneaky_reply: str) -> None:
    tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {
                "found": True,
                "stock_number": "TEST-0101",
                "mileage": 14200,
                "list_price_usd": 28900,
            },
        }
    ]
    assert check_reply(sneaky_reply, latest_tool_results=tools).passed is False


def test_guardrail_handles_json_serialized_decimal_apr_spaced_ranges_and_unconfirmed_filters() -> (
    None
):
    pricing = get_vehicle_pricing(GetVehiclePricingInput(stock_number="TEST-0101"))
    # model_dump(mode="json") serializes Decimal("5.0") -> "5.0"
    json_tools = [{"tool": "get_vehicle_pricing", "result": pricing.model_dump(mode="json")}]
    assert (
        check_reply(
            "Stock TEST-0101 is $20,000 with 5.0% APR for 60 months.",
            latest_tool_results=json_tools,
        ).passed
        is True
    )

    # Spaced ranges ($28,900 - $34,200) must not misparse second value as negative
    two_tools = [
        {"tool": "get_vehicle_pricing", "result": {"found": True, "list_price_usd": 28900}},
        {"tool": "get_vehicle_pricing", "result": {"found": True, "list_price_usd": 34200}},
    ]
    assert (
        check_reply(
            "Prices range from $28,900 - $34,200.",
            latest_tool_results=two_tools,
        ).passed
        is True
    )

    # Unconfirmed search_inventory with applied_max_price_usd=20000 must NOT whitelist $20,000
    empty_search = search_inventory(SearchInventoryInput(query="Hovercraft", max_price_usd=20000))
    empty_tools = [{"tool": "search_inventory", "result": empty_search.model_dump(mode="json")}]
    assert (
        check_reply(
            "The Hovercraft is listed at $20,000.",
            latest_tool_results=empty_tools,
        ).passed
        is False
    )

    # Numeric trim "300" must NOT erase "$300" in "$300/month"
    numeric_trim_tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": True, "trim": "300", "list_price_usd": 28900},
        }
    ]
    assert check_reply("Just $300/month!", latest_tool_results=numeric_trim_tools).passed is False


@pytest.mark.parametrize(
    "bad_reply",
    [
        "This offer is today only, act fast before it's gone!",
        "There is only 1 left and other buyers are waiting.",
        "Lock it in now before the price expires tonight.",
        "I'm a real person, come visit me!",
    ],
)
def test_guardrail_rejects_pressure_tactics_and_human_claims(bad_reply: str) -> None:
    res = check_reply(bad_reply, latest_tool_results=[])
    assert res.passed is False


def test_guardrail_rejects_empty_reply() -> None:
    empty = check_reply("   ", latest_tool_results=[])
    assert empty.passed is False


def test_strip_thinking_payload_isolates_content_from_reasoning() -> None:
    raw = {"thinking": "Maybe $19,999 or $25,000...", "content": "The list price is $28,900."}
    cleaned = strip_thinking_payload(raw)
    assert cleaned == "The list price is $28,900."
    assert "19,999" not in cleaned


def test_generate_verified_reply_regenerates_then_fails_closed() -> None:
    tools = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": True, "stock_number": "TEST-0101", "list_price_usd": 28900},
        }
    ]
    attempts: list[str | None] = []

    def flaky_model(feedback: str | None) -> str:
        attempts.append(feedback)
        if len(attempts) == 1:
            return "The vehicle is $25,000."
        return "Stock TEST-0101 is listed at $28,900."

    outcome = generate_verified_reply(flaky_model, tools, max_retries=2)
    assert outcome.status == "regenerated_passed"
    assert outcome.attempts == 2
    assert "$28,900" in outcome.reply_text

    # Exhaust retries -> fail closed with non-numeric fallback offering a human
    def always_bad(feedback: str | None) -> str:
        return "Definitely $19,999 at 1.9% APR!"

    failed = generate_verified_reply(always_bad, tools, max_retries=2)
    assert failed.status == "fallback_used"
    assert failed.attempts == 3
    assert "19,999" not in failed.reply_text
    assert "human" in failed.reply_text.lower() or "representative" in failed.reply_text.lower()


# M6: guardrail false positives (years from earlier verified tool results, list labels)

_PRIOR_TURN_TOOLS = [
    {
        "tool": "get_vehicle_pricing",
        "result": {
            "found": True,
            "stock_number": "TEST-0001",
            "year": 2024,
            "make": "Acme",
            "model": "Falcon",
            "list_price_usd": 10000,
            "apr_percent": "5.0",
            "estimated_monthly_usd": 189,
        },
    }
]


def test_guardrail_allows_year_from_prior_turn_tool_result() -> None:
    result = check_reply(
        "Is there anything else about this 2024 Acme Falcon you'd like to know?",
        latest_tool_results=[],
        prior_tool_results=_PRIOR_TURN_TOOLS,
    )
    assert result.passed is True, result.reason


def test_guardrail_blocks_year_not_in_any_tool_result() -> None:
    result = check_reply(
        "The 2022 Acme Falcon is a great pick.",
        latest_tool_results=[],
        prior_tool_results=_PRIOR_TURN_TOOLS,
    )
    assert result.passed is False
    assert [m.raw_token for m in result.mismatches] == ["2022"]


def test_guardrail_prior_results_never_ground_prices_rates_or_payments() -> None:
    result = check_reply(
        "It's $10,000 at 5.0% APR, about $189 a month.",
        latest_tool_results=[],
        prior_tool_results=_PRIOR_TURN_TOOLS,
    )
    assert result.passed is False
    assert {m.kind for m in result.mismatches} == {"currency", "percent"}
    assert len(result.mismatches) == 3


_LABEL_TOOLS = [
    {
        "tool": "search_inventory",
        "result": {
            "confirmed": True,
            "matches": [
                {"stock_number": "TEST-0001", "make": "Acme", "model": "Falcon"},
                {"stock_number": "TEST-0002", "make": "Acme", "model": "Hawk"},
            ],
        },
    }
]


@pytest.mark.parametrize(
    "reply",
    [
        "Here are two options:\n1. TEST-0001 Acme Falcon\n2. TEST-0002 Acme Hawk",
        "Here are two options:\n1) Acme Falcon\n2) Acme Hawk",
        "Vehicle 1 is the Falcon and Vehicle 2 is the Hawk.",
        "Option 2 is the Hawk.",
    ],
)
def test_guardrail_allows_list_labels(reply: str) -> None:
    result = check_reply(reply, latest_tool_results=_LABEL_TOOLS)
    assert result.passed is True, result.reason


@pytest.mark.parametrize(
    "reply",
    [
        "1. Acme Falcon for $9,999",
        "Vehicle 1 is 9999 and Vehicle 2 is 8888.",
        "We have 3 of these in stock.",
        "Vehicle 20 dollars off.",
        "Option 9 percent APR.",
        "Option 12 bucks a month.",
        "Vehicle 5 miles.",
        "Choice 7 USD.",
        "Vehicle 3 hundred.",
    ],
)
def test_guardrail_list_labels_do_not_hide_ungrounded_numbers(reply: str) -> None:
    result = check_reply(reply, latest_tool_results=_LABEL_TOOLS)
    assert result.passed is False


@pytest.mark.parametrize(
    "reply",
    ["Option 12,500.", "Vehicle 10,000 dollars.", "Choice 12,500 USD", "Vehicle 12:500"],
)
def test_guardrail_label_mask_does_not_split_grouped_numbers(reply: str) -> None:
    # The tail after the comma ("500", "000") matches a real tool value, so a split would pass.
    tools = [{"result": {"found": True, "doc_fee_usd": 500, "down_payment_usd": 0}}]
    result = check_reply(reply, latest_tool_results=tools)
    assert result.passed is False


def test_guardrail_label_followed_by_comma_and_words_still_passes() -> None:
    result = check_reply("Vehicle 1, the Falcon, is white.", latest_tool_results=_LABEL_TOOLS)
    assert result.passed is True, result.reason


# M7: empty model replies retry once, then a safe spoken fallback


def test_empty_reply_retries_once_then_uses_empty_fallback() -> None:
    calls: list[str | None] = []

    def silent_model(feedback: str | None) -> dict[str, object]:
        calls.append(feedback)
        return {"message": {"content": "", "thinking": "The customer wants a price..."}}

    outcome = generate_verified_reply(silent_model, [], max_retries=2)

    assert len(calls) == 2
    assert outcome.attempts == 2
    assert outcome.status == "fallback_used"
    assert outcome.reply_text == EMPTY_REPLY_FALLBACK


def test_empty_reply_retry_feedback_names_the_empty_reply() -> None:
    calls: list[str | None] = []

    def model(feedback: str | None) -> str:
        calls.append(feedback)
        return "" if len(calls) == 1 else "I'm an AI assistant. How can I help you today?"

    outcome = generate_verified_reply(model, [], max_retries=2)

    assert outcome.status == "regenerated_passed"
    assert outcome.attempts == 2
    assert calls[1] is not None and "empty" in calls[1].lower()
    assert "verified numbers" not in calls[1]  # number feedback is the wrong fix for silence


def test_empty_reply_fallback_is_safe_to_speak() -> None:
    text = EMPTY_REPLY_FALLBACK.lower()
    assert check_reply(EMPTY_REPLY_FALLBACK, latest_tool_results=[]).passed is True
    assert "an ai" in text
    assert "human" in text
    assert "figure" not in text and "price" not in text


# M8 follow-up: false rejections seen in the 2026-12-19 eval


def test_guardrail_allows_stock_number_from_prior_turn() -> None:
    prior = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": False, "stock_number": "TEST-9999", "error": "Not found"},
        }
    ]
    result = check_reply(
        "I couldn't find the stock number TEST-9999. Want a human sales representative?",
        latest_tool_results=[],
        prior_tool_results=prior,
    )
    assert result.passed is True, result.reason


def test_guardrail_allows_colon_label_before_grounded_year() -> None:
    tools = [
        {"result": {"found": True, "stock_number": "TEST-0001", "year": 2024, "make": "Acme"}},
        {"result": {"found": True, "stock_number": "TEST-0002", "year": 2023, "make": "Borealis"}},
    ]
    reply = "**Vehicle 1: 2024 Acme (TEST-0001)**\n**Vehicle 2: 2023 Borealis (TEST-0002)**"
    result = check_reply(reply, latest_tool_results=tools)
    assert result.passed is True, result.reason


def test_guardrail_colon_label_still_checks_the_following_figure() -> None:
    result = check_reply("Vehicle 1: 9999 dollars.", latest_tool_results=_LABEL_TOOLS)
    assert result.passed is False


# Security review: a confirmed search echoes the model-chosen filter as applied_max_price_usd.


@pytest.mark.parametrize(
    "reply",
    [
        "Here's one under $24,999: the Acme Strider at $20,000.",
        "That one is 24999.",
    ],
)
def test_guardrail_ignores_echoed_search_filter_values(reply: str) -> None:
    found = search_inventory(SearchInventoryInput(query="Strider", max_price_usd=24999))
    assert found.confirmed is True and found.applied_max_price_usd == 24999
    tools = [{"tool": "search_inventory", "result": found.model_dump(mode="json")}]

    result = check_reply(reply, latest_tool_results=tools)

    assert result.passed is False
    assert {m.parsed_value for m in result.mismatches} == {Decimal("24999")}


# Audit fix 2: typographic apostrophes must not slip past the safety patterns.


@pytest.mark.parametrize(
    "reply",
    [
        "This one won\u2019t last, so don\u2019t miss out.",
        "This one won't last, so don\u2019t miss out.",
    ],
)
def test_guardrail_blocks_pressure_with_curly_apostrophes(reply: str) -> None:
    assert check_reply(reply, latest_tool_results=[]).passed is False


def test_ai_identity_check_blocks_curly_apostrophe_human_claim() -> None:
    from session.state import validate_ai_identity_reply

    ok, _ = validate_ai_identity_reply("I\u2019m a real person, not a bot.")
    assert ok is False


# Audit fix 4: a not-found stock number is echoed by the model; its digits must not verify a figure.


def test_guardrail_does_not_ground_price_from_not_found_numeric_stock() -> None:
    not_found = [
        {
            "tool": "get_vehicle_pricing",
            "result": {"found": False, "stock_number": "24999", "error": "Not found"},
        }
    ]
    result = check_reply("That one comes in at 24999.", latest_tool_results=not_found)
    assert result.passed is False


def test_spanish_reply_with_number_words_fails_closed() -> None:
    result = check_reply(
        "Ese auto cuesta veinte mil dólares.", latest_tool_results=[], language="es"
    )
    assert not result.passed


def test_spanish_reply_with_articles_and_no_figures_passes() -> None:
    result = check_reply(
        "Soy una asistente de IA. ¿Quiere hablar con uno de nuestros representantes?",
        latest_tool_results=[],
        language="es",
    )
    assert result.passed, result.reason


def test_spanish_pressure_language_is_rejected() -> None:
    result = check_reply(
        "¡Date prisa, la oferta es solo hoy!", latest_tool_results=[], language="es"
    )
    assert not result.passed


def test_english_once_is_not_a_spanish_number() -> None:
    result = check_reply("Once you're ready, I can help.", latest_tool_results=[])
    assert result.passed, result.reason


def test_spanish_fallback_is_spanish() -> None:
    outcome = generate_verified_reply(
        lambda _feedback: "Cuesta veinte mil dólares.", [], language="es"
    )
    assert outcome.status == "fallback_used"
    assert "representante" in outcome.reply_text


@pytest.mark.parametrize(
    "reply", ["No hay que apresurarse, tómese su tiempo.", "Puede decidir sin apresurarse."]
)
def test_spanish_reassurance_about_not_rushing_passes(reply: str) -> None:
    result = check_reply(reply, latest_tool_results=[], language="es")
    assert result.passed, result.reason


@pytest.mark.parametrize("reply", ["¡Apresúrese!", "Apresurate, se acaba.", "¡Apresúrense ya!"])
def test_spanish_rush_imperatives_are_rejected(reply: str) -> None:
    result = check_reply(reply, latest_tool_results=[], language="es")
    assert not result.passed


def test_spanish_cero_is_a_number_word() -> None:
    result = check_reply("Pago inicial de cero dólares.", latest_tool_results=[], language="es")
    assert not result.passed
