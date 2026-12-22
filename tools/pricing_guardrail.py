"""Pricing and numeric grounding guardrail for assistant replies."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from session.state import validate_ai_identity_reply

_CURRENCY_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "list_price_usd",
        "list_price",
        "price",
        "doc_fee_usd",
        "doc_fee",
        "down_payment_usd",
        "financed_amount_usd",
        "estimated_monthly_usd",
        "monthly_payment",
        "rebate_usd",
        "rebate",
        "otd_price",
    }
)

# Request values a tool echoes back (model-chosen); they must never ground a figure.
_ECHOED_INPUT_FIELD_NAMES: frozenset[str] = frozenset(
    {"applied_max_price_usd", "max_price_usd", "min_price_usd"}
)

_PERCENT_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "apr_percent",
        "apr",
        "interest_rate",
        "rate_percent",
    }
)

_NUMERIC_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "year",
        "mileage",
        "count",
        "term_months",
        "apr_term_months",
        "min_seats",
    }
)

_NON_NEGATIVE_SENTINEL_FIELDS: frozenset[str] = (
    (_CURRENCY_FIELD_NAMES - frozenset({"rebate_usd", "rebate"}))
    | _PERCENT_FIELD_NAMES
    | _NUMERIC_FIELD_NAMES
)

_IDENTIFIER_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "stock_number",
        "vehicle_id",
        "make",
        "model",
        "trim",
        "dealer_phone",
    }
)

_PRESSURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btoday only\b", re.IGNORECASE),
    re.compile(r"\bexpires? (?:tonight|today|soon|in \d+)\b", re.IGNORECASE),
    re.compile(r"\bact (?:fast|now)\b", re.IGNORECASE),
    re.compile(r"\bwon'?t last\b", re.IGNORECASE),
    re.compile(r"\bonly \d+ left\b", re.IGNORECASE),
    re.compile(r"\blast one\b", re.IGNORECASE),
    re.compile(r"\bother buyers\b", re.IGNORECASE),
    re.compile(r"\block it in now\b", re.IGNORECASE),
    re.compile(r"\bbefore the price goes up\b", re.IGNORECASE),
    re.compile(r"\blimited time\b", re.IGNORECASE),
    re.compile(r"\bhurry\b", re.IGNORECASE),
    re.compile(r"\bselling fast\b", re.IGNORECASE),
    re.compile(r"\bdon'?t miss out\b", re.IGNORECASE),
    # Spanish (Rule 6): "solo hoy", "date prisa", "tiempo limitado", "últimas unidades"...
    re.compile(r"\bs[oó]lo (?:por )?hoy\b", re.IGNORECASE),
    re.compile(r"\b(?:date|dese|d[eé]se) prisa\b", re.IGNORECASE),
    # Imperatives only: "no hay que apresurarse" is reassurance, not pressure.
    re.compile(r"\bapres[uú]r(?:ese|ate|ense)\b", re.IGNORECASE),
    re.compile(r"\btiempo limitado\b", re.IGNORECASE),
    re.compile(r"\b[uú]ltim[oa]s? (?:unidad|disponible)", re.IGNORECASE),
    re.compile(r"\bse (?:est[aá]n? )?vend(?:e|en|iendo) r[aá]pido\b", re.IGNORECASE),
    re.compile(r"\bno (?:te|se) (?:lo|la) pierda", re.IGNORECASE),
    re.compile(r"\botros compradores\b", re.IGNORECASE),
)

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "grand": 1000,
    "million": 1_000_000,
}

_ALL_NUM_WORDS = "|".join(sorted([*_UNITS, *_TENS, *_SCALES], key=len, reverse=True))
_WORD_NUM_RE = re.compile(
    rf"\b(?P<phrase>(?:(?:{_ALL_NUM_WORDS})(?:[\s-]+(?:and\s+)?(?:{_ALL_NUM_WORDS}))*))"
    rf"(?:[\s-]+(?P<unit>percent|dollars?|bucks|miles?|apr))?\b",
    re.IGNORECASE,
)

_SHORTHAND_MULTIPLIER_RE = re.compile(
    r"(?P<curr>\$)?\b(?P<num>\d+(?:\.\d+)?)\s*(?P<scale>k|thousand|grand)\b"
    r"(?:\s+(?P<curr_word>dollars?|bucks|usd))?",
    re.IGNORECASE,
)

_ACCOUNTING_NEG_RE = re.compile(r"\(\s*\$(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\)")

_MULTI_DOT_RE = re.compile(r"\b\d+(?:\.\d+){2,}\b")
_BAD_COMMA_RE = re.compile(r"\b\d{1,3}(?:,\d{1,2}|,\d{4,})\b")

_NUMBER_TOKEN_RE = re.compile(
    r"(?P<neg>(?<![\w.,])-(?=\$?\d))?(?P<curr>\$)?(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:(?P<pct>\s*%)|(?:\s+(?P<usd>USD\b)))?",
)

# List markers ("1." / "2)" at line start) and labels ("Vehicle 2"). A label is masked only
# when followed by punctuation, end of line, or a filler word: allow-list so unit words fail closed.
_LIST_LABEL_RE = re.compile(
    r"(?m)^[ \t]*\d{1,2}[.)](?=\s)"
    r"|\b(?:vehicle|option|choice)\s+\d{1,2}"
    r"(?=[ \t]*(?:[,.;)!?](?!\s*\d)|:(?!\d)|$)|\s+(?:is|are|has|was|the|a|an|and|or|in|with)\b)",
    re.IGNORECASE,
)

# Spanish replies must write figures as digits: number words would slip past the figure check.
# "un", "una" and "uno" are left out: they are mostly articles and pronouns, never figures alone.
_ES_NUMBER_WORD_RE = re.compile(
    r"\b(?:cero|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince"
    r"|diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|veinti\w+|treinta|cuarenta"
    r"|cincuenta|sesenta|setenta|ochenta|noventa|cien|ciento|\w+cient[oa]s|quinient[oa]s"
    r"|mil|mill[oó]n|millones)\b",
    re.IGNORECASE,
)

EMPTY_REPLY_FALLBACK = (
    "Sorry, I didn't get that out. I'm an AI assistant. Could you say that again, "
    "or would you like me to connect you with a human sales representative?"
)

SAFE_FALLBACK_REPLY = (
    "I can't confirm those exact figures from our verified inventory records right now. "
    "Would you like me to connect you with a human sales representative who can help?"
)

EMPTY_REPLY_FALLBACK_ES = (
    "Perdón, no pude responder. Soy una asistente de inteligencia artificial. ¿Puede repetirlo, "
    "o prefiere que lo comunique con un representante de ventas humano?"
)

SAFE_FALLBACK_REPLY_ES = (
    "No puedo confirmar esas cifras exactas en nuestro inventario verificado en este momento. "
    "¿Quiere que lo comunique con un representante de ventas humano que pueda ayudarle?"
)


@dataclass(frozen=True)
class ToolNumericFacts:
    """Typed numeric and identifier facts extracted from active-turn tool outputs."""

    currency_values: frozenset[Decimal]
    percent_values: frozenset[Decimal]
    generic_values: frozenset[Decimal]
    alpha_identifiers: frozenset[str]
    numeric_identifiers: frozenset[str]
    has_invalid_negative_sentinel: bool = False


@dataclass(frozen=True)
class NumberMismatch:
    """Single ungrounded token found in an assistant reply."""

    raw_token: str
    kind: Literal["currency", "percent", "generic", "policy"]
    parsed_value: Decimal | None = None


@dataclass(frozen=True)
class GuardrailCheckResult:
    """Outcome of checking a candidate reply against active-turn tool results."""

    passed: bool
    mismatches: tuple[NumberMismatch, ...]
    reason: str | None = None


@dataclass(frozen=True)
class VerifiedReplyOutcome:
    """Final reply produced by the verify-and-regenerate loop."""

    reply_text: str
    status: Literal["passed", "regenerated_passed", "fallback_used"]
    attempts: int
    checks: tuple[GuardrailCheckResult, ...]


def strip_thinking_payload(raw_response: str | Mapping[str, Any]) -> str:
    """Extract user-facing content and strip any model reasoning/thinking trace."""
    if isinstance(raw_response, str):
        return raw_response.strip()
    message = raw_response.get("message")
    if isinstance(message, Mapping):
        return str(message.get("content") or "").strip()
    return str(raw_response.get("content") or "").strip()


def _parse_word_phrase(phrase: str) -> Decimal | None:
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t and t != "and"]
    if not tokens:
        return None

    total = 0
    current = 0
    for tok in tokens:
        if tok in _UNITS:
            current += _UNITS[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in {"thousand", "grand", "million"}:
            total += (current or 1) * _SCALES[tok]
            current = 0
        else:
            return None

    return Decimal(total + current)


def _is_unconfirmed_tool_payload(payload: Mapping[str, Any]) -> bool:
    if payload.get("confirmed") is False or payload.get("found") is False:
        return True
    return False


def extract_tool_facts(latest_tool_results: Sequence[Mapping[str, Any]]) -> ToolNumericFacts:
    """Extract field-scoped numeric facts and identifiers from confirmed active-turn tools."""
    currency: set[Decimal] = set()
    percent: set[Decimal] = set()
    generic: set[Decimal] = set()
    alpha_identifiers: set[str] = set()
    numeric_identifiers: set[str] = set()
    invalid_sentinel = False

    def record_numeric(raw_val: int | float | Decimal | str, lower_key: str) -> None:
        nonlocal invalid_sentinel
        try:
            dec = Decimal(str(raw_val).strip())
        except InvalidOperation:
            return
        if not dec.is_finite():
            invalid_sentinel = True
            return
        dec = dec.normalize()
        if dec < 0:
            if lower_key in _NON_NEGATIVE_SENTINEL_FIELDS:
                invalid_sentinel = True
                return
            if lower_key in _CURRENCY_FIELD_NAMES:
                currency.add(dec)
                generic.add(dec)
            return
        if lower_key in _CURRENCY_FIELD_NAMES:
            currency.add(dec)
            generic.add(dec)
        elif lower_key in _PERCENT_FIELD_NAMES:
            percent.add(dec)
            generic.add(dec)
        else:
            generic.add(dec)

    def walk(node: Any, key_name: str = "") -> None:
        if isinstance(node, bool) or node is None:
            return

        lower_key = key_name.lower()
        if lower_key in _ECHOED_INPUT_FIELD_NAMES:
            return
        if isinstance(node, (int, float, Decimal)):
            record_numeric(node, lower_key)
            return

        if isinstance(node, str):
            text = node.strip()
            if lower_key in _IDENTIFIER_FIELD_NAMES and text:
                if any(ch.isalpha() for ch in text):
                    alpha_identifiers.add(text)
                else:
                    numeric_identifiers.add(text)
                return
            if text and (
                lower_key in _CURRENCY_FIELD_NAMES
                or lower_key in _PERCENT_FIELD_NAMES
                or lower_key in _NUMERIC_FIELD_NAMES
            ):
                record_numeric(text, lower_key)
            return

        if isinstance(node, Mapping):
            if _is_unconfirmed_tool_payload(node):
                # Still permit exact identifier echoing for "Stock TEST-9999 not found"
                # Letter-containing stock numbers only: an all-digit echo could be read as a price.
                for k in ("stock_number", "vehicle_id"):
                    val = node.get(k)
                    if isinstance(val, str) and any(ch.isalpha() for ch in val):
                        alpha_identifiers.add(val.strip())
                return
            for k, v in node.items():
                walk(v, str(k))
            return

        if isinstance(node, (list, tuple, set)):
            for item in node:
                walk(item, key_name)

    for entry in latest_tool_results:
        payload = entry.get("result") if "result" in entry else entry
        walk(payload)

    return ToolNumericFacts(
        currency_values=frozenset(currency),
        percent_values=frozenset(percent),
        generic_values=frozenset(generic),
        alpha_identifiers=frozenset(alpha_identifiers),
        numeric_identifiers=frozenset(numeric_identifiers),
        has_invalid_negative_sentinel=invalid_sentinel,
    )


def _verified_years(tool_results: Sequence[Mapping[str, Any]]) -> frozenset[Decimal]:
    """Collect `year` values from confirmed tool payloads; nothing else carries across turns."""
    years: set[Decimal] = set()

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if _is_unconfirmed_tool_payload(node):
                return
            for k, v in node.items():
                if str(k).lower() == "year" and isinstance(v, int) and not isinstance(v, bool):
                    years.add(Decimal(v))
                else:
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    for entry in tool_results:
        walk(entry.get("result") if "result" in entry else entry)
    return frozenset(years)


def _mask_alpha_identifiers(text: str, identifiers: frozenset[str]) -> str:
    masked = text
    for ident in sorted(identifiers, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(ident)}(?!\w)", re.IGNORECASE)
        masked = pattern.sub(" ", masked)
    return masked


def check_reply(
    reply_text: str,
    *,
    latest_tool_results: Sequence[Mapping[str, Any]],
    prior_tool_results: Sequence[Mapping[str, Any]] = (),
    language: str = "en",
) -> GuardrailCheckResult:
    """Verify reply against active-turn tool outputs, Rule 3 identity, and Rule 6 pressure rules.

    prior_tool_results (earlier turns) can ground plain model years and identifiers such as
    stock numbers, never prices, rates or other figures.
    """
    if not reply_text.strip():
        return GuardrailCheckResult(
            passed=False,
            mismatches=(NumberMismatch(raw_token="empty_reply", kind="policy"),),
            reason="Reply cannot be empty.",
        )

    mismatches: list[NumberMismatch] = []

    ai_ok, ai_reason = validate_ai_identity_reply(reply_text)
    if not ai_ok:
        mismatches.append(NumberMismatch(raw_token=ai_reason or "human_claim", kind="policy"))

    straight = reply_text.replace("\u2019", "'")  # typographic apostrophes defeat the patterns
    for pattern in _PRESSURE_PATTERNS:
        match = pattern.search(straight)
        if match:
            mismatches.append(NumberMismatch(raw_token=match.group(0), kind="policy"))

    if language == "es" and (word := _ES_NUMBER_WORD_RE.search(reply_text)):
        mismatches.append(NumberMismatch(raw_token=word.group(0), kind="policy"))

    facts = extract_tool_facts(latest_tool_results)
    if facts.has_invalid_negative_sentinel:
        return GuardrailCheckResult(
            passed=False,
            mismatches=(NumberMismatch(raw_token="invalid_negative_tool_value", kind="policy"),),
            reason="Tool output contained an invalid negative or non-finite figure.",
        )

    prior_years = _verified_years(prior_tool_results)
    prior_facts = extract_tool_facts(prior_tool_results)
    numeric_identifiers = facts.numeric_identifiers | prior_facts.numeric_identifiers
    cleaned = _mask_alpha_identifiers(
        reply_text, facts.alpha_identifiers | prior_facts.alpha_identifiers
    )
    cleaned = _LIST_LABEL_RE.sub(" ", cleaned)

    for bad_pattern in (_MULTI_DOT_RE, _BAD_COMMA_RE):
        for match in bad_pattern.finditer(cleaned):
            mismatches.append(NumberMismatch(raw_token=match.group(0), kind="generic"))

    # 1. Check shorthand & mixed phrases ("$30k", "28.5 thousand", "30 grand")
    def replace_shorthand(match: re.Match[str]) -> str:
        raw = match.group(0)
        is_currency = bool(match.group("curr") or match.group("curr_word"))
        scale = _SCALES.get(match.group("scale").lower(), 1000)
        val = (Decimal(match.group("num")) * Decimal(scale)).normalize()
        if is_currency or match.group("scale").lower() == "grand":
            if val not in facts.currency_values:
                mismatches.append(NumberMismatch(raw_token=raw, kind="currency", parsed_value=val))
        else:
            if val not in facts.generic_values:
                mismatches.append(NumberMismatch(raw_token=raw, kind="generic", parsed_value=val))
        return " "

    cleaned = _SHORTHAND_MULTIPLIER_RE.sub(replace_shorthand, cleaned)

    # 2. Check spelled-out numeric phrases ("twenty-eight thousand dollars", "zero-percent")
    for match in _WORD_NUM_RE.finditer(cleaned):
        phrase = match.group("phrase")
        unit = (match.group("unit") or "").lower()
        tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t and t != "and"]
        has_magnitude = any(t in _SCALES for t in tokens)
        if not has_magnitude and not unit:
            continue
        parsed = _parse_word_phrase(phrase)
        if parsed is None:
            continue
        raw = match.group(0)
        if unit in {"percent", "apr"}:
            if parsed not in facts.percent_values:
                mismatches.append(
                    NumberMismatch(raw_token=raw, kind="percent", parsed_value=parsed)
                )
        elif unit in {"dollar", "dollars", "bucks"} or "grand" in tokens:
            if parsed not in facts.currency_values:
                mismatches.append(
                    NumberMismatch(raw_token=raw, kind="currency", parsed_value=parsed)
                )
        else:
            if parsed not in facts.generic_values:
                mismatches.append(
                    NumberMismatch(raw_token=raw, kind="generic", parsed_value=parsed)
                )

    # 3. Check accounting parenthetical negatives e.g. "($1,500)"
    def replace_accounting(match: re.Match[str]) -> str:
        raw = match.group(0)
        val = (-Decimal(match.group("num").replace(",", ""))).normalize()
        if val not in facts.currency_values:
            mismatches.append(NumberMismatch(raw_token=raw, kind="currency", parsed_value=val))
        return " "

    cleaned = _ACCOUNTING_NEG_RE.sub(replace_accounting, cleaned)

    # 4. Check numeric literals ($28,900, 4.90%, 14,200 USD, -$1, 00412)
    for match in _NUMBER_TOKEN_RE.finditer(cleaned):
        raw = match.group(0)
        num_str = match.group("num").replace(",", "")
        try:
            val = Decimal(num_str)
        except InvalidOperation:
            continue
        if match.group("neg"):
            val = -val
        val = val.normalize()

        is_currency = bool(match.group("curr") or match.group("usd"))
        is_percent = bool(match.group("pct"))
        if is_percent:
            if val not in facts.percent_values:
                mismatches.append(NumberMismatch(raw_token=raw, kind="percent", parsed_value=val))
        elif is_currency:
            if val not in facts.currency_values:
                mismatches.append(NumberMismatch(raw_token=raw, kind="currency", parsed_value=val))
        else:
            if not match.group("neg") and match.group("num") in numeric_identifiers:
                continue
            if not match.group("neg") and val in prior_years:
                continue
            if val not in facts.generic_values:
                mismatches.append(NumberMismatch(raw_token=raw, kind="generic", parsed_value=val))

    if mismatches:
        tokens_str = ", ".join(m.raw_token for m in mismatches)
        return GuardrailCheckResult(
            passed=False,
            mismatches=tuple(mismatches),
            reason=f"Reply failed grounding/policy check: {tokens_str}",
        )
    return GuardrailCheckResult(passed=True, mismatches=())


def generate_verified_reply(
    generate_fn: Callable[[str | None], str | Mapping[str, Any]],
    latest_tool_results: Sequence[Mapping[str, Any]],
    *,
    max_retries: int = 2,
    fallback_text: str | None = None,
    prior_tool_results: Sequence[Mapping[str, Any]] = (),
    language: str = "en",
) -> VerifiedReplyOutcome:
    """Run candidate generation and regenerate up to max_retries on mismatch; fail closed."""
    spanish = language == "es"
    if fallback_text is None:
        fallback_text = SAFE_FALLBACK_REPLY_ES if spanish else SAFE_FALLBACK_REPLY
    checks: list[GuardrailCheckResult] = []
    feedback: str | None = None
    empty_replies = 0

    for attempt in range(1, max_retries + 2):
        raw = generate_fn(feedback)
        text = strip_thinking_payload(raw)
        if not text:
            empty_replies += 1
            checks.append(
                GuardrailCheckResult(
                    passed=False,
                    mismatches=(NumberMismatch(raw_token="empty_reply", kind="policy"),),
                    reason="Reply cannot be empty.",
                )
            )
            if empty_replies >= 2:  # retry an empty reply once, then stop
                return VerifiedReplyOutcome(
                    reply_text=EMPTY_REPLY_FALLBACK_ES if spanish else EMPTY_REPLY_FALLBACK,
                    status="fallback_used",
                    attempts=attempt,
                    checks=tuple(checks),
                )
            feedback = "Previous reply was empty. Reply to the customer in plain text."
            continue
        result = check_reply(
            text,
            latest_tool_results=latest_tool_results,
            prior_tool_results=prior_tool_results,
            language=language,
        )
        checks.append(result)
        if result.passed:
            status: Literal["passed", "regenerated_passed"] = (
                "passed" if attempt == 1 else "regenerated_passed"
            )
            return VerifiedReplyOutcome(
                reply_text=text,
                status=status,
                attempts=attempt,
                checks=tuple(checks),
            )
        feedback = (
            f"Previous reply rejected ({result.reason}). "
            "Use ONLY verified numbers from the latest tool results, or state you cannot confirm."
            + (" Reply in Spanish and write every number as digits." if spanish else "")
        )

    return VerifiedReplyOutcome(
        reply_text=fallback_text,
        status="fallback_used",
        attempts=max_retries + 1,
        checks=tuple(checks),
    )
