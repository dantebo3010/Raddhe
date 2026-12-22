"""Spanish words for the figures in a reply, so the Spanish voice reads "$25,000" correctly.

Kokoro's Spanish voice reads US-format figures badly ("$25,000" comes out as "dólar veinticinco,
cero cero cero"). The guardrail checks the reply in digits; only the text sent to synthesis is
rewritten here, after the check has passed.
"""

from __future__ import annotations

import re

_UNITS = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro "
    "veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
_TENS = {
    3: "treinta",
    4: "cuarenta",
    5: "cincuenta",
    6: "sesenta",
    7: "setenta",
    8: "ochenta",
    9: "noventa",
}
_HUNDREDS = {
    1: "ciento",
    2: "doscientos",
    3: "trescientos",
    4: "cuatrocientos",
    5: "quinientos",
    6: "seiscientos",
    7: "setecientos",
    8: "ochocientos",
    9: "novecientos",
}
MAX_SPOKEN = 999_999_999


def _apocope(words: str) -> str:
    """'uno' becomes 'un' before a noun or 'mil': 'veintiún mil', 'treinta y un dólares'."""
    if words.endswith("veintiuno"):
        return words[:-9] + "veintiún"
    if words == "uno" or words.endswith(" uno"):
        return words[:-1]
    return words


def _below_thousand(n: int) -> str:
    if n < 30:
        return _UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens] + (f" y {_UNITS[unit]}" if unit else "")
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    return _HUNDREDS[hundreds] + (f" {_below_thousand(rest)}" if rest else "")


def integer_to_spanish(n: int, *, before_noun: bool = False) -> str:
    """Spell 0..999,999,999 in Spanish. before_noun shortens 'uno' to 'un' ('un dólar')."""
    if not 0 <= n <= MAX_SPOKEN:
        raise ValueError(f"{n} is outside 0..{MAX_SPOKEN}")
    if n == 0:
        return "cero"
    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1_000)
    parts: list[str] = []
    if millions:
        parts.append(
            "un millón" if millions == 1 else f"{_apocope(_below_thousand(millions))} millones"
        )
    if thousands:
        parts.append("mil" if thousands == 1 else f"{_apocope(_below_thousand(thousands))} mil")
    if units:
        parts.append(_below_thousand(units))
    words = " ".join(parts)
    return _apocope(words) if before_noun else words


def _decimal_digits(digits: str) -> str:
    """'9' -> 'nueve', '25' -> 'veinticinco', '05' -> 'cero cinco'."""
    if digits.startswith("0"):
        return " ".join(_UNITS[int(d)] for d in digits)
    return integer_to_spanish(int(digits))


def _money(whole: str, cents: str | None) -> str:
    n = int(whole.replace(",", ""))
    if n > MAX_SPOKEN:
        return ""
    noun = "dólar" if n == 1 else "dólares"
    if n % 1_000_000 == 0 and n:
        noun = "de dólares"  # "un millón de dólares"
    spoken = f"{integer_to_spanish(n, before_noun=True)} {noun}"
    if cents and int(cents):
        c = int(cents)
        spoken += f" con {integer_to_spanish(c, before_noun=True)} centavo{'' if c == 1 else 's'}"
    return spoken


_INT = r"\d{1,3}(?:,\d{3})+|\d+"
_FIGURE_RE = re.compile(
    rf"\$(?P<usd>{_INT})(?:\.(?P<usd_cents>\d{{2}}))?(?!\d)(?:\s+d[oó]lares?\b)?"
    rf"|\b(?P<amt>{_INT})(?:\.(?P<amt_cents>\d{{2}}))?\s+d[oó]lares?\b"
    r"|\b(?P<pct>\d+)(?:\.(?P<pct_dec>\d+))?\s?%"
    r"|\b(?P<grouped>\d{1,3}(?:,\d{3})+)(?![\d,]*\d)"
    r"|\b(?P<year>(?:19|20)\d{2})\b(?![.,]\d)",
    re.IGNORECASE,
)


def _speak_figure(match: re.Match[str]) -> str:
    g = match.groupdict()
    if g["usd"] is not None:
        return _money(g["usd"], g["usd_cents"]) or match.group(0)
    if g["amt"] is not None:
        return _money(g["amt"], g["amt_cents"]) or match.group(0)
    if g["pct"] is not None:
        whole = integer_to_spanish(int(g["pct"])) if int(g["pct"]) <= MAX_SPOKEN else g["pct"]
        decimal = f" coma {_decimal_digits(g['pct_dec'])}" if g["pct_dec"] else ""
        return f"{whole}{decimal} por ciento"
    number = int((g["grouped"] or g["year"]).replace(",", ""))
    return integer_to_spanish(number) if number <= MAX_SPOKEN else match.group(0)


def spell_figures(text: str) -> str:
    """Rewrite prices, percentages, grouped integers and model years in text as Spanish words."""
    return _FIGURE_RE.sub(_speak_figure, text)
