"""Computation route: detect a GST calculation request and answer it deterministically.

Conservative by design — only answers when it can extract the operands with confidence;
otherwise returns None so the pipeline falls back to retrieval (never guesses tax math).
Covers interest u/s 50 and late fee u/s 47, the two common numeric asks. Rule 42 reversal
needs three operands rarely all present in free text, so it stays engine-only.
"""
from __future__ import annotations

import re
from typing import Optional

from ..logging_utils import get_logger
from ..schema import Answer
from .engine import interest_section_50, late_fee_section_47

log = get_logger("compute")

_INTEREST = re.compile(r"\binterest\b", re.I)
_LATEFEE = re.compile(r"\blate[\s-]?fee\b", re.I)
_NIL = re.compile(r"\bnil\b", re.I)

# A money amount: optional ₹/Rs/INR, digits with Indian commas, optional unit multiplier.
_MONEY = re.compile(
    r"(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakhs?|crores?|k|thousand)?",
    re.I,
)
_DAYS = re.compile(r"([0-9][0-9,]*)\s*days?\b", re.I)
_MULT = {"lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7,
         "k": 1e3, "thousand": 1e3}


def _to_float(num: str, unit: Optional[str]) -> float:
    return float(num.replace(",", "")) * _MULT.get((unit or "").lower(), 1.0)


def _extract_days(q: str) -> Optional[int]:
    m = _DAYS.search(q)
    return int(m.group(1).replace(",", "")) if m else None


def _extract_amount(q: str) -> Optional[float]:
    """First money-looking amount that is NOT the '<n> days' token."""
    days_span = None
    dm = _DAYS.search(q)
    if dm:
        days_span = dm.span(1)
    for m in _MONEY.finditer(q):
        if days_span and m.span(1) == days_span:
            continue
        val = _to_float(m.group(1), m.group(2))
        if val > 0:
            return val
    return None


def looks_computational(qa) -> bool:
    """A numeric calc request: an interest/late-fee ask that carries a day count."""
    q = qa.raw
    return bool((_INTEREST.search(q) or _LATEFEE.search(q)) and _DAYS.search(q))


def answer_computation(qa) -> Optional[Answer]:
    """Deterministic interest/late-fee answer, or None when operands are missing
    (caller then falls back to retrieval). Never raises."""
    q = qa.raw
    try:
        days = _extract_days(q)
        if days is None:
            return None

        if _LATEFEE.search(q) and not _INTEREST.search(q):
            res = late_fee_section_47(days, nil=bool(_NIL.search(q)))
        elif _INTEREST.search(q):
            tax = _extract_amount(q)
            if tax is None:
                return None  # need a principal to compute interest -> defer to retrieval
            res = interest_section_50(tax, days)
        else:
            return None

        text = (
            f"{res.amount:,.2f} (computed).\n\n"
            f"{res.formula}\n\n"
            f"Basis: {res.citation}.\n"
            "Verify the applicable rate/per-day amount and period against the cited "
            "provision and the relevant notification for your facts."
        )
        return Answer(
            query=qa.raw, route="computation", text=text,
            confidence=0.9, abstained=False,
            as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        )
    except Exception as e:  # never break the pipeline on a calc parse error
        log.warning("computation route error (%s); deferring to retrieval", e)
        return None
