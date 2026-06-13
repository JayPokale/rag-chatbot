"""Query understanding: normalize, expand GST abbreviations, extract entities."""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

# Common GST jargon -> expansion (helps both lexical + dense retrieval).
ABBREV = {
    # Core taxes
    "itc": "input tax credit",
    "rcm": "reverse charge mechanism",
    "isd": "input service distributor",
    "hsn": "harmonized system of nomenclature",
    "sac": "service accounting code",
    "gstr": "gst return",
    "tcs": "tax collected at source",
    "tds": "tax deducted at source",
    "cgst": "central goods and services tax",
    "sgst": "state goods and services tax",
    "igst": "integrated goods and services tax",
    "utgst": "union territory goods and services tax",
    "eway": "electronic way bill",
    "e-way": "electronic way bill",
    # Extended GST jargon (6.P)
    "gta": "goods transport agency",
    "cn": "credit note",
    "dn": "debit note",
    "b2b": "business to business",
    "b2c": "business to consumer",
    "pos": "place of supply",
    "fcm": "forward charge mechanism",
    "qrmp": "quarterly return monthly payment",
    "lut": "letter of undertaking",
    "sez": "special economic zone",
    "cmp": "composition scheme",
    "arn": "acknowledgement reference number",
    "asmt": "assessment",
    "adj": "adjudicating authority",
    "drc": "demand and recovery",
    "pmt": "payment",
    "reg": "registration",
    "iff": "invoice furnishing facility",
    "nri": "non-resident individual",
    "poc": "point of consumption",
    "evc": "electronic verification code",
    "otp": "one time password",
    "aadhar": "aadhaar",
}

# Multi-token forms that the word-boundary regex won't catch alone (6.P).
# Matched before the single-word pass; order matters (longer first).
_MULTI_TOKEN_ABBREV: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bGSTR[-\s]9C\b", re.I), "GSTR-9C (annual audit reconciliation statement)"),
    (re.compile(r"\bGSTR[-\s]9\b", re.I), "GSTR-9 (annual return)"),
    (re.compile(r"\bGSTR[-\s]3B\b", re.I), "GSTR-3B (monthly self-assessed return)"),
    (re.compile(r"\bGSTR[-\s]2B\b", re.I), "GSTR-2B (auto-drafted ITC statement)"),
    (re.compile(r"\bGSTR[-\s]2A\b", re.I), "GSTR-2A (auto-drafted purchase details)"),
    (re.compile(r"\bGSTR[-\s]1\b", re.I), "GSTR-1 (outward supplies return)"),
    (re.compile(r"\bCMP[-\s]08\b", re.I), "CMP-08 (composition scheme quarterly statement)"),
    (re.compile(r"\be[-\s]way\s+bill\b", re.I), "e-way bill (electronic waybill for goods transport)"),
    (re.compile(r"\bDRC[-\s]03\b", re.I), "DRC-03 (voluntary tax payment form)"),
]

_HSN = re.compile(r"\bHSN\s*[:\-]?\s*(\d{2,8})\b", re.I)
_SECTION = re.compile(r"\b(?:section|sec\.?|u/s)\s*(\d+[A-Z]?(?:\([0-9a-z]+\))*)", re.I)
_RULE = re.compile(r"\brule\s*(\d+[A-Z]?)", re.I)
_NOTIF = re.compile(r"\b(\d{1,3}/\d{4})(?:-[A-Za-z ]+)?\b")
_AS_OF = re.compile(r"\b(?:as of|as on|in|for|during)\s+([A-Za-z]+\s*\d{4}|\d{4})\b", re.I)


class QueryAnalysis(BaseModel):
    raw: str
    normalized: str
    hsn_codes: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    notifications: list[str] = Field(default_factory=list)
    as_of: Optional[date] = None
    multi_hop: bool = False


def _normalize(text: str) -> str:
    """Public alias for _expand — used by grader for CRAG acronym rewrite."""
    return _expand(text)


def _expand(text: str) -> str:
    # Multi-token pass first (GSTR-3B, CMP-08, etc.) — preserves original + appends expansion.
    for pat, expansion in _MULTI_TOKEN_ABBREV:
        def _mt_repl(m: re.Match, exp: str = expansion) -> str:
            orig = m.group(0)
            # avoid double-expanding: if expansion already appears in context, skip
            if exp.split("(")[0].strip().lower() in orig.lower():
                return orig
            return f"{orig} ({exp})" if exp not in orig else orig
        text = pat.sub(_mt_repl, text)

    def repl(m: re.Match) -> str:
        w = m.group(0)
        exp = ABBREV.get(w.lower())
        return f"{w} ({exp})" if exp else w

    return re.sub(r"\b[A-Za-z\-]+\b", repl, text)


# Range / comparison / change cues. When present, the query asks how the law
# CHANGED over time, not its state at one date — so pinning a single as-of date
# wrongly narrows the bitemporal filter. Answer as current (no as-of) instead.
_RANGE_CUE = re.compile(
    r"\b(chang(?:e|ed|es|ing)|since|up\s*to|upto|till|until\s+now|to\s+date|"
    r"history|evolution|amend(?:ed|ment|ments)?|over\s+the\s+years|between|"
    r"compared|comparison|versus|vs\.?|so\s+far|and\s+now)\b",
    re.I,
)


def _parse_as_of(text: str) -> Optional[date]:
    if _RANGE_CUE.search(text):
        return None  # "rates in 2017 and what changed since" -> range, not point-in-time
    m = _AS_OF.search(text)
    if not m:
        return None
    token = m.group(1).strip()
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
        "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    }
    mm = re.match(r"([A-Za-z]+)\s*(\d{4})", token)
    if mm and mm.group(1).lower() in months:
        return date(int(mm.group(2)), months[mm.group(1).lower()], 1)
    if re.fullmatch(r"\d{4}", token):
        return date(int(token), 1, 1)
    return None


def understand(query: str) -> QueryAnalysis:
    normalized = _expand(query.strip())
    sections = [m.group(1) for m in _SECTION.finditer(query)]
    rules = [m.group(1) for m in _RULE.finditer(query)]
    notifs = [m.group(1) for m in _NOTIF.finditer(query)]
    hsn = [m.group(1) for m in _HSN.finditer(query)]
    # multi-hop heuristic: conjunctions + conditions => likely needs graph expansion
    multi = bool(
        re.search(r"\b(if|when|used for|provided|except|unless|and also|but)\b", query, re.I)
        and (sections or "itc" in query.lower() or "credit" in query.lower())
    )
    return QueryAnalysis(
        raw=query,
        normalized=normalized,
        hsn_codes=hsn,
        sections=sections,
        rules=rules,
        notifications=notifs,
        as_of=_parse_as_of(query),
        multi_hop=multi,
    )
