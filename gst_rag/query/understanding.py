"""Query understanding: normalize, expand GST abbreviations, extract entities."""
from __future__ import annotations

import re
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

# Common GST jargon -> expansion (helps both lexical + dense retrieval).
ABBREV = {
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
}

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


def _expand(text: str) -> str:
    def repl(m: re.Match) -> str:
        w = m.group(0)
        exp = ABBREV.get(w.lower())
        return f"{w} ({exp})" if exp else w

    return re.sub(r"\b[A-Za-z\-]+\b", repl, text)


def _parse_as_of(text: str) -> Optional[date]:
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
