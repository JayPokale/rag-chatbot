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
# `[-\s]*0*` tolerates the separator in ANY shape — space, hyphen, both, or none — AND a
# leading zero, so a user's "GSTR 01" / "GSTR -1" / "GSTR-09" / "GSTR01" / "DRC 01" all
# map to the corpus spelling "GSTR-1" / "GSTR-9" / "DRC-01". (Was `[-\s]` = exactly one
# separator char: the tester input "GSTR -1" — space THEN hyphen — slipped through and
# abstained while "GSTR-1" answered. 2026-07-10.) The canonical hyphenated token inside
# the gloss is what the sparse + dense search then matches against the corpus (this was
# the #1 cause of "form is in the corpus but the bot abstained").
_MULTI_TOKEN_ABBREV: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bGSTR[-\s]*0*9C\b", re.I), "GSTR-9C (annual audit reconciliation statement)"),
    (re.compile(r"\bGSTR[-\s]*0*9\b", re.I), "GSTR-9 (annual return)"),
    (re.compile(r"\bGSTR[-\s]*0*3B\b", re.I), "GSTR-3B (monthly self-assessed summary return)"),
    (re.compile(r"\bGSTR[-\s]*0*2B\b", re.I), "GSTR-2B (auto-drafted ITC statement)"),
    (re.compile(r"\bGSTR[-\s]*0*2A\b", re.I), "GSTR-2A (auto-drafted purchase details)"),
    (re.compile(r"\bGSTR[-\s]*0*1\b", re.I), "GSTR-1 (outward supplies return)"),
    (re.compile(r"\bCMP[-\s]*0*8\b", re.I), "CMP-08 (composition scheme quarterly statement)"),
    (re.compile(r"\be[-\s]way\s+bill\b", re.I), "e-way bill (electronic waybill for goods transport)"),
    (re.compile(r"\bDRC[-\s]*0*1\b", re.I), "DRC-01 (summary of show cause notice of demand)"),
    (re.compile(r"\bDRC[-\s]*0*3\b", re.I), "DRC-03 (voluntary tax payment form)"),
    (re.compile(r"\bDRC[-\s]*0*7\b", re.I), "DRC-07 (summary of demand order)"),
    (re.compile(r"\bREG[-\s]*0*1\b", re.I), "REG-01 (registration application)"),
    (re.compile(r"\bREG[-\s]*0*3\b", re.I), "REG-03 (notice seeking clarification on registration)"),
    (re.compile(r"\bPMT[-\s]*0*6\b", re.I), "PMT-06 (electronic cash-ledger payment challan)"),
    (re.compile(r"\bITC[-\s]*0*4\b", re.I), "ITC-04 (job work goods movement statement)"),
]

# "u/s 74" / "u/s74" -> the search text needs the corpus spelling "section 74"; the bare
# "u/s" token alone matches nothing. Appends "(section N)" (slash required, so the word
# "us" can't trip it). Subsection refs like "u/s 9(5)" are preserved.
_US_SECTION = re.compile(r"\bu/s\.?\s*(\d+[A-Za-z]?(?:\([0-9a-z]+\))*)", re.I)

_HSN = re.compile(r"\bHSN\s*[:\-]?\s*(\d{2,8})\b", re.I)
# Typo-tolerant "section" word (fix A): canonical + the common misspellings that
# otherwise defeat the anchor ("secton", "sectoin", "seciton", "sectin"). High-precision:
# "sec" must be followed by a LISTED suffix then a number (or a bare number), so
# "second 3" / "sector 9" / "secure 5" can't false-trigger (their middle letters aren't a
# listed suffix and aren't a digit). Always anchored to a following section number.
_SECW = r"(?:u/s\.?|sec(?:tions?|toins?|itons?|tons?|tins?)?\.?)"
_SECTION = re.compile(rf"\b{_SECW}\s*(\d+[A-Z]?(?:\([0-9a-z]+\))*)", re.I)
_RULE = re.compile(r"\brule\s*(\d+[A-Z]?)", re.I)

# Concept -> governing provision. A user who asks the LEGAL QUESTION without citing the
# section ("ineligible ITC", "definition of supply") still needs the governing provision
# anchored, so retrieval's section-boost + named-fetch can surface it instead of a merely
# phrase-similar chunk (the §17(5)->Rule 58, §7->§15 misses). Each entry maps a tight,
# multi-word phrase to (section, rule). Anchored so "value/place of supply" is NOT pulled
# to §7, and only fires when the query doesn't already name that provision.
#
# NOTE on coverage: only map a concept to a section that is ACTUALLY in the corpus. CGST §7
# (scope of supply) is currently MISSING from the statute index (the only "Section 7" present
# is the GST Compensation Act's §7), so mapping "definition of supply"->§7 would mis-boost the
# wrong Act. Left out deliberately until §7 is re-ingested — "definition of supply" then
# correctly falls to low-confidence/general rather than citing the wrong provision.
_CONCEPT_PROVISION: list[tuple[re.Pattern, str | None, str | None]] = [
    (re.compile(r"\b(ineligible|blocked|disallowed|not allowed|cannot avail|can'?t avail|not available)\b[^.]*\b(itc|input tax credit|credit)\b", re.I), "17(5)", None),
    (re.compile(r"\b(itc|input tax credit)\b[^.]*\b(ineligible|blocked|disallowed|not (allowed|available)|restricted)\b", re.I), "17(5)", None),
    # §17(5)(a) paraphrases: "ITC on a car / motor vehicle" — askers never say "blocked",
    # and the cross-encoder scores 'car' vs the statutory 'motor vehicles ... seating
    # capacity' text too low to pass the gate (measured 2026-07-04: conf 0.20 -> general
    # fallback despite §17(5) being indexed). Anchor enables gap-only named fetch + floor.
    (re.compile(r"\b(itc|input tax credit|claim (?:the )?credit)\b[^.]*\b(cars?|motor vehicles?|automobiles?|vessels?|aircrafts?)\b", re.I), "17(5)", None),
    (re.compile(r"\b(cars?|motor vehicles?|automobiles?)\b[^.]*\b(itc|input tax credit)\b", re.I), "17(5)", None),
    (re.compile(r"\breverse charge\b[^.]*\b(e-?commerce|electronic commerce operator|ecom)", re.I), "9(5)", None),
    # Concept anchors added from the qa_results.md failure set: each of these questions
    # went to the parametric `general` fallback because retrieval was never pointed at the
    # governing provision. Anchoring the section/rule enables named_provision_fetch +
    # the named_provision_floor confidence rescue. Only sections/rules that ACTUALLY exist
    # in the statute index + graph belong here (see scripts/check_corpus_coverage.py).
    (re.compile(r"\b(tds|tax deducted at source|deduct(?:ed|ion)?\s+at\s+source)\b", re.I), "51", "66"),
    (re.compile(r"\b(tcs|tax collected at source|collect(?:ed|ion)?\s+at\s+source)\b", re.I), "52", "67"),
    (re.compile(r"\b(nrtp|non[-\s]?resident taxable person)\b", re.I), "27", None),
    (re.compile(r"\b(credit note|debit note|\bcn\b|\bdn\b)\b", re.I), "34", "53"),
    (re.compile(r"\b(composition (scheme|taxpayer|levy)|composite taxpayer)\b", re.I), "10", "62"),
    (re.compile(r"\b(pay(?:ment)?\s+(?:of\s+)?(?:gst\s+)?(?:tax|liability)|electronic (?:cash|credit) ledger|how (?:to|do i) pay)\b", re.I), "49", "87"),
    (re.compile(r"\brefund(?:s)?\s+(?:of|under|categories|types|to claim)\b", re.I), "54", "89"),
    (re.compile(r"\b(due date(?:s)?[^.]*return|when[^.]*file[^.]*return)", re.I), "39", "61"),
    (re.compile(r"\b(threshold[^.]*regist|who\s+(?:must|needs? to)\s+register|types? of registration)", re.I), "22", None),
    (re.compile(r"\breverse charge (?:mechanism)?\b(?![^.]*e-?commerce)", re.I), "9(3)", None),
    (re.compile(r"\b(annual return[^.]*late fee|gstr[-\s]*9c?[^.]*late fee|late fee[^.]*gstr[-\s]*9)\b", re.I), "47", "80"),
    # Late fee for ANY return/statement filing delay → §47 (levy of late fee). The
    # GSTR-9 anchor above didn't cover "late fee for delay in filing GSTR-1", which
    # fell to the general tier and answered from model memory (Q11, 2026-07-06).
    (re.compile(r"\blate[-\s]?fees?\b[^.?]{0,60}\b(?:gstr|returns?|statements?|filing|furnish\w*|delay\w*)"
                r"|\b(?:gstr[-\s]*\d\w*|returns?|filing|furnish\w*)[^.?]{0,60}\blate[-\s]?fees?\b", re.I), "47", None),
    # GSTR-1 = "details of outward supplies" u/s 37 — the form name never appears in the
    # bare Act, so without the anchor dense retrieval must bridge the vocabulary gap.
    # \b after 0*1 keeps GSTR-10/-11 from matching.
    (re.compile(r"\bgstr[-\s]*0*1\b", re.I), "37", None),
    (re.compile(r"\binterest\s+on\s+(?:late|delayed)\s+payment\b", re.I), "50", None),
    # Anchors added from the 68-question batch failure set (RC-7, docs/analysis_report.md).
    # §7 re-enabled: check_corpus_coverage now shows s7 present in store + graph.
    (re.compile(r"\b(definition of supply|supply definition|what is (a )?supply|scope of supply|meaning of supply)\b", re.I), "7", None),
    (re.compile(r"\btime of supply\b[^.]*\bgoods\b", re.I), "12", None),
    (re.compile(r"\btime of supply\b[^.]*\bservices\b", re.I), "13", None),
    (re.compile(r"\btime of supply\b(?![^.]*\b(goods|services)\b)", re.I), "12", None),
    (re.compile(r"\bsummary assessment\b", re.I), "64", None),
    (re.compile(r"\bscrutiny of returns?\b", re.I), "61", None),
    (re.compile(r"\b(e[-\s]?commerce|electronic commerce)\b", re.I), "52", None),
    (re.compile(r"\b(annual return|gstr[-\s]*0*9c?\b)", re.I), "44", "80"),
    (re.compile(r"\bgstr[-\s]*0*3b\b", re.I), "39", "61"),
    # DRC-01/02/07/08 demand notices → Rule 142. DRC-03 deliberately excluded: "how to
    # pay via DRC-03" must keep its procedural route (a named rule suppresses it).
    (re.compile(r"\b(drc[-\s]*0*(?:1[ab]?|2|7|8)\b|demand and recovery (form|series)|show[-\s]?cause notice)\b", re.I), None, "142"),
    (re.compile(r"\b(arn\b|acknowledg[e]?ment reference number)\b", re.I), "25", "8"),
    # Job work: ITC-04 (goods sent to / received from a job worker) is prescribed by Rule
    # 45(3); the time limits to bring goods back live in §143. Tester battery 2026-07-10
    # asked both ("due date to report ITC 04", "limit for job worker to return goods") and
    # the bot once cited Rule 55(3) instead of 45(3) — the anchor points retrieval at the
    # governing pair so the right rule outranks the merely phrase-similar one.
    (re.compile(r"\bitc[-\s]*0*4\b", re.I), "143", "45"),
    (re.compile(r"\bjob[-\s]?work(?:er)?\b[^.?]*\b(return|bring|receive|sent|supply|time[-\s]?limit|limit)\b", re.I), "143", "45"),
    # NOTE: the old "what is GST" → §9 anchor is GONE (owner call, 2026-07-06): grounding
    # the bare conceptual ask in the charging section produced §9 levy trivia instead of
    # an explanation. router.is_broad_conceptual now routes it to the general tier.
    # NOTE: no place-of-supply anchor — that's IGST §10/§12, and provision keys are not
    # namespaced by Act, so anchoring would boost CGST §10 (composition) instead.
]


def _concept_provisions(query: str, sections: list[str], rules: list[str]) -> tuple[list[str], list[str], str]:
    """Append the governing section/rule for a recognised legal concept (when not already
    cited). Returns (sections, rules, anchor_suffix) — the suffix is appended to the
    normalized query so the section-boost + sparse match see the provision number."""
    suffix = ""
    for pat, sec, rule in _CONCEPT_PROVISION:
        if not pat.search(query):
            continue
        if sec and sec not in sections:
            sections.append(sec)
            suffix += f" section {sec}"
        if rule and rule not in rules:
            rules.append(rule)
            suffix += f" rule {rule}"
    return sections, rules, suffix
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
    # "u/s N" -> append the corpus spelling "(section N)" before anything else.
    text = _US_SECTION.sub(lambda m: f"{m.group(0)} (section {m.group(1)})", text)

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
    # Anchor the governing provision for recognised concepts ("ineligible ITC" -> §17(5),
    # "definition of supply" -> §7) so the section-boost/named-fetch surface it.
    sections, rules, anchor = _concept_provisions(query, sections, rules)
    normalized = (normalized + anchor) if anchor else normalized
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
