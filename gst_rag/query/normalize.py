"""Gated LLM query normalizer (fix B).

A misspelled query degrades grounding, not prose: bge-m3 (subword) and the answer LLM
read the intent fine, but BM25/sparse loses the mistyped tokens and the section-anchor
regex misses ("secton 17(5)" -> no anchor -> no boost -> no confidence floor), so the
CITATION drifts (observed: "ineligible ITC" cited §17(5) @0.79; the typo'd variant cited
Rule 39 @0.50).

This rewrites a MESSY query into clean canonical text before understand(). It is GATED by
a cheap, high-precision heuristic (`_looks_messy`): a clean query never reaches the LLM,
so the common path pays ZERO added latency. Only a query with a recognisably-misspelled
GST keyword spends one small-model call.
"""
from __future__ import annotations

import re

from ..config import get_settings
from ..llm.client import get_llm
from ..logging_utils import get_logger

log = get_logger("normalize")

# Domain vocabulary the gate matches against. A token that is a NEAR-MISS of one of these
# (shares the first 2 letters and is within a small edit distance) but isn't an exact
# member is treated as a typo. Kept to high-signal GST terms so ordinary English words
# don't trip the gate.
_VOCAB = frozenset({
    "section", "sections", "ineligible", "eligible", "input", "credit", "registration",
    "return", "returns", "refund", "reverse", "charge", "invoice", "liability", "notice",
    "penalty", "interest", "composition", "supply", "supplies", "exempt", "threshold",
    "notification", "payment", "provision", "turnover", "annual", "audit", "demand",
})

_WORD = re.compile(r"[A-Za-z]{4,}")


def _lev(a: str, b: str, cap: int = 2) -> int:
    """Levenshtein distance, early-exit once it exceeds `cap` (returns cap+1)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(v)
            best = min(best, v)
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def _looks_messy(text: str) -> bool:
    """True iff a GST keyword appears MISSPELLED — the high-precision trigger for the LLM
    pass. Shares-first-2-letters + small edit distance keeps unrelated English words from
    matching (typos rarely change a word's opening or its length much)."""
    for tok in _WORD.findall(text.lower()):
        if tok in _VOCAB:
            continue
        for v in _VOCAB:
            if tok[:2] != v[:2]:
                continue
            thr = 2 if len(v) >= 7 else 1
            if _lev(tok, v, thr) <= thr:
                return True
    return False


_SYS = "You correct spelling and grammar in Indian GST questions. You never answer the question."
_PROMPT = (
    "Rewrite the question in correct English. Fix spelling and grammar ONLY. Keep every "
    "section/rule number, form code (GSTR-1, DRC-01...), and abbreviation EXACTLY as "
    "written. Do NOT answer it, explain it, or add anything. Output ONLY the corrected "
    "question on a single line.\n\nQuestion: {q}\nCorrected:"
)


def _sanitise(out: str, raw: str) -> str:
    """Keep the rewrite only if it still looks like a short corrected QUESTION (guards
    against the model answering instead of correcting, or returning a stub)."""
    out = out.strip().splitlines()[0].strip() if out.strip() else ""
    for pre in ("Corrected:", "Question:", "Rewritten:"):
        if out.lower().startswith(pre.lower()):
            out = out[len(pre):].strip()
    out = out.strip('"').strip()
    if not out or out.startswith("[STUB"):
        return raw
    # an answer (not a correction) is typically much longer than the input
    if len(out) > int(2.5 * len(raw)) + 40:
        return raw
    return out


def normalize_query(raw: str) -> str:
    """Return a spelling/grammar-corrected `raw` when it looks messy, else `raw` unchanged.
    Never raises and never blocks the turn: any failure falls back to the original text."""
    s = get_settings()
    if not s.p("query", "normalize_enabled", default=True):
        return raw
    if not _looks_messy(raw):
        return raw
    llm = get_llm()
    if not llm.is_real:                       # stub mode -> no rewrite, keep raw
        return raw
    try:
        out = llm.complete(
            _PROMPT.format(q=raw), system=_SYS, model="small",
            temperature=0.0, max_tokens=80,
        )
    except Exception as e:  # never let normalisation break the turn
        log.warning("normalize failed (%s); using raw query", e)
        return raw
    fixed = _sanitise(out, raw)
    if fixed != raw:
        log.info("normalized %r -> %r", raw, fixed)
    return fixed
