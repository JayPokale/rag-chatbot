"""CRAG grader: cheap heuristic signals to classify retrieval as strong | weak.

6.A: grade(hits, qa) is called between _retrieve_for_route and score_confidence.
Strong path = zero extra cost. Weak path = bounded correction loop (max_iters).

Signals (no LLM unless crag.llm_grade is True):
  1. Empty hits -> weak
  2. Top rerank score below weak_top_score threshold -> weak
  3. Top1-top2 score spread collapses (both below threshold and close) -> weak
  4. Named section/rule coverage: query names provisions but none in top hits -> weak
  5. Key-term coverage: query terms poorly represented in hit texts -> weak
  6. Optional LLM yes/no relevance grade (default off, free-tier discipline)
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..schema import QueryAnalysis, RetrievalHit

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("grader")

_SEC_RE = re.compile(r"\bsection\s+(\d+[A-Z]?)", re.I)
_RULE_RE = re.compile(r"\brule\s+(\d+[A-Z]?)", re.I)


def _named_provisions(query: str) -> tuple[set[str], set[str]]:
    secs = {m.group(1).upper() for m in _SEC_RE.finditer(query)}
    rules = {m.group(1).upper() for m in _RULE_RE.finditer(query)}
    return secs, rules


def _key_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{4,}", text.lower()))


def _provision_covered(hits: list, secs: set[str], rules: set[str]) -> bool:
    """Returns True if at least one named provision appears in any top-3 hit path."""
    for h in hits[:3]:
        path = h.chunk.parent_section_path or ""
        for s in secs:
            if re.search(rf"\bSection {re.escape(s)}\b", path, re.I):
                return True
        for r in rules:
            if re.search(rf"\bRule {re.escape(r)}\b", path, re.I):
                return True
    return False


def _term_coverage(query: str, hits: list) -> float:
    """Fraction of key query terms found in the union of top-3 hit texts."""
    qwords = _key_words(query)
    if not qwords:
        return 1.0
    hit_text = " ".join((h.chunk.text or "") + " " + (h.chunk.parent_text or "")
                         for h in hits[:3])
    hwords = _key_words(hit_text)
    return len(qwords & hwords) / len(qwords)


def grade(hits: list, qa: "QueryAnalysis") -> str:
    """Return 'strong' or 'weak'. Cheap heuristics only unless crag.llm_grade=True.

    Strong → no extra cost incurred. Weak → caller runs the correction loop.
    """
    cfg = get_settings()

    # Signal 1: empty
    if not hits:
        return "weak"

    top_score = hits[0].score
    weak_top = float(cfg.p("crag", "weak_top_score", default=0.0))
    weak_spread = float(cfg.p("crag", "weak_spread", default=0.0))

    # Signal 2: top score too low (threshold = 0 means disabled)
    if weak_top > 0 and top_score < weak_top:
        return "weak"

    # Signal 3: spread collapse (top1 and top2 both low and very close)
    if len(hits) >= 2 and weak_spread > 0:
        spread = hits[0].score - hits[1].score
        if top_score < weak_top * 1.5 and spread < weak_spread:
            return "weak"

    # Signal 4: named provision coverage
    secs, rules = _named_provisions(qa.normalized)
    if (secs or rules) and not _provision_covered(hits, secs, rules):
        return "weak"

    # Signal 5: key-term coverage below 30%
    if _term_coverage(qa.normalized, hits) < 0.3:
        return "weak"

    # Signal 6: optional LLM grade (default off)
    if cfg.p("crag", "llm_grade", default=False):
        try:
            return _llm_grade(hits, qa)
        except Exception as e:
            log.debug("llm_grade error (skipped): %s", e)

    return "strong"


def _llm_grade(hits: list, qa: "QueryAnalysis") -> str:
    """Single yes/no relevance check via small LLM. Only called when llm_grade=True."""
    from ..llm.client import get_llm

    llm = get_llm()
    if not llm.is_real:
        return "strong"  # offline — don't degrade to weak

    ctx = "\n".join((h.chunk.text or "")[:400] for h in hits[:3])
    prompt = (
        f"Does the following context contain a direct answer to this question?\n"
        f"Question: {qa.normalized}\nContext:\n{ctx}\n\n"
        f"Reply with exactly one word: YES or NO."
    )
    try:
        out = llm.complete(prompt, model="primary", temperature=0.0, max_tokens=4)
        if out and "no" in out.strip().lower():
            return "weak"
    except Exception:
        pass
    return "strong"
