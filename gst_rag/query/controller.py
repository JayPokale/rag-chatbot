"""Hierarchical Self-Ask controller (I.2.2) — bounded retrieve → reason → retrieve.

Replaces single-shot decompose for complex / multi-hop queries with an iterative
loop: seed a deep retrieval, then let an LLM planner (Self-Ask / IRCoT style) propose
the next missing sub-question, retrieve it, accumulate evidence, and stop when the
planner says DONE or the QueryBudget is exhausted. The accumulated evidence is
re-ranked against the full question and handed to the existing generate / verify /
cite path — so this only changes HOW evidence is gathered, not how answers are built.

Gated by controller.enabled (DEFAULT OFF) pending a spike that proves it beats
decompose on provision_recall. PRIME DIRECTIVE: never hard-fail — if the LLM is
absent or throttled (stub), fall back to today's deterministic deep multi_hop
retrieval. Bounded strictly by QueryBudget so the loop can never run away.
"""
from __future__ import annotations

from typing import Any

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import RetrievalHit
from .budget import QueryBudget

log = get_logger("controller")


def enabled() -> bool:
    return bool(get_settings().p("controller", "enabled", default=False))


_PLAN_SYS = (
    "You are a precise legal-research planner for Indian GST law. You decompose a "
    "complex question into the minimum set of provision lookups needed to answer it."
)

_PLAN_PROMPT = (
    "Main question:\n{q}\n\n"
    "Evidence gathered so far (provision path : snippet):\n{evidence}\n\n"
    "If this evidence is sufficient to fully and correctly answer the main question, "
    "reply with exactly: DONE\n"
    "Otherwise reply with ONE specific follow-up sub-question that would retrieve the "
    "single most important MISSING provision or condition. Reply with the sub-question "
    "only — no numbering, no preamble, no explanation."
)


def _evidence_digest(hits: list[RetrievalHit], limit: int = 12) -> str:
    """Compact view of accumulated evidence for the planner prompt (no full text)."""
    lines = []
    for h in hits[:limit]:
        path = (h.chunk.parent_section_path or "").strip()
        snippet = (h.chunk.text or "")[:160].replace("\n", " ").strip()
        lines.append(f"- {path}: {snippet}")
    return "\n".join(lines) if lines else "(none yet)"


def controller_retrieve(qa, flt: Any, budget: QueryBudget | None = None) -> list[RetrievalHit]:
    """Self-Ask evidence-gathering loop. Returns the re-ranked, diversified evidence
    hits for the generate path. Degrades to deep multi_hop retrieval when no live LLM."""
    from ..retrieval.core import retrieve, _diversify

    budget = budget or QueryBudget.from_config()

    # Seed: one deep retrieval on the full question (covers named provisions + graph).
    picked: dict[str, RetrievalHit] = {}
    for h in retrieve(qa.normalized, flt, deep=True, qa=qa):
        picked.setdefault(h.chunk.chunk_id, h)

    from ..llm.client import get_llm
    llm = get_llm()
    if not llm.is_real:
        # No live planner — return today's deterministic multi_hop result unchanged.
        return list(picked.values())

    asked: set[str] = set()
    while budget.use_step():
        digest = _evidence_digest(list(picked.values()))
        try:
            plan = llm.complete(
                _PLAN_PROMPT.format(q=qa.normalized, evidence=digest),
                system=_PLAN_SYS, model="primary", temperature=0.0, max_tokens=60,
            ).strip()
        except Exception as e:  # never break retrieval on a planner error
            log.warning("controller planner failed (%s); stopping loop", e)
            break
        if not plan or plan.lstrip().startswith("[STUB"):  # throttled -> keep what we have
            break
        if plan.upper().startswith("DONE"):                # planner says grounded
            break
        if plan in asked:                                  # planner looping -> stop
            break
        asked.add(plan)
        # Fast single-pass retrieval for the focused sub-question.
        added = 0
        for h in retrieve(plan, flt, deep=False):
            if h.chunk.chunk_id not in picked:
                picked[h.chunk.chunk_id] = h
                added += 1
        log.info("controller step: subq=%r added=%d steps_left=%d",
                 plan[:60], added, budget.steps_left)
        if added == 0:                                     # diminishing returns -> stop
            break

    # Final re-rank of ALL accumulated evidence against the full question, then cap
    # per provision so the answer spans every provision rather than repeating one.
    from ..retrieval.reranker import rerank
    top_n = int(get_settings().p("retrieval", "rerank_top_n", default=6))
    ranked = rerank(qa.normalized, list(picked.values()), top_n=max(top_n, 8))
    return _diversify(ranked, max_per=2, limit=max(top_n, 6))
