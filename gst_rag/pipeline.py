"""Query pipeline — wires the whole v2 path.

UNDERSTAND -> ROUTE -> (cache | rate-SQL | graph multi-hop | hybrid RAG)
-> RERANK -> small-to-big -> CONFIDENCE GATE -> GENERATE -> VERIFY
-> [DEBATE escalation] -> CITE -> audit.
"""
from __future__ import annotations

from .config import get_settings
from .llm.confidence import score_confidence, should_abstain
from .llm.debate import debate, needs_debate
from .llm.generate import generate_answer
from .llm.verifier import verify
from .logging_utils import audit, get_logger
from .query import route, understand
from .query.decompose import decompose
from .query.router import Route
from .schema import Answer
from .citations import resolve_citations

log = get_logger("pipeline")


def _retrieve_for_route(qa, r: Route):
    """Return (hits, route_name). Imports are local to keep startup light."""
    from .retrieval import expand_to_parents, hybrid_retrieve, rerank
    from .vectorstore.qdrant_store import active_filter

    cfg = get_settings()
    flt = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )

    if r == Route.multi_hop:
        # decompose -> retrieve each sub-query -> graph-expand -> merge
        from .graph import get_graph
        from .vectorstore import get_store

        merged = {}
        for sub in decompose(qa):
            for h in hybrid_retrieve(sub, flt):
                merged[h.chunk.chunk_id] = h
        hits = list(merged.values())
        # graph expansion: walk cross-references from the matched provisions, pull
        # the linked chunks into the candidate set, then let the cross-encoder
        # re-rank the union (graph chunks enter at score 0 and earn their rank).
        graph = get_graph()
        seeds = [
            (h.chunk.meta.section_number or h.chunk.meta.rule_number or h.chunk.doc_id)
            for h in hits[:5]
        ]
        hops = cfg.p("retrieval", "graph_hops", default=2)
        neighbor_ids = graph.neighbors([sk for sk in seeds if sk], hops=hops)
        new_ids = [cid for cid in neighbor_ids if cid not in merged]
        for nh in get_store().get_by_ids(new_ids):
            merged[nh.chunk.chunk_id] = nh
        hits = list(merged.values())
        ranked = rerank(qa.normalized, hits)
        return expand_to_parents(ranked), "multi_hop"

    # provision / procedural -> standard hybrid
    hits = hybrid_retrieve(qa.normalized, flt)
    ranked = rerank(qa.normalized, hits)
    return expand_to_parents(ranked), r.value


def answer_query(query: str) -> Answer:
    s = get_settings()
    qa = understand(query)
    r = route(qa)

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized)
        if cached:
            cached.route = "cache"
            audit(query, {"route": "cache", "hit": True})
            return cached

    # --- rate route: structured SQL, exact ---
    if r == Route.rate:
        from .rates import answer_rate_query

        ans = answer_rate_query(qa)
        if ans.abstained:
            ans.text = s.p("confidence", "abstain_message", default="Insufficient source.")
        audit(query, {"route": "rate", "confidence": ans.confidence, "abstained": ans.abstained})
        _maybe_cache(ans, qa)
        return ans

    # --- retrieval routes ---
    hits, route_name = _retrieve_for_route(qa, r)
    confidence = score_confidence(hits)

    if not hits or should_abstain(confidence):
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source."),
            confidence=confidence, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )
        audit(query, {"route": route_name, "confidence": confidence, "abstained": True})
        return ans

    # --- generate ---
    text, ctx = generate_answer(qa.normalized, hits)

    # --- verify (always) ---
    vr = verify(text, ctx)

    # --- debate escalation (rare) ---
    debated = False
    if s.debate_enabled and needs_debate(query, confidence, ctx):
        text = debate(qa.normalized, ctx, text)
        debated = True
        vr = verify(text, ctx)

    citations = resolve_citations(text, hits)
    if not vr["ok"]:
        note = ["\n\n⚠ Verifier could not ground these statements in the cited sources; treat with caution:"]
        note += [f"  • {claim}" for claim in vr.get("unsupported", [])[:3]]
        text += "\n".join(note)

    ans = Answer(
        query=query, route=route_name, text=text, citations=citations,
        confidence=confidence, debated=debated,
        as_of=str(qa.as_of) if qa.as_of else None,
    )
    audit(query, {
        "route": route_name, "confidence": confidence, "debated": debated,
        "verifier": vr["method"], "verifier_ok": vr["ok"],
        "cited": [c.label for c in citations],
        "chunks": [h.chunk.chunk_id for h in hits],
    })
    _maybe_cache(ans, qa)
    return ans


def _maybe_cache(ans: Answer, qa) -> None:
    if get_settings().cache_enabled and not ans.abstained:
        from .cache import get_cache

        get_cache().put(qa.normalized, ans)
