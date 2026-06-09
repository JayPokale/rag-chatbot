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
from .query.condense import condense
from .query.decompose import decompose
from .query.router import Route
from .schema import Answer
from .citations import resolve_citations

log = get_logger("pipeline")


def _is_stub(text: str) -> bool:
    """The LLM client returns this marker when no provider answered (all throttled
    / offline). Verifying or debating a stub just burns more throttled calls."""
    return text.lstrip().startswith("[STUB ANSWER")


def _verify_maybe(text: str, ctx: str, confidence: float) -> dict:
    """Run the grounding verifier, but skip its extra 70B pass when the answer is a
    stub (all providers throttled) or already high-confidence — those are well-
    grounded and rarely fail, and the confidence gate already filtered weak
    retrievals. `verifier.skip_above_confidence: 0` = always verify."""
    if _is_stub(text):
        return {"ok": True, "method": "skipped-stub", "unsupported": []}
    thr = get_settings().p("verifier", "skip_above_confidence", default=0.85)
    if thr and confidence >= thr:
        return {"ok": True, "method": "skipped-high-confidence", "unsupported": []}
    return verify(text, ctx)


def _diversify(hits, max_per: int = 2, limit: int = 6):
    """Cap hits per provision so a multi_hop answer spans every named provision rather
    than repeating the dominant one. `hits` must already be relevance-sorted; the first
    (best) `max_per` of each provision are kept, in order, up to `limit`."""
    from .graph import provision_key

    out, seen = [], {}
    for h in hits:
        k = provision_key(h.chunk)
        if seen.get(k, 0) < max_per:
            out.append(h)
            seen[k] = seen.get(k, 0) + 1
        if len(out) >= limit:
            break
    return out


def _retrieve_for_route(qa, r: Route):
    """Return (hits, route_name). Imports are local to keep startup light."""
    from .retrieval import expand_to_parents, hybrid_retrieve, rerank
    from .retrieval.hyde import augment_query
    from .vectorstore.qdrant_store import active_filter

    cfg = get_settings()
    flt = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )
    # rerank on the SAME HyDE-augmented text as retrieval: the cross-encoder + the
    # section boost then see the statutory wording ("section 17(5)", "blocked credit"),
    # not just the paraphrased query. Cached -> no extra LLM call.
    rerank_q = augment_query(qa.normalized)

    if r == Route.multi_hop:
        # decompose -> retrieve+rerank EACH sub-query -> name-fetch -> graph-expand -> diversify.
        from .graph import canon_ref, get_graph, provision_key
        from .vectorstore import get_store

        top_n = cfg.p("retrieval", "rerank_top_n", default=6)
        # Rerank each sub-query on ITS OWN pool and keep its best few. Doing one global
        # rerank instead lets the most-retrieved provision (e.g. Rule 42) fill every
        # slot and starves the others — the bug that returned 6 Rule-42 chunks (then
        # collapsed to 1 by parent dedup) for the §16/Rule42/§17 query.
        sub_tops, picked = [], {}
        for sub in decompose(qa):
            ranked_sub = rerank(augment_query(sub), hybrid_retrieve(sub, flt), top_n=3)
            sub_tops.append(ranked_sub)
            for h in ranked_sub:
                picked.setdefault(h.chunk.chunk_id, h)
        graph = get_graph()
        # GUARANTEE every explicitly named provision is covered: fetch its chunk straight
        # from the graph node map. A weak 2-word sub-query ("section 16") otherwise
        # retrieves Rule 16 / noise, and HyDE can't rescue it while throttled.
        named = [canon_ref(f"section {s}") for s in qa.sections]
        named += [canon_ref(f"rule {r2}") for r2 in qa.rules]
        named_ids = [c for c in graph.chunk_ids_for(named) if c not in picked]
        for nh in get_store().get_by_ids(named_ids):
            picked.setdefault(nh.chunk.chunk_id, nh)
        # graph expansion: from each named/seed provision, pull cross-referenced chunks
        # (now real provision nodes, post _node_key fix) into the candidate set.
        seeds = list({provision_key(h.chunk) for lst in sub_tops for h in lst[:2]} | set(named))
        hops = cfg.p("retrieval", "graph_hops", default=2)
        new_ids = [cid for cid in graph.neighbors(seeds, hops=hops) if cid not in picked]
        for nh in get_store().get_by_ids(new_ids[:20]):
            picked.setdefault(nh.chunk.chunk_id, nh)
        # final rerank against the FULL query, then cap per provision so the answer
        # spans every named provision instead of repeating the dominant one.
        ranked = rerank(rerank_q, list(picked.values()),
                        top_n=cfg.p("retrieval", "rerank_candidates", default=20))
        final = _diversify(expand_to_parents(ranked), max_per=2, limit=max(top_n, len(sub_tops)))
        return final, "multi_hop"

    # provision / procedural -> standard hybrid
    hits = hybrid_retrieve(qa.normalized, flt)
    ranked = rerank(qa.normalized, hits)
    return expand_to_parents(ranked), r.value


def answer_query(query: str, history: list[dict] | None = None) -> Answer:
    s = get_settings()
    # multi-turn: resolve a follow-up into a standalone question before the
    # (stateless) pipeline runs. No-op + zero LLM cost when history is empty.
    standalone = condense(query, history)
    qa = understand(standalone)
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

    # --- verify (conditional — skips the 2nd 70B pass when confidence is high) ---
    vr = _verify_maybe(text, ctx, confidence)

    # --- debate escalation (rare) ---
    debated = False
    if s.debate_enabled and not _is_stub(text) and needs_debate(query, confidence, ctx):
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


def answer_query_stream(query: str, history: list[dict] | None = None):
    """Streaming variant of answer_query. Yields event dicts:

      {"type": "meta",  "route", "confidence", "abstained"}   — once, after the gate
      {"type": "token", "text"}                               — draft tokens, live
      {"type": "final", "answer": <Answer dict>}              — verified + cited

    The streamed tokens are an UNVERIFIED draft; the `final` event carries the
    verifier outcome, citations and any grounding warning. Non-streamed routes
    (cache / rate / abstain) emit meta + final with no token events.
    """
    s = get_settings()
    standalone = condense(query, history)
    qa = understand(standalone)
    r = route(qa)

    def _final(ans: Answer):
        return {"type": "final", "answer": ans.model_dump(mode="json")}

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized)
        if cached:
            cached.route = "cache"
            audit(query, {"route": "cache", "hit": True})
            yield {"type": "meta", "route": "cache", "confidence": cached.confidence,
                   "abstained": cached.abstained}
            yield _final(cached)
            return

    # --- rate route: structured, no token stream ---
    if r == Route.rate:
        from .rates import answer_rate_query

        ans = answer_rate_query(qa)
        if ans.abstained:
            ans.text = s.p("confidence", "abstain_message", default="Insufficient source.")
        audit(query, {"route": "rate", "confidence": ans.confidence, "abstained": ans.abstained})
        _maybe_cache(ans, qa)
        yield {"type": "meta", "route": "rate", "confidence": ans.confidence,
               "abstained": ans.abstained}
        yield _final(ans)
        return

    # --- retrieval routes ---
    hits, route_name = _retrieve_for_route(qa, r)
    confidence = score_confidence(hits)
    as_of = str(qa.as_of) if qa.as_of else None
    yield {"type": "meta", "route": route_name, "confidence": confidence,
           "abstained": bool(not hits or should_abstain(confidence))}

    if not hits or should_abstain(confidence):
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source."),
            confidence=confidence, abstained=True, as_of=as_of,
        )
        audit(query, {"route": route_name, "confidence": confidence, "abstained": True})
        yield _final(ans)
        return

    # --- generate (streamed draft) ---
    from .llm.generate import generate_answer_stream

    tokens, ctx = generate_answer_stream(qa.normalized, hits)
    parts: list[str] = []
    for tok in tokens:
        parts.append(tok)
        yield {"type": "token", "text": tok}
    text = "".join(parts)

    # --- verify (conditional — skips the 2nd 70B pass when confidence is high) ---
    vr = _verify_maybe(text, ctx, confidence)

    # --- debate escalation (rare) ---
    debated = False
    if s.debate_enabled and not _is_stub(text) and needs_debate(query, confidence, ctx):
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
        confidence=confidence, debated=debated, as_of=as_of,
    )
    audit(query, {
        "route": route_name, "confidence": confidence, "debated": debated,
        "verifier": vr["method"], "verifier_ok": vr["ok"],
        "cited": [c.label for c in citations],
        "chunks": [h.chunk.chunk_id for h in hits],
    })
    _maybe_cache(ans, qa)
    yield _final(ans)


def _maybe_cache(ans: Answer, qa) -> None:
    # Never cache a STUB (all LLM providers throttled): it has no real answer text, and
    # caching it pins the throttle artifact for the whole TTL so later (un-throttled)
    # queries keep returning the stub from cache instead of a real grounded answer.
    if get_settings().cache_enabled and not ans.abstained and not _is_stub(ans.text):
        from .cache import get_cache

        get_cache().put(qa.normalized, ans)
