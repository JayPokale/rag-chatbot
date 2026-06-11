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
from .logging_utils import audit, get_logger, trace
from .query import route, understand
from .query.condense import condense
from .query.decompose import decompose
from .query.router import Route
from .schema import Answer
from .citations import resolve_citations

log = get_logger("pipeline")


def _cache_meta(qa, route_str: str) -> dict:
    """Metadata dict for cache key — must match exactly for a hit (4.3)."""
    return {
        "route": route_str,
        "sections": sorted(qa.sections),
        "rules": sorted(qa.rules),
        "as_of": str(qa.as_of) if qa.as_of else None,
    }


def _is_stub(text: str) -> bool:
    """The LLM client returns this marker when no provider answered (all throttled
    / offline). Verifying or debating a stub just burns more throttled calls."""
    return text.lstrip().startswith("[STUB ANSWER")


def _verify_maybe(text: str, ctx: str, confidence: float) -> dict:
    """Run the grounding verifier, but on the high-confidence path use the local
    NLI model (zero API cost) instead of a blind skip. Falls back to today's
    behavior when the NLI model is absent. `verifier.skip_above_confidence: 0`
    = always use the LLM verifier."""
    if _is_stub(text):
        return {"ok": True, "method": "skipped-stub", "unsupported": []}
    thr = get_settings().p("verifier", "skip_above_confidence", default=0.85)
    if thr and confidence >= thr:
        # 4.4: local NLI instead of a blind pass — zero API cost
        from .llm.nli import nli_verify
        vr = nli_verify(text, ctx)
        if vr["method"] == "skipped-no-nli":
            # NLI model absent — preserve old behavior exactly
            return {"ok": True, "method": "skipped-high-confidence", "unsupported": []}
        return vr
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
        from .retrieval.reranker import rerank_batched
        from .vectorstore import get_store

        top_n = cfg.p("retrieval", "rerank_top_n", default=6)
        # Rerank each sub-query on ITS OWN pool and keep its best few. Doing one global
        # rerank instead lets the most-retrieved provision (e.g. Rule 42) fill every
        # slot and starves the others — the bug that returned 6 Rule-42 chunks (then
        # collapsed to 1 by parent dedup) for the §16/Rule42/§17 query.
        subs = list(decompose(qa))
        # 4.8: build retrieval pools for all sub-queries first, then batch-rerank once
        sub_pairs: list[tuple[str, list]] = []
        for sub in subs:
            sub_hits = hybrid_retrieve(sub, flt)
            sub_pairs.append((augment_query(sub), sub_hits))
        sub_ranked_lists = rerank_batched(sub_pairs, top_n_per_sub=3)
        sub_tops, picked = [], {}
        for ranked_sub in sub_ranked_lists:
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
    expanded = expand_to_parents(ranked)
    if cfg.p("retrieval", "diversify_standard", default=True):
        top_n = cfg.p("retrieval", "rerank_top_n", default=6)
        expanded = _diversify(expanded, max_per=3, limit=top_n)
    return expanded, r.value


def _append_definitions(hits: list, qa) -> list:
    """Append §2 definition chunks to the hit list for generation context (6.B).

    Looks up matched definition chunk_ids, fetches from the store, and appends
    any not already present in hits. Capped at definition_max. No-op if
    definitions.json is absent or definition_linking is disabled.
    """
    from .query.definitions import match_definitions
    from .vectorstore import get_store

    try:
        def_ids = match_definitions(qa.normalized)
        if not def_ids:
            return hits
        existing = {h.chunk.chunk_id for h in hits}
        new_ids = [cid for cid in def_ids if cid not in existing]
        if not new_ids:
            return hits
        def_hits = get_store().get_by_ids(new_ids)
        # tag definition hits so build_context can label them
        for dh in def_hits:
            dh.chunk.meta.document_type  # ensure accessible
            object.__setattr__(dh, "source", "definition")
        return hits + def_hits
    except Exception:
        return hits  # never break the pipeline on definition errors


def _crag_loop(hits: list, qa, r: Route, route_name: str) -> list:
    """Corrective retrieval loop (6.A). Returns improved hits or the originals.

    Runs at most crag.max_iters correction passes. Each pass tries the next
    rewrite strategy. Tracks tried rewrites to avoid exact repeats.
    Strong on the first check → returns immediately with zero extra cost.
    """
    from .retrieval import expand_to_parents, hybrid_retrieve, rerank
    from .retrieval.grader import grade
    from .retrieval.hyde import augment_query
    from .vectorstore.qdrant_store import active_filter

    cfg = get_settings()
    if not cfg.p("crag", "enabled", default=True):
        return hits

    if grade(hits, qa) == "strong":
        return hits

    max_iters = int(cfg.p("crag", "max_iters", default=2))
    tried: set[str] = set()
    # Standard filter (keep as_of for bitemporal correctness; NEVER widen it)
    flt_std = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )
    flt_wide = active_filter(as_of=qa.as_of, doc_types=None)  # widen doc_types only

    strategies = ["rewrite_abbrev", "relax_types", "hyde_variant"]

    for _iter in range(max_iters):
        strat = strategies[_iter % len(strategies)] if _iter < len(strategies) else None
        if strat is None:
            break

        candidate: str | None = None
        use_flt = flt_std

        if strat == "rewrite_abbrev":
            # 6.P acronym/entity rewrite: normalise expanded form of the query
            try:
                from .query.understanding import _normalize
                candidate = _normalize(qa.normalized)
            except Exception:
                candidate = qa.normalized

        elif strat == "relax_types":
            # widen doc_types (but keep as_of)
            candidate = qa.normalized
            use_flt = flt_wide

        elif strat == "hyde_variant":
            # augment with HyDE
            try:
                candidate = augment_query(qa.normalized)
            except Exception:
                candidate = qa.normalized

        if candidate is None or candidate in tried:
            continue
        tried.add(candidate)

        try:
            new_hits = hybrid_retrieve(candidate, use_flt)
            new_ranked = rerank(augment_query(candidate), new_hits)
            new_expanded = expand_to_parents(new_ranked)
            if new_expanded and grade(new_expanded, qa) == "strong":
                log.debug("CRAG iter %d strategy=%s improved retrieval", _iter + 1, strat)
                return new_expanded
            # merge: take best from both pools
            if new_expanded:
                seen = {h.chunk.chunk_id for h in hits}
                hits = hits + [h for h in new_expanded if h.chunk.chunk_id not in seen]
        except Exception as e:
            log.debug("CRAG iter %d strategy=%s error: %s", _iter + 1, strat, e)

    return hits


def answer_query(query: str, history: list[dict] | None = None) -> Answer:
    import uuid
    s = get_settings()
    query_id = str(uuid.uuid4())
    t0 = __import__("time").perf_counter

    # multi-turn: resolve a follow-up into a standalone question before the
    # (stateless) pipeline runs. No-op + zero LLM cost when history is empty.
    _ts = t0()
    standalone = condense(query, history)
    trace(query_id, "condense", ms=round((t0() - _ts) * 1000, 1), standalone=standalone)

    _ts = t0()
    qa = understand(standalone)
    trace(query_id, "understand", ms=round((t0() - _ts) * 1000, 1),
          sections=qa.sections, rules=qa.rules, as_of=str(qa.as_of))

    _ts = t0()
    r = route(qa)
    trace(query_id, "route", ms=round((t0() - _ts) * 1000, 1), route=r.value)

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized, _cache_meta(qa, r.value))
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
    _ts = t0()
    hits, route_name = _retrieve_for_route(qa, r)
    hits = _crag_loop(hits, qa, r, route_name)
    trace(query_id, "retrieve", ms=round((t0() - _ts) * 1000, 1),
          route=route_name, n_hits=len(hits),
          top_scores=[round(h.score, 4) for h in hits[:5]])

    _ts = t0()
    confidence = score_confidence(hits)
    trace(query_id, "gate", ms=round((t0() - _ts) * 1000, 1), confidence=confidence,
          abstained=bool(not hits or should_abstain(confidence)))

    if not hits or should_abstain(confidence):
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source."),
            confidence=confidence, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )
        audit(query, {"route": route_name, "confidence": confidence, "abstained": True})
        return ans

    # --- definition linking (6.B): append §2 definition chunks to context ---
    hits = _append_definitions(hits, qa)

    # --- generate ---
    _ts = t0()
    text, ctx = generate_answer(qa.normalized, hits)
    trace(query_id, "generate", ms=round((t0() - _ts) * 1000, 1),
          tokens=len(text.split()))

    # --- verify (conditional — skips the 2nd 70B pass when confidence is high) ---
    _ts = t0()
    vr = _verify_maybe(text, ctx, confidence)
    trace(query_id, "verify", ms=round((t0() - _ts) * 1000, 1),
          method=vr.get("method"), ok=vr.get("ok"))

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
    import uuid
    s = get_settings()
    query_id = str(uuid.uuid4())
    t0 = __import__("time").perf_counter

    standalone = condense(query, history)
    qa = understand(standalone)
    r = route(qa)
    trace(query_id, "route", route=r.value)

    def _final(ans: Answer):
        return {"type": "final", "answer": ans.model_dump(mode="json")}

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized, _cache_meta(qa, r.value))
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
    hits = _crag_loop(hits, qa, r, route_name)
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

    # --- definition linking (6.B) ---
    hits = _append_definitions(hits, qa)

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

        meta = _cache_meta(qa, ans.route)
        get_cache().put(qa.normalized, meta, ans)
