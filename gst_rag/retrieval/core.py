from __future__ import annotations

import re
from typing import Any, Optional

from ..config import get_settings
from ..schema import RetrievalHit
from ..query.budget import QueryBudget

from .hybrid import hybrid_retrieve
from .reranker import rerank
from .colbert import colbert_rerank
from .small_to_big import expand_to_parents
from .hyde import augment_query

from ..logging_utils import get_logger

log = get_logger("retrieval.core")


def _diversify(hits: list[RetrievalHit], max_per: int = 2, limit: int = 6,
               named_keys: set[str] | None = None) -> list[RetrievalHit]:
    """Cap hits per provision so a multi_hop answer spans every named provision rather
    than repeating the dominant one. `hits` must already be relevance-sorted; the first
    (best) `max_per` of each provision are kept, in order, up to `limit`.

    `named_keys`: provisions the user EXPLICITLY asked about get a relaxed cap (6) —
    when the question is about §17(5)'s clause list, capping §17 at 3 chunks truncates
    the enumeration the user asked for; diversity across provisions is the wrong
    objective for the asked-for provision itself."""
    from ..graph import provision_key

    out, seen = [], {}
    for h in hits:
        k = provision_key(h.chunk)
        cap = max(max_per, 6) if (named_keys and k in named_keys) else max_per
        if seen.get(k, 0) < cap:
            out.append(h)
            seen[k] = seen.get(k, 0) + 1
        if len(out) >= limit:
            break
    return out


def _named_keys(qa) -> set[str]:
    """Graph node keys for every provision the query names (CGST namespace)."""
    if qa is None:
        return set()
    try:
        from ..graph import canon_ref
        secs = list(getattr(qa, "sections", []) or [])
        rules = list(getattr(qa, "rules", []) or [])
        keys = {canon_ref(f"section {s}") for s in secs}
        keys |= {canon_ref(f"rule {r}") for r in rules}
        # subsection keys ('s17(5)') have no node; the chunks live under the base key
        return {(_SUBKEY.match(k).group(1) if _SUBKEY.match(k) else k) for k in keys}
    except Exception:
        return set()


def _reference_preference(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Soft statute-first preference: ORDER reference (case-law) hits as if their rerank
    score were multiplied by reference_weight (<1), so on a close call the authoritative
    statute wins, but a strongly-relevant case still outranks an irrelevant statute chunk.

    The demotion is applied to the SORT KEY ONLY — each hit keeps its true rerank score.
    The confidence gate (and the UI) read `.score`, so a case-ONLY query (no statute
    competitor) is no longer pushed under the abstain threshold purely because its best
    hit is a case; statute-vs-case ordering is unchanged. No-op when no reference hits."""
    cfg = get_settings()
    w = float(cfg.p("retrieval", "reference_weight", default=0.85))
    if w >= 1.0 or not any(getattr(h, "origin", "primary") == "reference" for h in hits):
        return hits

    def sort_key(h: RetrievalHit) -> float:
        return h.score * w if getattr(h, "origin", "primary") == "reference" else h.score

    return sorted(hits, key=sort_key, reverse=True)


def _cos(a: list[float], b: list[float]) -> float:
    import math
    d = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return d / (na * nb) if na and nb else 0.0


def mmr_select(hits: list[RetrievalHit], k: int, lam: float = 0.5) -> list[RetrievalHit]:
    """Maximal Marginal Relevance: pick `k` hits balancing relevance (rerank score)
    against diversity (low similarity to already-picked), using bge-m3 dense vectors.
    True MMR — replaces the per-provision cap when retrieval.mmr is on. Falls back to
    the relevance order if embeddings are unavailable."""
    if len(hits) <= 1:
        return hits[:k]
    from ..embeddings import get_embedder
    try:
        vecs = get_embedder().encode_dense([(h.chunk.text or "")[:512] for h in hits])
    except Exception:
        return hits[:k]
    scores = [float(h.score) for h in hits]
    lo, hi = min(scores), max(scores)
    rng = (hi - lo) or 1.0
    rel = [(s - lo) / rng for s in scores]            # normalise relevance to [0,1]
    selected: list[int] = []
    cand = list(range(len(hits)))
    while cand and len(selected) < k:
        best_i, best_val = cand[0], -1e18
        for i in cand:
            div = max((_cos(vecs[i], vecs[j]) for j in selected), default=0.0)
            val = lam * rel[i] - (1.0 - lam) * div
            if val > best_val:
                best_val, best_i = val, i
        selected.append(best_i)
        cand.remove(best_i)
    return [hits[i] for i in selected]


_SUBKEY = re.compile(r"^([sr]\d+[a-z]?)(\(.+\))$")


def _graph_ids_for(graph, key: str, per_node: int | None = None) -> tuple[list[str], str]:
    """Graph chunk_ids for a canonical provision key, with SUBSECTION FALLBACK.

    Graph nodes are section-level ('s9', 'r42') — breadcrumb paths never carry the
    subsection — so a lookup for 's9(5)' used to return [] and silently disable the
    named-provision guarantee for EVERY subsection query (§9(5), §34(2), §75(12)…).
    When the exact key has no node, retry the base section and return the asked
    subsection marker so the caller can prefer the matching chunk. Returns
    (chunk_ids, subsection_marker) where marker is '' for section-level keys."""
    ids = (graph.chunk_ids_for([key]) if per_node is None
           else graph.chunk_ids_for([key], per_node=per_node))
    if ids:
        return ids, ""
    m = _SUBKEY.match(key)
    if not m:
        return [], ""
    base, sub = m.group(1), m.group(2)
    # fetch deeper for a subsection: the asked sub-clause is rarely the chapeau chunk
    # (§9(5) sits several chunks into §9's node — 12 covers every long section seen)
    ids = graph.chunk_ids_for([base], per_node=per_node or 12)
    return ids, sub


def _prefer_subsection(store, ids: list[str], sub: str) -> list:
    """Fetch chunks for `ids`, ordering any whose text leads with the asked
    subsection marker ('(5)') first, so the exact sub-clause enters the pool ahead
    of the section chapeau. No-op ordering when `sub` is empty."""
    hits = store.get_by_ids(ids)
    if not sub or not hits:
        return hits
    def _leads(h) -> bool:
        text = re.sub(r"^\s*\[[^\]]*\]\s*", "", (h.chunk.text or "").lstrip())
        return text.startswith(sub)
    return sorted(hits, key=lambda h: (not _leads(h)))


# "what is / explain <provision>" — a DEFINITIONAL ask. The gold chunk is the
# provision's opening (chapeau), not whichever sub-clause happens to phrase-match.
_DEFINITIONAL = re.compile(
    r"\b(what\s+is|what'?s|explain|meaning\s+of|tell\s+me\s+about|describe)\b", re.I)

# the query explicitly asks for JUDICIAL treatment — the trigger for the case-law
# graph leg on the standard path (deep/multi_hop always runs it).
_CASELAW_Q = re.compile(
    r"\b(case\s*-?\s*laws?|judg\w+|rulings?|precedents?|tribunal|court|"
    r"advance\s+ruling|aar|aaar|cestat)\b", re.I)


def _case_law_hits(seed_keys, cfg) -> list[RetrievalHit]:
    """Case chunks citing the seed provisions, ranked by ANCHOR INTERSECTION
    (a case citing several of the seeds beats a case citing one — the hub degree
    of a popular section alone is thousands of cases). Fetched from the REFERENCE
    index with origin='reference' so the statute-first soft preference and the UI
    labelling apply unchanged. Inert (empty) until scripts/build_case_graph.py
    has produced case_graph.json."""
    if not seed_keys or not cfg.p("retrieval", "case_graph", default=True):
        return []
    try:
        from ..graph.case_graph import get_case_graph
        from ..vectorstore import get_ref_store
        g = get_case_graph()
        ref = get_ref_store()
        if g is None or ref is None:
            return []
        limit = int(cfg.p("retrieval", "case_graph_limit", default=6))
        ids = g.cases_for(seed_keys, limit=limit)
        if not ids:
            return []
        return [h.model_copy(update={"origin": "reference"}) for h in ref.get_by_ids(ids)]
    except Exception as e:
        log.debug("case-law leg skipped: %s", e)
        return []


def _merge_named_provisions(qa, hits: list[RetrievalHit]) -> tuple[list[RetrievalHit], int]:
    """Prepend EVERY chunk of each explicitly-named provision (graph fetch) that the
    hybrid pool missed, as rerank CANDIDATES — the cross-encoder decides final order.
    Returns (hits, n_added); the caller widens the rerank candidate window by n_added
    so the extras are scored WITHOUT displacing hybrid candidates (the earlier
    measured-negative regression came from prepending into a FIXED window).

    FULL coverage, not gap-only: the gap-only guard treated a provision as covered when
    ANY of its chunks was in the pool — so "time limit for SCN u/s 73" retrieved §73(8)
    (payment consequences), the guard said '§73 present', and the time-limit chunks
    §73(2)/(10) never became candidates. Sections are small (4-35 chunks), so handing
    the whole named provision to the cross-encoder is cheap and lets the right
    subsection win on relevance."""
    secs = list(getattr(qa, "sections", []) or [])
    rules = list(getattr(qa, "rules", []) or [])
    if not (secs or rules):
        return hits, 0
    try:
        from ..config import get_settings
        from ..graph import canon_ref, get_graph
        from ..vectorstore import get_store
        per_node = int(get_settings().p("retrieval", "named_provision_per_node", default=32))
        keys = [canon_ref(f"section {s}") for s in secs] + [canon_ref(f"rule {r}") for r in rules]
        have = {h.chunk.chunk_id for h in hits}
        graph = get_graph()
        store = get_store()
        extra: list[RetrievalHit] = []
        for key in keys:
            ids, sub = _graph_ids_for(graph, key, per_node=per_node)
            new_ids = [c for c in ids if c not in have]
            if new_ids:
                extra.extend(_prefer_subsection(store, new_ids, sub))
        if not extra:
            return hits, 0
        return extra + hits, len(extra)
    except Exception as e:
        log.debug("named-provision fetch skipped: %s", e)
        return hits, 0


def _ensure_named_present(qa, hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Named-section precision (1.4): when the query named a section/rule but NO exact
    match survived into the final context (the u/s74 -> §75 miss), reserve one slot for it
    — replace the lowest-scored kept hit with the exact-named chunk from the graph. We do
    NOT force it to rank 0: a tangential mention must not hijack the lead; presence in
    context + names_top_provision's confidence floor is what matters. No-op when nothing is
    named, an exact match is already present, or the graph lacks the node (logged)."""
    if qa is None:
        return hits
    secs = set(getattr(qa, "sections", []) or [])
    rules = set(getattr(qa, "rules", []) or [])
    if not (secs or rules):
        return hits
    try:
        from .reranker import _ref_level
        if any(_ref_level(h.chunk, secs, rules) == 2 for h in hits):
            return hits  # exact named provision already in context
        from ..graph import canon_ref, get_graph
        from ..vectorstore import get_store
        keys = [canon_ref(f"section {s}") for s in secs] + [canon_ref(f"rule {r}") for r in rules]
        graph = get_graph()
        store = get_store()
        have = {h.chunk.chunk_id for h in hits}
        candidates: list = []
        for key in keys:
            ids, sub = _graph_ids_for(graph, key)
            fetch = [c for c in ids if c not in have]
            if fetch:
                candidates.extend(_prefer_subsection(store, fetch, sub))
        if not candidates:
            if not any(_graph_ids_for(graph, k)[0] for k in keys):
                # The named-fetch guarantee depends on the graph; a missing node silently
                # disables it. WARN (not debug) so corpus/graph gaps are visible.
                log.warning("named provision %s has no graph node; precision guarantee inactive", keys)
            return hits
        extra = candidates[:1]
        if not hits:
            return extra
        # replace the lowest-scored kept hit so the context size is unchanged
        keep = sorted(hits, key=lambda h: float(h.score), reverse=True)[:-1]
        # graph-fetched hits carry score=0.0 (qdrant scroll has no score) — without a
        # real score the context trimmer's relevance floor (context_min_rel × top)
        # evicted the reserved chunk right back OUT of generation. Inherit the replaced
        # hit's score so the reservation actually survives into the answer context.
        floor_score = min(float(h.score) for h in hits)
        for e in extra:
            if float(e.score) <= 0.0:
                e.score = floor_score
        return keep + extra
    except Exception as e:
        log.debug("named-present reservation skipped: %s", e)
        return hits


def retrieve(
    query: str,
    flt: Any,
    budget: Optional[QueryBudget] = None,
    *,
    deep: bool = False,
    qa: Any = None,
) -> list[RetrievalHit]:
    """Unified retrieval entrypoint — the single budget-scaled core both the fast
    path and the (future) hierarchical controller call.

    deep=False : standard hybrid → ColBERT → cross-encoder → small-to-big → diversify
                 (the provision / procedural path).
    deep=True  : adds cross-reference expansion — decompose into sub-queries,
                 batched rerank each, fetch every named provision, 2-hop graph
                 expand, then a final full-query rerank + per-provision diversity cap
                 (the multi_hop path). Requires `qa` (uses qa.sections/rules +
                 decompose(qa)).

    `budget` is accepted for the controller (T9) and currently unused on the
    single-pass paths.
    """
    cfg = get_settings()
    rerank_q = augment_query(query)

    if not deep:
        hits = hybrid_retrieve(query, flt)
        # Guarantee a NAMED provision is FULLY in the candidate pool: "time limit under
        # §73" must not miss §73(2)/(10) because hybrid recall surfaced only §73(8).
        # Graph-fetch every chunk of the named provisions, PREPEND them, and widen the
        # rerank window by the same count (score everything, displace nothing) — the
        # cross-encoder + section boost decide final order. No-op when nothing is
        # named / graph is empty.
        n_named = 0
        if qa is not None and cfg.p("retrieval", "named_provision_fetch", default=False):
            hits, n_named = _merge_named_provisions(qa, hits)
        # case-law leg: when the query ASKS for judicial treatment ("case law on
        # blocked credit u/s 17(5)"), fetch the cases citing the named provisions
        # as rerank candidates — same score-everything-displace-nothing contract
        # as the named fetch. Dense recall alone rarely surfaces the right
        # judgment: headnotes paraphrase facts, not the statute's words.
        if _CASELAW_Q.search(query):
            extra = _case_law_hits(sorted(_named_keys(qa)), cfg)
            have = {h.chunk.chunk_id for h in hits}
            extra = [e for e in extra if e.chunk.chunk_id not in have]
            if extra:
                hits = extra + hits
                n_named += len(extra)
        hits = colbert_rerank(rerank_q, hits)
        base_cand = int(cfg.p("retrieval", "rerank_candidates", default=12))
        ranked = _reference_preference(
            rerank(query, hits, candidates=base_cand + n_named))
        expanded = expand_to_parents(ranked)

        if cfg.p("retrieval", "diversify_standard", default=True):
            top_n = cfg.p("retrieval", "rerank_top_n", default=6)
            if cfg.p("retrieval", "mmr", default=False):
                lam = float(cfg.p("retrieval", "mmr_lambda", default=0.5))
                expanded = mmr_select(expanded, k=top_n, lam=lam)
            else:
                expanded = _diversify(expanded, max_per=3, limit=top_n,
                                      named_keys=_named_keys(qa))
        expanded = _ensure_named_present(qa, expanded)
        return expanded

    # --- deep=True: multi_hop cross-reference expansion ---
    if qa is None:
        raise ValueError("deep=True retrieval requires the QueryAnalysis `qa`")

    from ..graph import canon_ref, get_graph, provision_key
    from ..query.decompose import decompose
    from ..vectorstore import get_store
    from .reranker import rerank_batched

    top_n = cfg.p("retrieval", "rerank_top_n", default=6)
    # Rerank each sub-query on ITS OWN pool and keep its best few, so the most-
    # retrieved provision can't fill every slot and starve the others.
    subs = list(decompose(qa))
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
    # GUARANTEE every explicitly named provision is FULLY covered: fetch ALL its
    # chunks from the graph node map (a weak sub-query otherwise retrieves noise, and
    # a partial fetch retrieves the wrong SUBSECTION — the '§73 time limit → §73(8)'
    # miss). The final full-query rerank scores the whole pool, so extra candidates
    # cost cross-encoder pairs, not precision.
    named_per_node = int(cfg.p("retrieval", "named_provision_per_node", default=32))
    named = [canon_ref(f"section {s}") for s in qa.sections]
    named += [canon_ref(f"rule {r2}") for r2 in qa.rules]
    for key in named:
        ids, sub = _graph_ids_for(graph, key, per_node=named_per_node)
        for nh in _prefer_subsection(get_store(), [c for c in ids if c not in picked], sub):
            picked.setdefault(nh.chunk.chunk_id, nh)
    # graph expansion: from each named/seed provision, pull cross-referenced chunks.
    # seed graph expansion with BASE section keys — subsection keys ('s9(5)') have no
    # node, so they'd expand to nothing; 's9' pulls the real cross-reference edges.
    named_bases = {(_SUBKEY.match(k).group(1) if _SUBKEY.match(k) else k) for k in named}
    seeds = list({provision_key(h.chunk) for lst in sub_tops for h in lst[:2]} | named_bases)
    hops = cfg.p("retrieval", "graph_hops", default=2)
    new_ids = [cid for cid in graph.neighbors(seeds, hops=hops) if cid not in picked]
    for nh in get_store().get_by_ids(new_ids[:20]):
        picked.setdefault(nh.chunk.chunk_id, nh)
    # case-law leg: the statute graph above never reaches judgments; pull the
    # cases citing the seed set too (anchor-intersection ranked — a case citing
    # several seed provisions outranks a hub case citing one), so a multi-hop
    # answer can lean on the judgment interpreting the provisions it traverses.
    for ch_hit in _case_law_hits(sorted(seeds), cfg):
        picked.setdefault(ch_hit.chunk.chunk_id, ch_hit)
    # final rerank against the FULL query — score the WHOLE picked pool (the named
    # full-provision fetch can exceed the default candidate window; truncating it
    # would silently drop the guaranteed chunks) — then cap per provision so the
    # answer spans every named provision instead of repeating the dominant one.
    pool = list(picked.values())
    ranked = _reference_preference(rerank(rerank_q, pool,
                    top_n=cfg.p("retrieval", "rerank_candidates", default=20),
                    candidates=len(pool)))
    final = _diversify(expand_to_parents(ranked), max_per=2,
                       limit=max(top_n, len(sub_tops)), named_keys=_named_keys(qa))
    return final
