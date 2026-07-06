"""Cross-encoder reranker (bge-reranker-v2-m3). High-precision second pass.

Graceful degradation: without the model, keep fusion order (no-op) but trim to N.
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from typing import Optional

from ..config import get_settings
from ..logging_utils import get_logger
from ..schema import RetrievalHit

_PREDICT_LOCK = threading.Lock()

log = get_logger("reranker")

# A query that names a section/rule ("conditions under section 16", "u/s 17(5)")
# should rank the *actual* §16 text above chunks that merely cross-reference it
# (e.g. the §20 ISD clause "...subject to the same conditions as ... section 16").
# Capture the SUBSECTION too ("section 9(5)" -> "9(5)", "u/s 17(5)" -> "17(5)"). The old
# regex stopped at the section number, so "section 9(5)" boosted §9(3)/(4)/(5) equally and
# the cross-encoder's sub-order (which favours phrase overlap) could keep §9(4) over the
# asked-for §9(5). The breadcrumb path is section-level ("Chapter III > Section 9"); the
# subsection marker ("(5)") leads the chunk text, so match it there for an EXACT lift.
# Typo-tolerant "section" word (fix A) — mirrors understanding._SECW so a misspelled
# section ref ("secton 17(5)") still drives the rerank boost. High-precision: "sec" + a
# listed suffix + number, so "second"/"sector"/"secure" can't false-match.
_SECW = r"(?:u/s\.?|sec(?:tions?|toins?|itons?|tons?|tins?)?\.?)"
_SEC_Q = re.compile(rf"\b{_SECW}\s*(\d+[A-Z]?(?:\([0-9a-z]+\))*)", re.I)
_RULE_Q = re.compile(r"\brule\s*(\d+[A-Z]?(?:\([0-9a-z]+\))*)", re.I)
_SPLIT_REF = re.compile(r"(\d+[A-Z]?)(\(.+\))?$")


def _query_refs(query: str) -> tuple[set[str], set[str]]:
    secs = {m.group(1).upper() for m in _SEC_Q.finditer(query)}
    rules = {m.group(1).upper() for m in _RULE_Q.finditer(query)}
    return secs, rules


_QUERY_ACT = re.compile(r"\b(igst|integrated goods|utgst|union territory goods|"
                        r"compensation cess|compensation to states)\b", re.I)


def _query_act(query: str) -> str:
    """Which Act the query targets. CGST is the default — an unqualified 'section 12'
    means CGST §12, never IGST §12 (the compendium holds both and they used to collide)."""
    m = _QUERY_ACT.search(query or "")
    if not m:
        return ""
    tok = m.group(1).lower()
    if tok.startswith(("igst", "integrated")):
        return "igst:"
    if tok.startswith(("utgst", "union")):
        return "utgst:"
    return "comp:"


def _ref_level(chunk, secs: set[str], rules: set[str], act: str = "") -> int:
    """How well a chunk matches a query's section/rule refs.
    2 = exact (section matches AND, if a subsection was asked, the chunk text leads with it,
        or no subsection was asked); 1 = right section/rule but a different subsection;
    0 = no match. Lets an exact §9(5) out-rank a sibling §9(4) under the same boost pass.
    `act` is the query's target Act namespace ('' = CGST): a chunk from a DIFFERENT Act
    never gets the exact-match boost — 'time of supply section 12' must lift CGST §12,
    not IGST §12 (place of supply)."""
    from ..graph import act_ns
    path = chunk.parent_section_path or ""
    if act_ns(path) != act:
        return 0
    # Chunk text leads with a breadcrumb ("[Chapter III > Section 9] (5) ...") — strip it so
    # the subsection marker "(5)" is at the front and startswith() can identify the EXACT
    # sub-clause (§9(5) vs its near-identical sibling §9(4)).
    text = re.sub(r"^\s*\[[^\]]*\]\s*", "", (chunk.text or "").lstrip())
    best = 0
    for kind, refs in (("Section", secs), ("Rule", rules)):
        for r in refs:
            m = _SPLIT_REF.match(r)
            if not m:
                continue
            base, sub = m.group(1), m.group(2)
            if not re.search(rf"\b{kind} {re.escape(base)}\b", path):
                continue
            if sub and not text.startswith(sub):
                best = max(best, 1)          # correct section, a DIFFERENT subsection asked
            else:
                best = max(best, 2)          # exact subsection, or section-level ref
    return best


@lru_cache
def _model():
    # sentence-transformers CrossEncoder: fast tokenizer, robust across
    # transformers versions (FlagReranker's slow-tokenizer path breaks on 5.x).
    # Device: AUTO by default — CUDA when available (CPU cross-encode is the dominant
    # query latency; on an H100 the GPU cuts the rerank stage from tens of seconds to
    # sub-second), CPU otherwise, and CPU is ALWAYS the fallback when the CUDA load
    # fails (small/full GPUs OOM — e.g. a 5.6GB laptop card or a co-tenant LLM holding
    # the H100). Force with RERANK_DEVICE=cpu|cuda; length with RERANK_MAX_LENGTH
    # (legal chunks are short, first ~256 tokens decide relevance).
    import os

    try:
        from sentence_transformers import CrossEncoder  # type: ignore
    except Exception as e:
        log.warning("reranker unavailable (sentence-transformers import failed: %s); "
                    "using fusion order only", e)
        return None
    model_name = get_settings().rerank_model
    maxlen = int(os.getenv("RERANK_MAX_LENGTH", "200"))
    device = os.getenv("RERANK_DEVICE", "").strip()
    if not device:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    # Try the configured device, then fall back to CPU. A silent None here (the old
    # behavior) collapses the pipeline to raw fusion order with NO section boost — the
    # quality cliff that hid behind a bare `except`. On this 5.6GB GPU a second process
    # (ingest / a parallel query) can exhaust VRAM and CUDA-OOM the load; CPU still works.
    for dev in [device] + (["cpu"] if device != "cpu" else []):
        try:
            return CrossEncoder(model_name, device=dev, max_length=maxlen)
        except Exception as e:
            log.warning("reranker load on %s failed (%s)%s", dev, e,
                        "; retrying on cpu" if dev != "cpu" else "; fusion order only")
    return None


def ready() -> bool:
    """True when the real cross-encoder loaded. Forces a lazy load — call
    only from health/startup checks, not the hot path."""
    return _model() is not None


def rerank(query: str, hits: list[RetrievalHit], top_n: Optional[int] = None,
           candidates: Optional[int] = None) -> list[RetrievalHit]:
    s = get_settings()
    top_n = top_n or s.p("retrieval", "rerank_top_n", default=6)
    if not hits:
        return []
    model = _model()
    if model is None:
        return hits[:top_n]
    # Scoring every fusion candidate with a 568M cross-encoder is the main query
    # latency (esp. on CPU). The RRF fusion already orders well, so only rerank the
    # strongest `rerank_candidates` — the rest never make top_n anyway. 12 keeps the
    # top_n=6 cut well-supplied while cutting CPU rerank time vs the old 16.
    # `candidates` overrides the window: retrieval widens it by the number of
    # named-provision chunks it prepended, so graph-guaranteed chunks are scored
    # WITHOUT displacing hybrid candidates out of the window.
    cand = candidates or int(os.getenv("RERANK_CANDIDATES",
                                       str(s.p("retrieval", "rerank_candidates", default=12))))
    pool = hits[:cand]
    pairs = [(query, h.chunk.text) for h in pool]
    with _PREDICT_LOCK:
        scores = model.predict(pairs)
    rescored = [
        RetrievalHit(chunk=h.chunk, score=float(sc), source="rerank", origin=h.origin)
        for h, sc in zip(pool, scores)
    ]
    # Section/rule-aware boost: if the query cites a section, lift chunks whose
    # breadcrumb path is that exact section by one score tier (the full candidate
    # spread), so the cited provision out-ranks chunks that only reference it. Done
    # before the top_n trim so a strong match buried mid-pool still surfaces.
    secs, rules = _query_refs(query)
    act = _query_act(query)
    if (secs or rules) and rescored:
        vals = [h.score for h in rescored]
        lo, hi = min(vals), max(vals)
        spread = (hi - lo) or 1.0
        for h in rescored:
            lvl = _ref_level(h.chunk, secs, rules, act)
            if lvl == 2:
                # Exact section/subsection citation = high-precision intent — DOMINATE every
                # non-exact chunk (pin above the pool), keeping raw order among multiple exacts.
                # A spread-relative nudge is too weak when near-duplicate siblings (§9(4)≈§9(5))
                # compress the cross-encoder scores, letting the wrong subsection win.
                h.score = hi + spread + (h.score - lo)
            elif lvl == 1:                   # right section but a DIFFERENT subsection asked
                h.score += spread * 0.15     # small nudge only; must stay below the exact match

    # Authority+recency boost: act > rule > notification > circular > faq.
    # Nudge is intentionally SMALLER than the section boost so an exact section
    # match always wins. Gated by config; default off.
    if get_settings().p("retrieval", "authority_boost", default=False) and rescored:
        _AUTHORITY = {"act": 4, "rule": 3, "notification": 2, "circular": 1, "faq": 0}
        vals = [h.score for h in rescored]
        total_spread = (max(vals) - min(vals)) or 1.0
        nudge_unit = total_spread * 0.1  # 10% of spread = well below section-boost
        import datetime
        today = datetime.date.today()
        for h in rescored:
            dt = h.chunk.meta.document_type.value if h.chunk.meta else "circular"
            tier = _AUTHORITY.get(dt, 0)
            h.score += tier * nudge_unit

    rescored.sort(key=lambda x: x.score, reverse=True)
    from .calibration import calibrate, enabled as _calib_on
    if _calib_on():
        for h in rescored:
            h.score = calibrate(h.score)
    return rescored[:top_n]


def rerank_batched(
    sub_queries: list[tuple[str, list[RetrievalHit]]],
    top_n_per_sub: int = 3,
) -> list[list[RetrievalHit]]:
    """Batched cross-encoder rerank for multi_hop sub-queries (4.8).

    Builds ALL (query, chunk) pairs in one CrossEncoder.predict call instead of N
    serial calls, then splits scores back per sub-query. Falls back to serial rerank
    on any error. Preserves per-sub-query top-N semantics so one provision can't fill
    all slots.

    Returns a list of ranked hit lists, one per sub-query.
    """
    if not sub_queries:
        return []
    model = _model()
    if model is None or not get_settings().p("retrieval", "batched_rerank", default=True):
        return [rerank(q, hits, top_n=top_n_per_sub) for q, hits in sub_queries]

    try:
        cand = int(os.getenv("RERANK_CANDIDATES",
                             str(get_settings().p("retrieval", "rerank_candidates", default=12))))
        # build (query, chunk) pairs for all sub-queries, tracking per-sub offsets
        all_pairs: list[tuple[str, str]] = []
        offsets: list[tuple[int, int, list[RetrievalHit]]] = []  # (start, end, pool)
        for q, hits in sub_queries:
            pool = hits[:cand]
            start = len(all_pairs)
            all_pairs.extend((q, h.chunk.text) for h in pool)
            offsets.append((start, len(all_pairs), pool))

        if not all_pairs:
            return [[] for _ in sub_queries]

        with _PREDICT_LOCK:
            all_scores = model.predict(all_pairs)
        results = []
        for (start, end, pool), (q, _) in zip(offsets, sub_queries):
            scores = all_scores[start:end]
            rescored = [
                RetrievalHit(chunk=h.chunk, score=float(sc), source="rerank", origin=h.origin)
                for h, sc in zip(pool, scores)
            ]
            secs, rules = _query_refs(q)
            act = _query_act(q)
            if (secs or rules) and rescored:
                # mirror the serial rerank section-boost (was a NameError on _matches_ref,
                # which silently forced the serial fallback on every named multi_hop query):
                # exact section+subsection DOMINATES the pool; right-section-wrong-subsection
                # gets a small nudge below it.
                vals = [h.score for h in rescored]
                lo, hi = min(vals), max(vals)
                spread = (hi - lo) or 1.0
                for h in rescored:
                    lvl = _ref_level(h.chunk, secs, rules, act)
                    if lvl == 2:
                        h.score = hi + spread + (h.score - lo)
                    elif lvl == 1:
                        h.score += spread * 0.15
            rescored.sort(key=lambda x: x.score, reverse=True)
            from .calibration import calibrate, enabled as _calib_on
            if _calib_on():
                for h in rescored:
                    h.score = calibrate(h.score)
            results.append(rescored[:top_n_per_sub])
        return results
    except Exception as e:
        log.warning("batched rerank failed (%s), falling back to serial", e)
        return [rerank(q, hits, top_n=top_n_per_sub) for q, hits in sub_queries]
