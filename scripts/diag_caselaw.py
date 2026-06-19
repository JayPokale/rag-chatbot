"""Diagnostic: why case-law queries abstain. Shows raw rerank scores vs the
reference_weight-demoted scores, and confidence computed each way."""
import os, sys, time
sys.path.insert(0, os.getcwd())

from gst_rag.query.understanding import understand as analyze
from gst_rag.query.router import route
from gst_rag.retrieval.hybrid import hybrid_retrieve
from gst_rag.retrieval.reranker import rerank, ready as rerank_ready
from gst_rag.retrieval.core import _reference_preference
from gst_rag.llm.confidence import score_confidence, should_abstain
from gst_rag.vectorstore.qdrant_store import active_filter
from gst_rag.config import get_settings

QUERIES = [
    "Is SIM card sale a supply of goods or service?",
    "Landmark rulings on classification of food products?",
]

thr = get_settings().confidence_threshold
w = get_settings().p("retrieval", "reference_weight", default=0.85)
print(f"threshold={thr}  reference_weight={w}  reranker_ready={rerank_ready()}", flush=True)

for q in QUERIES:
    qa = analyze(q); r = route(qa)
    flt = active_filter(as_of=qa.as_of, doc_types=None)
    print(f"\n>>> {q!r}  route={r.value}", flush=True)
    t = time.time()
    pool = hybrid_retrieve(q, flt)
    n_ref = sum(1 for h in pool if getattr(h, "origin", "primary") == "reference")
    print(f"    POOL: {len(pool)} total, {n_ref} reference(case) hits  "
          f"({'CASE INDEX EMPTY/NOT LOADED!' if n_ref == 0 else 'case index OK'})", flush=True)
    ranked = rerank(q, pool)                       # RAW rerank, no demotion
    demoted = _reference_preference(ranked)        # statute-first demotion applied
    print(f"    pool={len(pool)} ranked={len(ranked)} took {time.time()-t:.0f}s", flush=True)
    conf_raw = score_confidence(ranked, reranked=True)
    conf_dem = score_confidence(demoted, reranked=True)
    print(f"    confidence RAW={conf_raw} (abstain={should_abstain(conf_raw)})  "
          f"DEMOTED={conf_dem} (abstain={should_abstain(conf_dem)})", flush=True)
    print("    top RAW hits:", flush=True)
    for h in ranked[:6]:
        o = getattr(h, "origin", "primary")
        print(f"      [{o:9}] {h.score:.4f}  {(h.chunk.text or '')[:64].strip()!r}", flush=True)
