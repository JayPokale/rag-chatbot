"""Gap-2 recall audit across ALL golden answer items. LLM-free (HyDE off), run off
the static snapshot. For each item: rank of the gold (hit_match) chunk in fused,
and in rerank at top_n=6 / 10 and candidates=20 / 40 — so we can see whether a
rerank-ceiling change actually buys recall, and which 'misses' are gold-phrase or
routing artifacts rather than retrieval deficits."""
import os, re, yaml
os.environ["HYDE_ENABLED"] = "false"
os.environ.setdefault("QDRANT_URL", "")
os.environ.setdefault("QDRANT_PATH", "/tmp/qdrant_eval")

from gst_rag.embeddings import get_embedder
from gst_rag.vectorstore import get_store
from gst_rag.vectorstore.qdrant_store import active_filter
from gst_rag.retrieval.hybrid import _rrf
from gst_rag.retrieval import rerank, expand_to_parents
from gst_rag.query import understand, route

def norm(s): return re.sub(r"\s+", " ", (s or "").lower()).strip()
def hay(ch): return norm(" ".join([ch.parent_section_path or "", ch.text or "", ch.parent_text or ""]))
def rank_of(hits, toks):
    for i, h in enumerate(hits, 1):
        hh = hay(h.chunk)
        if any(norm(t) in hh for t in toks):
            return i
    return None

emb = get_embedder(); store = get_store()
print(f"backend={store.backend} count={store.count()}")
items = yaml.safe_load(open("tests/eval/golden.yaml"))["items"]
items = [it for it in items if it["expected_behavior"] == "answer" and it["expected_route"] != "rate"]

hdr = f"{'id':26}{'route':11}{'fused':6}{'rr@6/20':8}{'rr@10/20':9}{'rr@6/40':8}{'rr@10/40':9}"
print(hdr); print("-"*len(hdr))
miss6_20 = miss6_40 = 0
for it in items:
    qa = understand(it["question"]); r = route(qa)
    toks = it.get("hit_match") or it.get("must_cite") or []
    flt = active_filter(as_of=qa.as_of)
    dv = emb.encode_dense([qa.normalized])[0]; sv = emb.encode_sparse([qa.normalized])[0]
    fused = _rrf([store.search_dense(dv, 60, flt), store.search_sparse(sv, 60, flt)])
    f_rank = rank_of(fused, toks)
    # rerank uses internal candidate cap via RERANK_CANDIDATES env; sweep it
    def rr(cands, top_n):
        os.environ["RERANK_CANDIDATES"] = str(cands)
        return rank_of(expand_to_parents(rerank(qa.normalized, fused, top_n=top_n)), toks)
    r6_20, r10_20, r6_40, r10_40 = rr(20,6), rr(20,10), rr(40,6), rr(40,10)
    miss6_20 += (r6_20 is None); miss6_40 += (r6_40 is None)
    def c(x): return str(x) if x is not None else "MISS"
    print(f"{it['id']:26}{r.value:11}{c(f_rank):6}{c(r6_20):8}{c(r10_20):9}{c(r6_40):8}{c(r10_40):9}")
print(f"\nMISS@(top6,cand20)={miss6_20}/{len(items)}   MISS@(top6,cand40)={miss6_40}/{len(items)}")
