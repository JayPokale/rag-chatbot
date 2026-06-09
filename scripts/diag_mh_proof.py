"""Gap-3 proof: the §16 <-> Rule42 <-> §17 query routes multi_hop and the retrieved
hits + citations span all three provisions. Graph bootstrapped in-process (as the API
does at startup). Off snapshot, HyDE off (deterministic), LLM-free."""
import os
os.environ.setdefault("QDRANT_URL", "")
os.environ.setdefault("QDRANT_PATH", "/tmp/qdrant_eval")
os.environ["HYDE_ENABLED"] = "false"

from gst_rag.vectorstore import get_store
from gst_rag.graph import get_graph, provision_key
from gst_rag.query import understand, route
from gst_rag.query.decompose import decompose
from gst_rag.pipeline import _retrieve_for_route
from gst_rag.citations import resolve_citations

store = get_store(); g = get_graph()
print(f"graph bootstrap: replayed {g.replay(store.iter_chunks())} chunks, node_count={g.node_count()}")

PROBES = [
    "How does section 16 relate to the apportionment of credit under Rule 42 and the exclusions in section 17?",
    "What conditions must be satisfied to claim input tax credit under section 16?",   # single -> provision
    "What is the GST rate on restaurant food services?",                               # -> rate
    "Under what circumstances can the electronic credit ledger be blocked under Rule 86A?",  # single -> provision
]
for q in PROBES:
    qa = understand(q); r = route(qa)
    print(f"\n===== route={r.value:10} :: {q}")
    if r.value not in ("multi_hop",):
        continue
    print("  decompose:", decompose(qa))
    hits, _ = _retrieve_for_route(qa, r)
    provs = []
    for h in hits:
        pk = provision_key(h.chunk)
        provs.append(pk)
        print(f"   prov={pk:8} {h.source:7} score={h.score:.3f} {h.chunk.parent_section_path}")
    cites = resolve_citations("Based on the context [1][2][3][4][5][6].", hits)
    print("  citations:", [c.label for c in cites])
    pset = set(provs)
    print(f"  provisions in hits: {sorted(pset)}")
    want = {"s16", "r42", "s17"}
    print(f"  SPANS §16 + Rule42 + §17 (namespaced {want}): {want.issubset(pset)}")
