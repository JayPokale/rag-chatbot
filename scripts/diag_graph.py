"""Gap-3 Step 2: can the cross-ref graph actually pull §16 + §17 chunks? Bootstrap
the in-memory graph from the snapshot store (as the API does) and probe node keys
+ neighbors. Read-only, off /tmp/qdrant_eval."""
import os, itertools
os.environ.setdefault("QDRANT_URL", "")
os.environ.setdefault("QDRANT_PATH", "/tmp/qdrant_eval")

from gst_rag.vectorstore import get_store
from gst_rag.graph import get_graph

store = get_store(); g = get_graph()
n = g.replay(store.iter_chunks())
print(f"replayed {n} chunks -> node_count={g.node_count()}  nodes_with_chunk={len(g._node_chunk)}")

def sample_node_key(pred, label):
    for ch in store.iter_chunks():
        if pred(ch):
            print(f"  {label}: node_key={g._node_key(ch)!r} "
                  f"meta.section_number={ch.meta.section_number!r} rule={ch.meta.rule_number!r} "
                  f"path={ch.parent_section_path}")
            return
    print(f"  {label}: NOT FOUND")

print("\n-- what node key do the target chunks get? --")
sample_node_key(lambda c: "Section 16" in (c.parent_section_path or "") and "entitled to the credit" in (c.text or "").lower(), "§16 chunk")
sample_node_key(lambda c: "motor vehicles for transportation of persons" in (c.text or "").lower(), "§17(5) chunk")
sample_node_key(lambda c: "Rule 42" in (c.parent_section_path or ""), "Rule 42 chunk")

print("\n-- are section/rule keys mapped to chunks? --")
for k in ["16", "17", "17(5)", "42", "16(2)", "rule 42", "73"]:
    print(f"  _node_chunk[{k!r}] present: {k in g._node_chunk}")

print("\n-- neighbors() probe --")
for seeds in (["16"], ["17"], ["42"], ["73"]):
    print(f"  neighbors({seeds}) -> {len(g.neighbors(seeds))} chunk_ids")

print("\nsample node_chunk keys:", list(itertools.islice(g._node_chunk.keys(), 25)))
