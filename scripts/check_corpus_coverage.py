"""Corpus + graph coverage check (plan 1.5).

For each load-bearing provision, verify BOTH:
  (a) chunks exist in the statute index (provision_key present in iter_chunks), and
  (b) the graph has a node for it (chunk_ids_for non-empty) — the named-provision fetch
      guarantee runs through the graph, so a store hit alone isn't enough.

Exit 1 if any provision is missing from either, so it can gate CI / re-ingest work.

Usage: python scripts/check_corpus_coverage.py
"""
from __future__ import annotations

import sys

# Provisions the answer quality depends on (from qa_results.md + the concept-anchor table).
SECTIONS = ["7", "9", "10", "16", "17", "22", "23", "24", "25", "27", "31", "34",
            "37", "39", "47", "49", "50", "51", "52", "54", "73", "74", "74A", "75",
            "122", "132"]
RULES = ["9", "14A", "36", "42", "53", "58", "61", "62", "66", "67", "80", "87", "89", "142"]


def main() -> int:
    from gst_rag.graph import canon_ref, get_graph, provision_key
    from gst_rag.vectorstore import get_store

    store = get_store()
    graph = get_graph()
    if store.count() == 0:
        print("store is empty — ingest the corpus first (nothing to check)")
        return 1

    # The in-memory graph is populated at ingest / API startup, not in a standalone script.
    # Replay it from the store so the graph-coverage column is meaningful (mirrors the API's
    # _bootstrap_graph fallback). No-op when a real Neo4j is already connected.
    if not getattr(graph, "connected", False):
        try:
            graph.replay(store.iter_chunks())
        except Exception as e:
            print(f"(graph replay failed: {e} — graph column may read low)")

    # Build the set of provision keys actually present in the index.
    present: set[str] = set()
    for ch in store.iter_chunks():
        k = provision_key(ch)
        if k:
            present.add(k)

    rows = []
    missing = []
    for label, kind in [(s, "section") for s in SECTIONS] + [(r, "rule") for r in RULES]:
        key = canon_ref(f"{kind} {label}")
        in_store = key in present
        in_graph = bool(graph.chunk_ids_for([key]))
        ok = in_store and in_graph
        rows.append((f"{kind} {label}", key, in_store, in_graph, ok))
        if not ok:
            missing.append(f"{kind} {label} (store={in_store} graph={in_graph})")

    w = max(len(r[0]) for r in rows)
    print(f"{'provision':<{w}}  key      store  graph  ok")
    for name, key, s, g, ok in rows:
        print(f"{name:<{w}}  {key:<7}  {'Y' if s else '.':^5}  {'Y' if g else '.':^5}  "
              f"{'OK' if ok else 'MISS'}")

    if missing:
        print(f"\n{len(missing)} provision(s) missing — user must supply/re-ingest source docs:")
        for m in missing:
            print(f"  - {m}")
        return 1
    print("\nAll load-bearing provisions covered ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
