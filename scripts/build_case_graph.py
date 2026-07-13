"""Build case_graph.json: the provision -> citing-cases index for the case-law leg.

Scrolls the REFERENCE qdrant (the ~17.7k-case index), extracts every GST provision
each case cites (act-namespaced; Customs/Income-tax/CrPC refs dropped), and writes
one JSON the API loads at first use. Run ONCE after (re)ingesting cases; retrieval
is inert without it and picks it up on next restart — no reingest needed.

Usage (server):
    QDRANT_PATH_REF=/path/to/qdrant_data_cases python scripts/build_case_graph.py [out.json]

Default output: next to the reference qdrant (see case_graph.default_path).
~417k chunks scroll + regex: a few minutes, one-time.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gst_rag.graph.case_graph import CaseGraph, default_path, extract_provision_keys
from gst_rag.vectorstore import get_ref_store


def main() -> None:
    store = get_ref_store()
    if store is None:
        sys.exit("QDRANT_PATH_REF is not set (or the index is unavailable) — "
                 "point it at the case-law qdrant directory.")
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_path()

    cases: dict[str, dict] = {}
    n_chunks = 0
    for ch in store.iter_chunks():
        n_chunks += 1
        rec = cases.setdefault(ch.doc_id, {"title": ch.meta.title, "_chunks": [], "cites": set()})
        rec["_chunks"].append((ch.chunk_index, ch.chunk_id))
        rec["cites"] |= extract_provision_keys(ch.text or "")
        if n_chunks % 50_000 == 0:
            print(f"  ... {n_chunks} chunks / {len(cases)} cases")

    # finalize: chunks headnote-first (chunk_index order), cites as sorted lists
    top = Counter()
    for rec in cases.values():
        rec["chunks"] = [cid for _i, cid in sorted(rec.pop("_chunks"))]
        rec["cites"] = sorted(rec["cites"])
        top.update(rec["cites"])

    g = CaseGraph(cases)
    g.save(out_path)
    print(f"\n{n_chunks} chunks -> {g.n_cases()} cases, {g.n_edges()} citation edges")
    print(f"wrote {out_path} ({out_path.stat().st_size // 1024} KB)")
    print("top-cited provisions:")
    for key, n in top.most_common(15):
        print(f"  {key:>12}  {n}")


if __name__ == "__main__":
    main()
