"""Permanently remove a document's embeddings from the vector store.

Usage:
  list everything:            python scripts/remove_doc.py --list
  delete by file (in data/raw): python scripts/remove_doc.py data/raw/rules.pdf
  delete by doc_id:           python scripts/remove_doc.py --doc-id acts-26617aa42152

File mode = single process: run with the SERVER STOPPED. The deletion is flushed to
disk on close(), so it is permanent. Also delete the source file from data/raw if you
don't want it re-ingested on the next full ingest.
"""
from __future__ import annotations

import sys
from pathlib import Path

from gst_rag.vectorstore import get_store


def _resolve_doc_id(arg: str) -> str:
    if arg.startswith("--doc-id="):
        return arg.split("=", 1)[1]
    p = Path(arg)
    if p.is_file():
        # recompute the deterministic doc_id from the file's content
        from gst_rag.ingestion.parser import parse
        from gst_rag.ingestion.metadata_extractor import extract_meta

        return extract_meta(parse(p), p.name).doc_id
    return arg  # treat as a raw doc_id


def main() -> None:
    args = sys.argv[1:]
    store = get_store()
    try:
        if not args or args[0] == "--list":
            docs = sorted(store.list_documents(), key=lambda d: d.get("doc_id") or "")
            print(f"{'chunks':>7}  doc_id                       title")
            for d in docs:
                print(f"{d['chunks']:>7}  {(d['doc_id'] or ''):<28} {(d.get('title') or '')[:55]}")
            print(f"\n{len(docs)} document(s), {sum(d['chunks'] for d in docs)} chunks total")
            return

        doc_id = _resolve_doc_id(args[0])
        n = store.delete_document(doc_id)
        print(f"deleted {n} chunks for doc_id={doc_id}")
        if n == 0:
            print("(nothing matched — check `--list` for exact doc_ids)")
    finally:
        store.close()  # flush deletion to disk (file mode)


if __name__ == "__main__":
    main()
