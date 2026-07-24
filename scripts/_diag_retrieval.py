"""Throwaway retrieval diagnostic: index counts, embedder realness, and what a
statute query actually returns. Run with QDRANT_PATH (+ optional QDRANT_PATH_REF)."""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from gst_rag.vectorstore import get_store, get_ref_store  # noqa: E402
from gst_rag.embeddings import get_embedder  # noqa: E402
from gst_rag.retrieval.hybrid import hybrid_retrieve  # noqa: E402

print("statute chunks:", get_store().count())
r = get_ref_store()
print("cases chunks:", r.count() if r else "none (QDRANT_PATH_REF unset)")

e = get_embedder()
print("embedder real:", e.is_real, "| model:", e.model_name)

q = "conditions for input tax credit under section 16"
print("\nquery:", q)
for h in hybrid_retrieve(q, None)[:6]:
    origin = getattr(h, "origin", "primary")
    path = (h.chunk.parent_section_path or "")[:40]
    text = (h.chunk.text or "")[:70]
    print(f"  origin={origin:9} score={h.score:.3f} path={path!r} :: {text!r}")
