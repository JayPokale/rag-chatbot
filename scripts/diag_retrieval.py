"""Step 1 diagnostic: are the governing sections present-but-low-ranked, or absent?

Runs raw hybrid_retrieve + the full retrieve() pipeline for the failing queries and prints
the top candidates with scores + whether the canonical section appears anywhere. Embedded
Qdrant is single-writer — STOP the uvicorn server before running this.
"""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from gst_rag.query.understanding import understand          # noqa: E402
from gst_rag.retrieval.core import retrieve                 # noqa: E402
from gst_rag.retrieval.hybrid import hybrid_retrieve        # noqa: E402
from gst_rag.vectorstore.qdrant_store import active_filter  # noqa: E402

CASES = [
    ("Explain ineligible ITC. What section covers it?", "17(5)"),
    ("What is the definition of supply under GST?", "Section 7"),
    ("What is RCM and explain section 9(5) of the CGST Act.", "9(5)"),
]


def _label(h):
    c = h.chunk
    return f"{getattr(c,'section', None) or getattr(c,'doc_id','?')}"


def _present(hits, needle):
    needle = needle.lower()
    for rank, h in enumerate(hits, 1):
        blob = (str(getattr(h.chunk, "section", "")) + " " + (h.chunk.text or "")[:200]).lower()
        if needle in blob:
            return rank
    return None


for q, target in CASES:
    print("\n" + "=" * 90)
    print(f"QUERY: {q}   (want: {target})")
    qa = understand(q)
    flt = active_filter(as_of=qa.as_of)

    raw = hybrid_retrieve(qa.normalized, flt)
    print(f"-- hybrid_retrieve: {len(raw)} candidates; target at rank: {_present(raw, target)}")
    for rank, h in enumerate(raw[:10], 1):
        print(f"   {rank:2d}. {h.score:.3f} [{h.source:6s}] {_label(h)} :: {(h.chunk.text or '')[:70]!r}")

    final = retrieve(qa.normalized, flt, deep=False, qa=qa)
    print(f"-- retrieve() final: {len(final)} hits; target at rank: {_present(final, target)}")
    for rank, h in enumerate(final[:6], 1):
        print(f"   {rank:2d}. {h.score:.3f} [{h.source:6s}] {_label(h)} :: {(h.chunk.text or '')[:70]!r}")
