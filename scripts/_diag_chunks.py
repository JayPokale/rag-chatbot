"""Chunk-count vs text-VOLUME sanity check.

Chunk count dropping (18k -> 5k) is meaningless on its own — it can mean coarser
chunking (fine) or lost content (bad). Text volume tells them apart: if the indexed
chars are ~the source chars (or more, since contextual prepends a line), content
survived and the drop is just bigger chunks. Run with QDRANT_PATH=$PWD/qdrant_data.
"""
import collections
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from gst_rag.vectorstore import get_store  # noqa: E402

RAW = ROOT / "data" / "raw"

# --- source: text volume + file count per top-level subdir (.md only) ---
src_chars = collections.Counter()
src_files = collections.Counter()
for p in RAW.rglob("*.md"):
    top = p.relative_to(RAW).parts[0]
    src_chars[top] += len(p.read_text(errors="ignore"))
    src_files[top] += 1

print("=== SOURCE (.md under data/raw) ===")
for k in sorted(src_chars):
    print(f"  {k:14} files={src_files[k]:6}  chars={src_chars[k]:>12,}")
print(f"  {'TOTAL .md':14} files={sum(src_files.values()):6}  chars={sum(src_chars.values()):>12,}")

# --- index: chunk count, distinct docs, total chars, avg chunk ---
store = get_store()
n = 0
total = 0
docs = set()
for ch in store.iter_chunks():
    n += 1
    total += len(ch.text or "")
    docs.add(ch.doc_id)

print(f"\n=== INDEX (qdrant_data) ===")
print(f"  chunks={n:,}  distinct docs={len(docs):,}  total chars={total:,}  avg chunk={total // max(n, 1)} chars")
print("\nRead: if INDEX total chars >= SOURCE .md chars (contextual adds ~40 tok/chunk),")
print("content survived — the drop is just coarser chunking. If INDEX << SOURCE, text was lost.")
