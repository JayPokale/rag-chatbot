"""LLM-free retrieval regression check over the golden set.

Runs ONLY retrieval (understand -> route -> retrieve) for each golden item and reports
hit@k (hit_match substring found among top-k) + provision recall@k. No generation, so it
sidesteps the free-tier 429 stall that blocks the full eval. Compares to baseline.json's
retrieval_hit_at_k. STOP the uvicorn server first (single-writer index).
"""
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from gst_rag.pipeline import _retrieve_for_route  # noqa: E402
from gst_rag.query.router import route  # noqa: E402
from gst_rag.query.understanding import understand  # noqa: E402


def _route_and_retrieve(q):
    qa = understand(q)
    hits, _route_name = _retrieve_for_route(qa, route(qa))
    return hits, _route_name

ROOT = Path(__file__).resolve().parent.parent
items = yaml.safe_load((ROOT / "tests/eval/golden.yaml").read_text())["items"]

K = 6
hits_ok = 0
prov_recalls = []
misses = []

for it in items:
    q = it["question"]
    hit_match = it.get("hit_match") or it.get("must_cite") or []
    if isinstance(hit_match, str):
        hit_match = [hit_match]
    try:
        hits, _route = _route_and_retrieve(q)
    except Exception as e:
        misses.append((it["id"], f"ERROR {e}"))
        continue
    topk = hits[:K]
    blob = " ".join((h.chunk.text or "") + " " + (h.chunk.parent_section_path or "") for h in topk).lower()
    hit = any(m.lower() in blob for m in hit_match)
    hits_ok += hit
    if not hit:
        misses.append((it["id"], "no hit_match in top-k"))

    exp = it.get("expected_provisions")
    if exp:
        found = set()
        for prov in exp:
            pat = re.escape(prov)
            for h in topk:
                path = h.chunk.parent_section_path or ""
                if re.search(rf"\b(Section|Rule) {pat}\b", path) or prov.lower() in (h.chunk.text or "")[:60].lower():
                    found.add(prov)
                    break
        prov_recalls.append(len(found) / len(exp))

n = len(items)
print(f"items: {n}")
print(f"retrieval_hit@{K}: {hits_ok/n:.4f}   (baseline 0.94, 2026-06-13 corpus)")
if prov_recalls:
    print(f"provision_recall@{K}: {sum(prov_recalls)/len(prov_recalls):.4f}   over {len(prov_recalls)} items")
print(f"\nmisses ({len(misses)}):")
for mid, why in misses:
    print(f"  - {mid}: {why}")
