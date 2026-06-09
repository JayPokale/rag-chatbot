#!/usr/bin/env python
"""Offline evaluation harness for the GST RAG pipeline.

WHY: quality was judged by eyeballing probe queries, so a clearly in-corpus query
(§17(5)(a) ITC on motor vehicles) silently abstained at 31% and nobody noticed.
This harness scores every golden query and fails CI on regression.

METRICS (named after RAGAS — https://docs.ragas.io/ — adapted to this pipeline):
  route_accuracy      predicted route == expected_route
  retrieval_hit@k     the gold chunk (hit_match) appears in the top-k fed to the LLM
                      (RAGAS context-recall, binary). LLM-FREE — catches retrieval
                      misses even when the answer LLM is throttled.
  citation_precision  produced citations that match a must_cite token / all citations
  must_cite_recall    must_cite tokens found in citations / all must_cite (the bug-catcher)
  faithfulness        LLM judge, 0/1: every claim in the answer supported by THESE
                      chunks (RAGAS faithfulness). Cached on disk for free-tier limits.
  abstain_correctness penalises BOTH false abstains (in-corpus → abstain) AND
                      hallucinations (out-of-corpus → answered). LLM-FREE.
  latency             wall-clock per query (reported, not gated)

GROUNDING: golden facts were verified to exist in data/raw before being added
(see tests/eval/golden.yaml). The harness never asserts a hardcoded GST fact — it
only checks the pipeline surfaces what the uploaded corpus contains.

RUN: stop the uvicorn server first (embedded Qdrant is single-writer), then
  .venv/bin/python scripts/eval.py            # or:  make eval
First run writes tests/eval/baseline.json. Later runs exit non-zero if any gated
metric drops below baseline. --update-baseline to rebaseline, --no-judge to skip
the faithfulness LLM calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Trim LLM fan-out during eval: debate is rare + orthogonal and just burns the
# free tier. Set BEFORE importing the pipeline so the flag is read at settings init.
os.environ.setdefault("DEBATE_ENABLED", "false")

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "eval" / "golden.yaml"
BASELINE = ROOT / "tests" / "eval" / "baseline.json"
OUT_DIR = ROOT / "eval-out"
JUDGE_CACHE = OUT_DIR / ".judge_cache.json"

# Gated metrics (higher = better). A drop below baseline - EPS fails the run.
GATED = ["route_accuracy", "retrieval_hit_at_k", "citation_precision",
         "must_cite_recall", "faithfulness", "abstain_correctness"]
EPS = 0.001


# ---------------------------------------------------------------- text matching
def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _norm_nospace(s: str) -> str:
    """lower, keep only [a-z0-9()] — robust to spacing/punctuation in legal cites
    so 'Section 16' matches '... — section 16' and 'DRC-03' matches 'drc 03'."""
    return re.sub(r"[^a-z0-9()]", "", (s or "").lower())


def _any_match(tokens, haystack_ws: str, haystack_ns: str) -> bool:
    for t in tokens:
        if _norm_ws(t) in haystack_ws or _norm_nospace(t) in haystack_ns:
            return True
    return False


def _all_match(tokens, haystack_ws: str, haystack_ns: str) -> int:
    return sum(1 for t in tokens if _norm_ws(t) in haystack_ws or _norm_nospace(t) in haystack_ns)


# ---------------------------------------------------------------- retrieval diag
def _retrieve_diag(qa, r):
    """Mirror the pipeline's retrieval to expose ranked candidates + the rank of the
    gold chunk. Uses the same hybrid_retrieve (with a trace) + HyDE-augmented rerank
    the production path uses. multi_hop is diagnosed on the base hybrid path (graph
    expansion only ADDS chunks, so this is a lower bound on recall)."""
    from gst_rag.query.router import Route
    from gst_rag.retrieval import hybrid_retrieve, rerank, expand_to_parents
    from gst_rag.retrieval.hyde import augment_query
    from gst_rag.vectorstore.qdrant_store import active_filter

    flt = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )
    trace: dict = {}
    hits = hybrid_retrieve(qa.normalized, flt, trace=trace)
    ranked = rerank(augment_query(qa.normalized), hits)
    final = expand_to_parents(ranked)
    return final, trace.get("fused", [])


def _chunk_haystack(ch) -> tuple[str, str]:
    raw = " ".join([ch.parent_section_path or "", ch.text or "", ch.parent_text or ""])
    return _norm_ws(raw), _norm_nospace(raw)


def _hit_rank(hit_match, hits):
    """1-based rank of the first chunk matching any hit_match token, else None."""
    for i, h in enumerate(hits, 1):
        ws, ns = _chunk_haystack(h.chunk)
        if _any_match(hit_match, ws, ns):
            return i
    return None


# ---------------------------------------------------------------- faithfulness
_JUDGE = """You are a strict grounding judge for a GST (India) assistant. Decide whether
EVERY material factual/legal claim in the ANSWER is supported by the CONTEXT passages
below. Judge support by THESE passages ONLY — not by whether a claim is true in general.

Return ONLY compact JSON: {{"verdict": "supported" | "unsupported"}}
- "supported"  : every material claim appears in or follows from the context.
- "unsupported": at least one material claim is not backed by the context.

CONTEXT:
{ctx}

ANSWER:
{ans}"""


def _judge_faithfulness(question, answer_text, hits, cache, enabled):
    """RAGAS faithfulness as a binary LLM judge (cached). Returns 1, 0, or None
    (skipped: judging off / stub answer / no context / LLM unavailable)."""
    if not enabled or not answer_text or answer_text.lstrip().startswith("[STUB") or not hits:
        return None
    from gst_rag.llm.prompts import build_context
    from gst_rag.llm.client import get_llm

    ctx = build_context(hits)
    key = hashlib.sha256(f"{question} {answer_text} {ctx}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    llm = get_llm()
    if not llm.is_real:
        return None
    try:
        out = llm.complete(_JUDGE.format(ctx=ctx[:12000], ans=answer_text),
                           model="primary", temperature=0.0, max_tokens=120)
    except Exception:
        return None
    if not out or out.lstrip().startswith("[STUB"):
        return None
    verdict = None
    m = re.search(r'"verdict"\s*:\s*"(supported|unsupported)"', out, re.I)
    if m:
        verdict = 1 if m.group(1).lower() == "supported" else 0
    elif re.search(r"\bunsupported\b", out, re.I):
        verdict = 0
    elif re.search(r"\bsupported\b", out, re.I):
        verdict = 1
    if verdict is not None:
        cache[key] = verdict
    return verdict


# ---------------------------------------------------------------- per-item
def run_item(item, k, judge_cache, judge_on):
    from gst_rag.query import understand, route
    from gst_rag.pipeline import answer_query

    q = item["question"]
    qa = understand(q)
    pred_route = route(qa).value
    expected_route = item["expected_route"]
    expected_answer = item["expected_behavior"] == "answer"
    must_cite = item.get("must_cite") or []
    hit_match = item.get("hit_match") or must_cite
    key_facts = item.get("key_facts") or []

    # retrieval diagnostic (LLM-free except cached HyDE). Skip for rate (SQL) route.
    final_hits, fused = ([], [])
    hit_rank = fused_rank = None
    if pred_route != "rate":
        try:
            final_hits, fused = _retrieve_diag(qa, route(qa))
            hit_rank = _hit_rank(hit_match, final_hits[:k])
            fused_rank = _hit_rank(hit_match, fused)
        except Exception as e:  # pragma: no cover
            print(f"  ! retrieval diag failed for {item['id']}: {e}", file=sys.stderr)

    # full pipeline answer (timed)
    t0 = time.perf_counter()
    ans = answer_query(q)
    latency = time.perf_counter() - t0

    # --- metrics ---
    route_ok = pred_route == expected_route
    retrieval_hit = None  # N/A for abstain / rate items
    if expected_answer and pred_route != "rate":
        retrieval_hit = hit_rank is not None

    cite_hay_ws, cite_hay_ns, n_cite_match = "", "", 0
    per_cite_match = []
    for c in ans.citations:
        parts = [c.label or "", c.section_number or "", c.section_path or "",
                 c.notification_number or "", c.doc_id or ""]
        ws, ns = _norm_ws(" ".join(parts)), _norm_nospace(" ".join(parts))
        cite_hay_ws += " " + ws
        cite_hay_ns += " " + ns
        matched = _any_match(must_cite, ws, ns) if must_cite else False
        per_cite_match.append(matched)
        n_cite_match += int(matched)

    must_found = _all_match(must_cite, cite_hay_ws, cite_hay_ns) if must_cite else 0
    must_cite_recall = (must_found / len(must_cite)) if must_cite else None
    citation_precision = (n_cite_match / len(ans.citations)) if (must_cite and ans.citations) else None

    if expected_answer:
        abstain_correct = not ans.abstained
    else:
        abstain_correct = ans.abstained

    faithfulness = None
    if expected_answer and not ans.abstained:
        faithfulness = _judge_faithfulness(q, ans.text, final_hits, judge_cache, judge_on)

    fact_recall = None
    if key_facts and not ans.abstained:
        at = (ans.text or "").lower()
        fact_recall = sum(1 for f in key_facts if f.lower() in at) / len(key_facts)

    # row pass/fail (hard checks only; faithfulness fails only on a definite 0)
    checks = [route_ok, abstain_correct]
    if expected_answer:
        if retrieval_hit is not None:
            checks.append(retrieval_hit)
        if must_cite_recall is not None:
            checks.append(must_cite_recall >= 1.0)
        if faithfulness == 0:
            checks.append(False)
    row_pass = all(checks)

    return {
        "id": item["id"], "route_expected": expected_route, "route_pred": pred_route,
        "route_ok": route_ok, "behavior": item["expected_behavior"],
        "abstained": ans.abstained, "abstain_correct": abstain_correct,
        "retrieval_hit": retrieval_hit, "hit_rank": hit_rank, "fused_rank": fused_rank,
        "n_citations": len(ans.citations), "must_cite_recall": must_cite_recall,
        "citation_precision": citation_precision, "faithfulness": faithfulness,
        "fact_recall": fact_recall, "confidence": ans.confidence,
        "latency_s": round(latency, 3), "stub": ans.text.lstrip().startswith("[STUB"),
        "pass": row_pass,
    }


# ---------------------------------------------------------------- aggregate
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def aggregate(rows):
    def col(name):
        return [r[name] for r in rows]

    agg = {
        "n_items": len(rows),
        "n_pass": sum(1 for r in rows if r["pass"]),
        "route_accuracy": _mean([1.0 if r["route_ok"] else 0.0 for r in rows]),
        "retrieval_hit_at_k": _mean([(1.0 if r["retrieval_hit"] else 0.0)
                                     for r in rows if r["retrieval_hit"] is not None]),
        "citation_precision": _mean([r["citation_precision"] for r in rows]),
        "must_cite_recall": _mean([r["must_cite_recall"] for r in rows]),
        "faithfulness": _mean([r["faithfulness"] for r in rows]),
        "abstain_correctness": _mean([1.0 if r["abstain_correct"] else 0.0 for r in rows]),
        "fact_recall": _mean([r["fact_recall"] for r in rows]),
    }
    lats = col("latency_s")
    agg["latency_p50"] = round(statistics.median(lats), 3) if lats else None
    agg["latency_p95"] = round(sorted(lats)[max(0, int(len(lats) * 0.95) - 1)], 3) if lats else None
    return agg


# ---------------------------------------------------------------- reporting
def _fmt(v):
    if v is None:
        return " n/a"
    if isinstance(v, bool):
        return "  ✓ " if v else "  ✗ "
    if isinstance(v, float):
        return f"{v:5.2f}"
    return str(v)


def print_table(rows):
    cols = [("id", 26), ("route_pred", 11), ("route_ok", 8), ("abst", 5),
            ("abs_ok", 6), ("hit_rank", 8), ("must_rec", 8), ("faith", 6),
            ("lat_s", 7), ("PASS", 5)]
    head = "".join(h.ljust(w) for h, w in cols)
    print("\n" + head)
    print("-" * len(head))
    for r in rows:
        line = (
            r["id"].ljust(26)
            + str(r["route_pred"]).ljust(11)
            + ("  ✓" if r["route_ok"] else "  ✗").ljust(8)
            + ("yes" if r["abstained"] else "no").ljust(5)
            + ("  ✓" if r["abstain_correct"] else "  ✗").ljust(6)
            + (str(r["hit_rank"]) if r["hit_rank"] is not None
               else ("-" if r["retrieval_hit"] is None else "MISS")).ljust(8)
            + (f"{r['must_cite_recall']:.2f}" if r["must_cite_recall"] is not None else "-").ljust(8)
            + (f"{r['faithfulness']}" if r["faithfulness"] is not None else "-").ljust(6)
            + f"{r['latency_s']:.2f}".ljust(7)
            + ("PASS" if r["pass"] else "FAIL").ljust(5)
        )
        print(line + ("   [STUB]" if r["stub"] else ""))


def print_aggregate(agg, baseline):
    print("\n=== AGGREGATE ===")
    print(f"items: {agg['n_items']}   passing: {agg['n_pass']}/{agg['n_items']}")
    for m in GATED + ["fact_recall", "latency_p50", "latency_p95"]:
        cur = agg.get(m)
        base = (baseline or {}).get(m) if baseline else None
        delta = ""
        if base is not None and cur is not None:
            d = cur - base
            arrow = "▲" if d > EPS else ("▼" if d < -EPS else "=")
            delta = f"   (baseline {base:.4f}  {arrow}{d:+.4f})"
        cur_s = f"{cur:.4f}" if isinstance(cur, float) else str(cur)
        print(f"  {m:22s} {cur_s}{delta}")


def check_regression(agg, baseline):
    if not baseline:
        return []
    regressions = []
    for m in GATED:
        cur, base = agg.get(m), baseline.get(m)
        if cur is None or base is None:
            continue
        if cur < base - EPS:
            regressions.append((m, base, cur))
    return regressions


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="GST RAG eval harness")
    ap.add_argument("--no-judge", action="store_true", help="skip faithfulness LLM judge")
    ap.add_argument("--update-baseline", action="store_true", help="write this run as the new baseline")
    ap.add_argument("--keep-cache", action="store_true",
                    help="don't clear the pipeline semantic cache first (faster, may mask changes)")
    ap.add_argument("--filter", default=None, help="only run items whose id contains this substring")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    items = yaml.safe_load(GOLDEN.read_text())["items"]
    if args.filter:
        items = [it for it in items if args.filter in it["id"]]
    judge_cache = json.loads(JUDGE_CACHE.read_text()) if JUDGE_CACHE.exists() else {}

    # measure the CURRENT pipeline, not a stale cached answer from a prior gap
    if not args.keep_cache:
        try:
            from gst_rag.cache import get_cache
            get_cache().invalidate_all()
            print("[eval] cleared semantic cache for a clean measurement")
        except Exception as e:
            print(f"[eval] cache clear skipped: {e}")

    # bootstrap the cross-ref graph from the store, exactly like the API does at
    # startup — else multi_hop's graph lookups hit an empty in-memory graph offline.
    try:
        from gst_rag.graph import get_graph
        from gst_rag.vectorstore import get_store
        g = get_graph()
        if g.node_count() < 50:
            n = g.replay(get_store().iter_chunks())
            print(f"[eval] bootstrapped graph: {n} chunks -> {g.node_count()} provisions")
    except Exception as e:
        print(f"[eval] graph bootstrap skipped: {e}")

    from gst_rag.config import get_settings
    k = get_settings().p("retrieval", "rerank_top_n", default=6)
    print(f"[eval] {len(items)} items, retrieval_hit@k k={k}, judge={'off' if args.no_judge else 'on'}")

    rows = []
    for it in items:
        print(f"[eval] {it['id']} ...", flush=True)
        rows.append(run_item(it, k, judge_cache, judge_on=not args.no_judge))

    agg = aggregate(rows)
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else None

    print_table(rows)
    print_aggregate(agg, (baseline or {}).get("aggregate") if baseline else None)

    JUDGE_CACHE.write_text(json.dumps(judge_cache, indent=2))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {"ts": ts, "k": k, "aggregate": agg, "rows": rows}
    (OUT_DIR / f"report-{ts}.json").write_text(json.dumps(report, indent=2))
    _write_md(OUT_DIR / f"report-{ts}.md", ts, agg, rows)
    print(f"\n[eval] wrote eval-out/report-{ts}.json + .md")

    base_agg = (baseline or {}).get("aggregate") if baseline else None
    if args.update_baseline or baseline is None:
        BASELINE.write_text(json.dumps(report, indent=2))
        print(f"[eval] baseline {'updated' if baseline else 'created'} -> tests/eval/baseline.json")
        regressions = []
    else:
        regressions = check_regression(agg, base_agg)

    if regressions:
        print("\n❌ REGRESSION vs baseline:")
        for m, base, cur in regressions:
            print(f"   {m}: {base:.4f} -> {cur:.4f}")
        sys.exit(1)
    print("\n✅ no regression vs baseline" if base_agg else "\n✅ baseline established")


def _write_md(path, ts, agg, rows):
    lines = [f"# GST RAG eval — {ts}", "", "## Aggregate", ""]
    lines += [f"- **{m}**: {agg.get(m)}" for m in GATED + ["fact_recall", "latency_p50", "latency_p95"]]
    lines += [f"- passing: {agg['n_pass']}/{agg['n_items']}", "", "## Per-query", "",
              "| id | route (pred/exp) | route✓ | abstain✓ | hit_rank | must_cite_recall | faithful | lat(s) | PASS |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hr = (str(r["hit_rank"]) if r["hit_rank"] is not None
              else ("-" if r["retrieval_hit"] is None else "MISS"))
        lines.append(
            f"| {r['id']} | {r['route_pred']}/{r['route_expected']} | "
            f"{'✓' if r['route_ok'] else '✗'} | {'✓' if r['abstain_correct'] else '✗'} | {hr} | "
            f"{r['must_cite_recall'] if r['must_cite_recall'] is not None else '-'} | "
            f"{r['faithfulness'] if r['faithfulness'] is not None else '-'} | "
            f"{r['latency_s']} | {'PASS' if r['pass'] else 'FAIL'} |"
        )
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
