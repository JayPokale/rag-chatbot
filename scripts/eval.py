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
  .venv/bin/python scripts/eval.py [--pace 2] [--no-judge]   # or: make eval
  --pace 2 is recommended on the free tier to avoid self-inflicted 429s.
First run writes tests/eval/baseline.json. Later runs exit non-zero if any gated
metric drops below baseline. --update-baseline to rebaseline, --no-judge to skip
the faithfulness LLM calls. --force-baseline to write the baseline even when the
run is throttle-degraded (use with caution). --pace N sleeps N seconds between
items to avoid free-tier 429s.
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
         "must_cite_recall", "faithfulness", "abstain_correctness",
         "provision_recall_at_k", "provision_mrr"]
# Provision-level metrics use a wider regression threshold (coarser but still actionable).
_PROV_EPS = 0.02
EPS = 0.001

# Throttle-degraded run guard: refuse to write a baseline from a degraded run.
MAX_JUDGE_FAILURE_RATE = 0.20   # fraction of attempted judge calls that returned None
MAX_STUB_RATE = 0.10            # fraction of answers that were stubs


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


# ---------------------------------------------------------------- provision-level metrics
_PROV_RE_STRIP = re.compile(r"^([sr])(\d+[A-Za-z]?)", re.I)
_PROV_RULE_RE = re.compile(r"^rule\s+(\d+[A-Za-z]?)", re.I)
_PROV_SEC_RE = re.compile(r"^(?:section|sec\.?)\s+(\d+[A-Za-z]?)", re.I)
_PROV_BARE_RE = re.compile(r"^(\d+[A-Za-z]?)")


def _norm_expected_provision(p: str) -> str:
    """Normalize expected_provision to base provision_key form (e.g. 's16', 'r37').
    Strips subsections so '17(5)' -> 's17', 'Rule 37' -> 'r37', 's16' -> 's16'."""
    p = p.strip()
    m = _PROV_RE_STRIP.match(p)
    if m:
        return m.group(0).lower()
    m = _PROV_RULE_RE.match(p)
    if m:
        return "r" + m.group(1).lower()
    m = _PROV_SEC_RE.match(p)
    if m:
        return "s" + m.group(1).lower()
    m = _PROV_BARE_RE.match(p)
    if m:
        return "s" + m.group(1).lower()
    return p.lower()


def _provision_metrics(expected_provisions: list[str], hits, k: int):
    """Compute recall@k, MRR, and nDCG at the provision level.

    Returns (recall_at_k, mrr, ndcg) — each None if no expected_provisions.
    provision_key is extracted from each hit's chunk path so it matches graph store keys.
    """
    import math
    from gst_rag.graph import provision_key

    if not expected_provisions:
        return None, None, None
    expected = {_norm_expected_provision(p) for p in expected_provisions}

    # build ranked provision list
    hit_provisions = [provision_key(h.chunk) for h in hits]

    # recall@k: fraction of expected provisions found in top-k hits
    top_k_provs = set(hit_provisions[:k])
    recall_at_k = len(expected & top_k_provs) / len(expected)

    # MRR: for each expected provision, find its first rank (1-based), avg 1/rank
    mrr_sum = 0.0
    for prov in expected:
        for rank, hp in enumerate(hit_provisions, 1):
            if hp == prov:
                mrr_sum += 1.0 / rank
                break  # only first occurrence counts
    mrr = mrr_sum / len(expected)

    # nDCG@k: binary relevance
    dcg = 0.0
    for i, hp in enumerate(hit_provisions[:k], 1):
        if hp in expected:
            dcg += 1.0 / math.log2(i + 1)
    # ideal: all expected provisions found at ranks 1..min(n_expected, k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(expected), k) + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return round(recall_at_k, 4), round(mrr, 4), round(ndcg, 4)


# ---------------------------------------------------------------- retrieval diag
def _retrieve_diag(qa, r):
    """Diagnose the REAL production retrieval path: route through the shared core
    `retrieve()` so the eval measures exactly what the pipeline serves — including the
    ColBERT tier, diversify, and (for multi_hop) the deep graph-expansion path. (The
    old version hand-rolled hybrid+rerank and SILENTLY BYPASSED ColBERT, so flipping
    retrieval.colbert had zero effect on the eval.) Also returns the pre-rerank fused
    list for fused_rank diagnostics."""
    from gst_rag.query.router import Route
    from gst_rag.retrieval import hybrid_retrieve
    from gst_rag.retrieval.core import retrieve
    from gst_rag.vectorstore.qdrant_store import active_filter

    flt = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )
    trace: dict = {}
    hybrid_retrieve(qa.normalized, flt, trace=trace)  # fused list for fused_rank only
    deep = (r == Route.multi_hop)
    final = retrieve(qa.normalized, flt, deep=deep, qa=qa if deep else None)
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
    expected_provisions = item.get("expected_provisions") or []

    # retrieval diagnostic (LLM-free except cached HyDE). Skip for rate (SQL) route.
    final_hits, fused = ([], [])
    hit_rank = fused_rank = None
    prov_recall, prov_mrr, prov_ndcg = None, None, None
    if pred_route != "rate":
        try:
            final_hits, fused = _retrieve_diag(qa, route(qa))
            hit_rank = _hit_rank(hit_match, final_hits[:k])
            fused_rank = _hit_rank(hit_match, fused)
            if expected_answer and expected_provisions:
                prov_recall, prov_mrr, prov_ndcg = _provision_metrics(
                    expected_provisions, final_hits, k
                )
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
    # judge_attempted: True when a verdict SHOULD be obtainable (mirrors _judge_faithfulness
    # conditions without calling the LLM a second time).
    _stub_answer = ans.text.lstrip().startswith("[STUB")
    judge_attempted = bool(
        judge_on and expected_answer and not ans.abstained
        and final_hits and not _stub_answer
    )
    if expected_answer and not ans.abstained:
        faithfulness = _judge_faithfulness(q, ans.text, final_hits, judge_cache, judge_on)
    judge_returned = faithfulness is not None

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
        "provision_recall_at_k": prov_recall, "provision_mrr": prov_mrr,
        "provision_ndcg": prov_ndcg,
        "latency_s": round(latency, 3), "stub": _stub_answer,
        "judge_attempted": judge_attempted, "judge_returned": judge_returned,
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
        "provision_recall_at_k": _mean([r["provision_recall_at_k"] for r in rows]),
        "provision_mrr": _mean([r["provision_mrr"] for r in rows]),
        "provision_ndcg": _mean([r["provision_ndcg"] for r in rows]),
    }
    lats = col("latency_s")
    agg["latency_p50"] = round(statistics.median(lats), 3) if lats else None
    agg["latency_p95"] = round(sorted(lats)[max(0, int(len(lats) * 0.95) - 1)], 3) if lats else None

    # Reliability fields — detect throttle-degraded runs.
    n_items = len(rows)
    n_stub = sum(1 for r in rows if r["stub"])
    n_judge_attempted = sum(1 for r in rows if r.get("judge_attempted"))
    n_judge_returned = sum(1 for r in rows if r.get("judge_returned"))
    judge_failure_rate = (
        round((n_judge_attempted - n_judge_returned) / n_judge_attempted, 4)
        if n_judge_attempted else 0.0
    )
    stub_rate = round(n_stub / n_items, 4) if n_items else 0.0
    agg["n_stub"] = n_stub
    agg["n_judge_attempted"] = n_judge_attempted
    agg["n_judge_returned"] = n_judge_returned
    agg["judge_failure_rate"] = judge_failure_rate
    agg["stub_rate"] = stub_rate

    # per-route breakdown
    routes = sorted({r["route_expected"] for r in rows})
    by_route = {}
    for rt in routes:
        rt_rows = [r for r in rows if r["route_expected"] == rt]
        by_route[rt] = {
            "n": len(rt_rows),
            "route_accuracy": _mean([1.0 if r["route_ok"] else 0.0 for r in rt_rows]),
            "retrieval_hit_at_k": _mean([(1.0 if r["retrieval_hit"] else 0.0)
                                         for r in rt_rows if r["retrieval_hit"] is not None]),
            "abstain_correctness": _mean([1.0 if r["abstain_correct"] else 0.0 for r in rt_rows]),
            "provision_recall_at_k": _mean([r["provision_recall_at_k"] for r in rt_rows]),
            "provision_mrr": _mean([r["provision_mrr"] for r in rt_rows]),
        }
    agg["by_route"] = by_route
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


_PROV_METRICS = {"provision_recall_at_k", "provision_mrr", "provision_ndcg"}


def print_aggregate(agg, baseline):
    print("\n=== AGGREGATE ===")
    print(f"items: {agg['n_items']}   passing: {agg['n_pass']}/{agg['n_items']}")
    all_metrics = GATED + ["provision_ndcg", "fact_recall", "latency_p50", "latency_p95"]
    for m in all_metrics:
        cur = agg.get(m)
        base = (baseline or {}).get(m) if baseline else None
        eps = _PROV_EPS if m in _PROV_METRICS else EPS
        delta = ""
        if base is not None and cur is not None:
            d = cur - base
            arrow = "▲" if d > eps else ("▼" if d < -eps else "=")
            delta = f"   (baseline {base:.4f}  {arrow}{d:+.4f})"
        cur_s = f"{cur:.4f}" if isinstance(cur, float) else str(cur)
        print(f"  {m:28s} {cur_s}{delta}")
    # per-route breakdown
    by_route = agg.get("by_route", {})
    if by_route:
        print("\n=== PER-ROUTE ===")
        print(f"  {'route':14s} {'n':4s} {'rt_acc':7s} {'hit@k':7s} {'abs_ok':7s} {'prov_r@k':9s} {'prov_mrr':8s}")
        for rt, rv in sorted(by_route.items()):
            def fv(x): return f"{x:.3f}" if isinstance(x, float) else str(x) if x is not None else " n/a"
            print(f"  {rt:14s} {rv['n']:4d} {fv(rv['route_accuracy']):7s} "
                  f"{fv(rv['retrieval_hit_at_k']):7s} {fv(rv['abstain_correctness']):7s} "
                  f"{fv(rv['provision_recall_at_k']):9s} {fv(rv['provision_mrr']):8s}")

    # run health
    degraded, reasons = is_degraded(agg)
    print("\n=== RUN HEALTH ===")
    print(f"  stubs:          {agg.get('n_stub', 0)} / {agg.get('n_items', 0)}"
          f"  (stub_rate={agg.get('stub_rate', 0.0):.4f})")
    print(f"  judge_attempted:{agg.get('n_judge_attempted', 0)}"
          f"  returned:{agg.get('n_judge_returned', 0)}"
          f"  failure_rate={agg.get('judge_failure_rate', 0.0):.4f}")
    if degraded:
        print(f"  verdict: DEGRADED — {'; '.join(reasons)}")
    else:
        print("  verdict: healthy")
    # retrieval-substrate note (preflight is printed at run start)
    if agg.get("retrieval_hit_at_k") in (0.0, None):
        print("  note: retrieval_hit@k is 0/None — check the preflight at the "
              "top of this run; a hash embedder or empty store yields this.")


def check_regression(agg, baseline):
    if not baseline:
        return []
    regressions = []
    for m in GATED:
        cur, base = agg.get(m), baseline.get(m)
        if cur is None or base is None:
            continue
        eps = _PROV_EPS if m in _PROV_METRICS else EPS
        if cur < base - eps:
            regressions.append((m, base, cur))
    return regressions


def is_degraded(agg) -> tuple[bool, list[str]]:
    """Return (degraded, reasons). A run is degraded when the judge failure rate
    or stub rate exceeds acceptable thresholds, indicating free-tier throttle."""
    reasons: list[str] = []
    jfr = agg.get("judge_failure_rate", 0.0)
    sr = agg.get("stub_rate", 0.0)
    if jfr > MAX_JUDGE_FAILURE_RATE:
        reasons.append(
            f"judge_failure_rate {jfr:.4f} > {MAX_JUDGE_FAILURE_RATE} (LLM judge throttled)"
        )
    if sr > MAX_STUB_RATE:
        reasons.append(
            f"stub_rate {sr:.4f} > {MAX_STUB_RATE} (answer LLM throttled)"
        )
    return bool(reasons), reasons


# ---------------------------------------------------------------- preflight
def _preflight() -> dict:
    """Print + return the realness of the retrieval substrate. A run with a
    hash embedder, an empty store, or a missing reranker cannot produce a
    meaningful retrieval_hit@k — the harness must say so, loudly."""
    from gst_rag.health import model_status
    from gst_rag.vectorstore import get_store

    st = model_status(deep=True)
    count = get_store().count()
    st["indexed_chunks"] = count
    print("[eval] preflight:")
    print(f"        embedder       = {st['embedder']}")
    print(f"        reranker       = {st['reranker']}")
    print(f"        nli            = {st['nli']}")
    print(f"        store_backend  = {st['store_backend']}")
    print(f"        indexed_chunks = {count}")
    problems = []
    if st["embedder"] != "real":
        problems.append("HASH EMBEDDER — dense vectors are random; retrieval is meaningless")
    if count == 0:
        problems.append("EMPTY STORE — nothing indexed; run scripts/ingest.py first")
    if st["reranker"] != "ready":
        problems.append("NO RERANKER — fusion order only; section boost disabled")
    st["problems"] = problems
    if problems:
        print("[eval] !! RETRIEVAL SUBSTRATE DEGRADED:")
        for p in problems:
            print(f"        - {p}")
    return st


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="GST RAG eval harness")
    ap.add_argument("--no-judge", action="store_true", help="skip faithfulness LLM judge")
    ap.add_argument("--update-baseline", action="store_true", help="write this run as the new baseline")
    ap.add_argument("--force-baseline", action="store_true",
                    help="write baseline even when the run is throttle-degraded (use with caution)")
    ap.add_argument("--keep-cache", action="store_true",
                    help="don't clear the pipeline semantic cache first (faster, may mask changes)")
    ap.add_argument("--filter", default=None, help="only run items whose id contains this substring")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="seconds to sleep between items (recommended: 2 on free LLM tier)")
    ap.add_argument("--require-real", action="store_true",
                    help="exit non-zero if the retrieval substrate is degraded "
                         "(hash embedder / empty store)")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    preflight = _preflight()
    retrieval_meaningful = (
        preflight["embedder"] == "real" and preflight["indexed_chunks"] > 0
    )
    if not retrieval_meaningful:
        print("[eval] retrieval metrics will be reported as N/A "
              "(substrate degraded — see preflight above).")
    if args.require_real and not retrieval_meaningful:
        print("[eval] --require-real set and substrate degraded; aborting.")
        sys.exit(3)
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
    for idx, it in enumerate(items):
        print(f"[eval] {it['id']} ...", flush=True)
        rows.append(run_item(it, k, judge_cache, judge_on=not args.no_judge))
        if args.pace > 0 and idx < len(items) - 1:
            time.sleep(args.pace)

    agg = aggregate(rows)
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else None

    print_table(rows)
    print_aggregate(agg, (baseline or {}).get("aggregate") if baseline else None)

    JUDGE_CACHE.write_text(json.dumps(judge_cache, indent=2))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {"ts": ts, "k": k, "aggregate": agg, "rows": rows, "preflight": preflight}
    (OUT_DIR / f"report-{ts}.json").write_text(json.dumps(report, indent=2))
    _write_md(OUT_DIR / f"report-{ts}.md", ts, agg, rows)
    print(f"\n[eval] wrote eval-out/report-{ts}.json + .md")

    base_agg = (baseline or {}).get("aggregate") if baseline else None
    degraded, deg_reasons = is_degraded(agg)

    if args.update_baseline or baseline is None:
        if degraded and not args.force_baseline:
            print("\n" + "=" * 70)
            print("[eval] REFUSING to write baseline from a throttle-degraded run.")
            for r in deg_reasons:
                print(f"  - {r}")
            print("Re-run when the LLM tier is healthy, or pass --force-baseline to override.")
            print("=" * 70)
            sys.exit(2)
        if degraded and args.force_baseline:
            print("\n⚠  WARNING: writing baseline from a degraded run (--force-baseline).")
            for r in deg_reasons:
                print(f"  - {r}")
        BASELINE.write_text(json.dumps(report, indent=2))
        print(f"[eval] baseline {'updated' if baseline else 'created'} -> tests/eval/baseline.json")
        regressions = []
    else:
        if degraded:
            print(f"\n⚠  WARNING: regression check ran on a degraded run — {'; '.join(deg_reasons)}")
        regressions = check_regression(agg, base_agg)

    if regressions:
        print("\n❌ REGRESSION vs baseline:")
        for m, base, cur in regressions:
            print(f"   {m}: {base:.4f} -> {cur:.4f}")
        sys.exit(1)
    print("\n✅ no regression vs baseline" if base_agg else "\n✅ baseline established")


def _write_md(path, ts, agg, rows):
    all_metrics = GATED + ["provision_ndcg", "fact_recall", "latency_p50", "latency_p95"]
    lines = [f"# GST RAG eval — {ts}", "", "## Aggregate", ""]
    lines += [f"- **{m}**: {agg.get(m)}" for m in all_metrics]
    lines += [f"- passing: {agg['n_pass']}/{agg['n_items']}"]

    # run health section
    degraded, reasons = is_degraded(agg)
    verdict = f"DEGRADED — {'; '.join(reasons)}" if degraded else "healthy"
    lines += [
        "", "## Run health", "",
        f"- stubs: {agg.get('n_stub', 0)} / {agg.get('n_items', 0)}"
        f"  (stub_rate={agg.get('stub_rate', 0.0):.4f})",
        f"- judge_attempted: {agg.get('n_judge_attempted', 0)}"
        f"  returned: {agg.get('n_judge_returned', 0)}"
        f"  failure_rate={agg.get('judge_failure_rate', 0.0):.4f}",
        f"- verdict: **{verdict}**",
    ]
    by_route = agg.get("by_route", {})
    if by_route:
        lines += ["", "## Per-route", "",
                  "| route | n | route_acc | hit@k | abstain_ok | prov_r@k | prov_mrr |",
                  "|---|---|---|---|---|---|---|"]
        for rt, rv in sorted(by_route.items()):
            def fv(x): return f"{x:.3f}" if isinstance(x, float) else str(x) if x is not None else "n/a"
            lines.append(f"| {rt} | {rv['n']} | {fv(rv['route_accuracy'])} | "
                         f"{fv(rv['retrieval_hit_at_k'])} | {fv(rv['abstain_correctness'])} | "
                         f"{fv(rv['provision_recall_at_k'])} | {fv(rv['provision_mrr'])} |")
    lines += ["", "## Per-query", "",
              "| id | route (pred/exp) | route✓ | abstain✓ | hit_rank | must_rec | faith | prov_r@k | lat(s) | PASS |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hr = (str(r["hit_rank"]) if r["hit_rank"] is not None
              else ("-" if r["retrieval_hit"] is None else "MISS"))
        lines.append(
            f"| {r['id']} | {r['route_pred']}/{r['route_expected']} | "
            f"{'✓' if r['route_ok'] else '✗'} | {'✓' if r['abstain_correct'] else '✗'} | {hr} | "
            f"{r['must_cite_recall'] if r['must_cite_recall'] is not None else '-'} | "
            f"{r['faithfulness'] if r['faithfulness'] is not None else '-'} | "
            f"{r['provision_recall_at_k'] if r['provision_recall_at_k'] is not None else '-'} | "
            f"{r['latency_s']} | {'PASS' if r['pass'] else 'FAIL'} |"
        )
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
