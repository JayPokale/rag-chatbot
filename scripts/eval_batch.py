"""Golden-batch eval harness (plan 2.1).

Runs evals/questions.jsonl through the pipeline IN-PROCESS (no server needed) and reports
route distribution, grounded-rate, citation presence, mean confidence, expected-section hit
rate, and per-query latency. Exits non-zero when quality thresholds are violated, so it can
gate CI.

Usage:
    python scripts/eval_batch.py                    # human report to stdout + JSON/MD to docs/
    python scripts/eval_batch.py --no-gate          # report only, never exit non-zero
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evals" / "questions.jsonl"
OUT_MD = ROOT / "docs" / "eval-baseline.md"
OUT_JSON = ROOT / "eval-out" / "eval_latest.json"

# Quality gates (plan 2.1). Fail the run if violated (goal in comments).
GATE_GENERAL_MAX = 0.25       # goal <= 0.15
GATE_GROUNDED_MIN = 0.65      # grounded = non-general, non-abstain
GATE_SECTION_HIT_MIN = 0.70   # where expectations exist


def _load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def _section_tokens(expected: list[str]) -> list[re.Pattern]:
    """A section like '17(5)' matches '17(5)', '§17', 'Section 17', or 'Rule 17'."""
    pats = []
    for e in expected:
        base = re.match(r"(\d+[A-Za-z]?)", e)
        b = base.group(1) if base else re.escape(e)
        pats.append(re.compile(rf"(?:§|section|rule)\s*{re.escape(b)}\b|{re.escape(e)}", re.I))
    return pats


def _hit(ans, expected: list[str]) -> bool | None:
    """True/False whether an expected section/rule surfaced in citations or answer text.
    None when the question carries no expectation (excluded from the hit-rate)."""
    if not expected:
        return None
    hay = (ans.text or "") + " " + " ".join(
        (c.label or "") for c in (ans.citations or [])
    )
    return any(p.search(hay) for p in _section_tokens(expected))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gate", action="store_true", help="report only, never exit non-zero")
    args = ap.parse_args()

    from gst_rag.pipeline import answer_query

    qs = _load_questions()
    rows, routes, confs, lats = [], {}, [], []
    grounded = cited = 0
    hits = misses = 0

    for i, item in enumerate(qs, 1):
        q = item["q"]
        expected = item.get("expect_sections", []) + item.get("expect_rules", [])
        t = time.perf_counter()
        try:
            ans = answer_query(q)
        except Exception as e:  # a crash is a data point, not a stop
            print(f"Q{i:02d} ERROR {e}")
            rows.append({"i": i, "q": q, "route": "ERROR", "conf": 0,
                         "abstained": None, "hit": None, "dt": 0})
            routes["ERROR"] = routes.get("ERROR", 0) + 1
            continue
        dt = round(time.perf_counter() - t, 2)
        lats.append(dt)
        routes[ans.route] = routes.get(ans.route, 0) + 1
        confs.append(ans.confidence or 0)
        is_grounded = ans.route not in ("general", "ERROR") and not ans.abstained
        grounded += int(is_grounded)
        cited += int(bool(ans.citations))
        h = _hit(ans, expected)
        if h is True:
            hits += 1
        elif h is False:
            misses += 1
        rows.append({"i": i, "q": q, "route": ans.route,
                     "conf": round(ans.confidence or 0, 3), "abstained": ans.abstained,
                     "hit": h, "dt": dt})
        flag = "" if h is None else (" ✓" if h else " ✗")
        print(f"Q{i:02d} {ans.route:11} conf={round(ans.confidence or 0,3):<5} {dt}s{flag}  {q[:48]}")

    n = len(qs)
    n_lat = len(lats) or 1
    section_total = hits + misses
    summary = {
        "n": n,
        "routes": routes,
        "general_rate": round(routes.get("general", 0) / n, 3),
        "grounded_rate": round(grounded / n, 3),
        "citation_rate": round(cited / n, 3),
        "mean_confidence": round(statistics.mean(confs), 3) if confs else 0,
        "section_hit_rate": round(hits / section_total, 3) if section_total else None,
        "section_evaluated": section_total,
        "latency_p50": round(statistics.median(lats), 2) if lats else 0,
        "latency_p95": round(sorted(lats)[int(0.95 * (n_lat - 1))], 2) if lats else 0,
    }

    # --- gate ---
    failures = []
    if summary["general_rate"] > GATE_GENERAL_MAX:
        failures.append(f"general_rate {summary['general_rate']} > {GATE_GENERAL_MAX}")
    if summary["grounded_rate"] < GATE_GROUNDED_MIN:
        failures.append(f"grounded_rate {summary['grounded_rate']} < {GATE_GROUNDED_MIN}")
    if summary["section_hit_rate"] is not None and summary["section_hit_rate"] < GATE_SECTION_HIT_MIN:
        failures.append(f"section_hit_rate {summary['section_hit_rate']} < {GATE_SECTION_HIT_MIN}")

    # --- write artifacts ---
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    _write_md(summary, rows, failures)

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if failures:
        print("\nGATE FAILURES:")
        for f in failures:
            print(f"  ✗ {f}")
    else:
        print("\nAll gates passed ✓")

    return 1 if (failures and not args.no_gate) else 0


def _write_md(summary, rows, failures):
    lines = ["# Eval baseline\n",
             f"- questions: {summary['n']}",
             f"- general_rate: {summary['general_rate']} (gate <= {GATE_GENERAL_MAX})",
             f"- grounded_rate: {summary['grounded_rate']} (gate >= {GATE_GROUNDED_MIN})",
             f"- citation_rate: {summary['citation_rate']}",
             f"- mean_confidence: {summary['mean_confidence']}",
             f"- section_hit_rate: {summary['section_hit_rate']} "
             f"(n={summary['section_evaluated']}, gate >= {GATE_SECTION_HIT_MIN})",
             f"- latency p50/p95: {summary['latency_p50']}s / {summary['latency_p95']}s",
             f"- routes: {summary['routes']}",
             "\n## Gate\n",
             ("PASS ✓" if not failures else "FAIL:\n" + "\n".join(f"- {f}" for f in failures)),
             "\n## Per-question\n",
             "| # | route | conf | abst | sec | s | q |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        h = "" if r["hit"] is None else ("✓" if r["hit"] else "✗")
        lines.append(f"| {r['i']} | {r['route']} | {r['conf']} | {r['abstained']} | "
                     f"{h} | {r['dt']} | {r['q'][:50].replace('|','/')} |")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
