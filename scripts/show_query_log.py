#!/usr/bin/env python
"""Inspect the query log (data/query_log/<date>.jsonl) for answer-quality review.

Each answered query is logged with its full answer, route, confidence, and the exact
documents it cited — so you can eyeball correctness and iterate on the model.

Usage:
    python scripts/show_query_log.py                 # last 20 entries, compact
    python scripts/show_query_log.py -n 50           # last 50
    python scripts/show_query_log.py --full          # full answer text + all citations
    python scripts/show_query_log.py --date 2026-07-05
    python scripts/show_query_log.py --route general  # filter by route
    python scripts/show_query_log.py --csv > log.csv  # export question,route,conf,answer
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QLOG = ROOT / "data" / "query_log"


def _load(date: str | None) -> list[dict]:
    files = sorted(QLOG.glob("*.jsonl"))
    if date:
        files = [QLOG / f"{date}.jsonl"]
    rows: list[dict] = []
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20, help="how many recent entries")
    ap.add_argument("--full", action="store_true", help="full answer + all citations")
    ap.add_argument("--date", help="YYYY-MM-DD (default: all)")
    ap.add_argument("--route", help="filter by route (general/web/provision/rate/...)")
    ap.add_argument("--csv", action="store_true", help="emit CSV")
    args = ap.parse_args()

    rows = _load(args.date)
    if args.route:
        rows = [r for r in rows if r.get("route") == args.route]
    rows = rows[-args.n :]

    if not rows:
        print(f"No query-log entries found under {QLOG}", file=sys.stderr)
        return 1

    if args.csv:
        w = csv.writer(sys.stdout)
        w.writerow(["time", "route", "confidence", "abstained", "question",
                    "cited_documents", "answer"])
        for r in rows:
            w.writerow([r.get("time"), r.get("route"), r.get("confidence"),
                        r.get("abstained"), r.get("question"),
                        " | ".join(r.get("cited_documents") or []), r.get("answer")])
        return 0

    for r in rows:
        conf = r.get("confidence")
        conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
        print(f"\n[{r.get('time')}] route={r.get('route')} conf={conf_s} "
              f"abstained={r.get('abstained')} cites={r.get('n_citations')}"
              + (f" {r.get('latency_ms')}ms" if r.get("latency_ms") else ""))
        print(f"  Q: {r.get('question')}")
        ans = r.get("answer") or ""
        print(f"  A: {ans if args.full else ans[:200].replace(chr(10), ' ')}")
        docs = r.get("cited_documents") or []
        if docs:
            print(f"  Docs: {'; '.join(docs) if args.full else '; '.join(docs[:4])}")
    print(f"\n{len(rows)} entries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
