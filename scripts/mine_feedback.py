"""Mine the audit log for /feedback records (plan 2.3).

The /feedback endpoint writes thumbs up/down into the append-only audit JSONL, but nothing
consumed it. This turns thumbs-DOWN into (a) new eval-question candidates and (b) a
hard-negatives file for future reranker tuning. Dedups by normalized query.

Usage:
    python scripts/mine_feedback.py                 # scan data/audit/*.jsonl
    python scripts/mine_feedback.py --audit PATH    # scan a specific file/dir
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = ROOT / "data" / "audit"
OUT_CANDIDATES = ROOT / "evals" / "feedback_candidates.jsonl"
OUT_HARDNEG = ROOT / "eval-out" / "hard_negatives.jsonl"


def _iter_records(path: Path):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for f in files:
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _norm(q: str) -> str:
    return " ".join((q or "").lower().split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default=str(DEFAULT_AUDIT))
    args = ap.parse_args()

    path = Path(args.audit)
    if not path.exists():
        print(f"no audit path at {path} — nothing to mine")
        return 0

    down, up, seen = [], 0, set()
    for rec in _iter_records(path):
        if "feedback" not in rec:
            continue
        if rec["feedback"] is True:
            up += 1
            continue
        # thumbs-down
        q = rec.get("query", "")
        key = _norm(q)
        if not key or key in seen:
            continue
        seen.add(key)
        down.append(rec)

    OUT_CANDIDATES.parent.mkdir(parents=True, exist_ok=True)
    OUT_HARDNEG.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CANDIDATES.open("w") as f:
        for rec in down:
            f.write(json.dumps({"q": rec.get("query", ""),
                                "note": "from thumbs-down feedback"}) + "\n")
    with OUT_HARDNEG.open("w") as f:
        for rec in down:
            f.write(json.dumps({"query": rec.get("query", ""),
                                "answer": rec.get("answer", ""),
                                "note": rec.get("note")}) + "\n")

    print(f"feedback mined: {up} positive, {len(down)} unique negative")
    print(f"  -> {OUT_CANDIDATES.relative_to(ROOT)} ({len(down)} eval candidates)")
    print(f"  -> {OUT_HARDNEG.relative_to(ROOT)} ({len(down)} hard negatives)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
