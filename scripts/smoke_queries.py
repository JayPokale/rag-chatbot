#!/usr/bin/env python
"""Live response-quality smoke battery — run after ANY pipeline change.

One query per route/behaviour, printed as a compact scorecard so a regression is
visible at a glance (route flip, confidence collapse, abstain where an answer is
expected, missing citations). Costs a handful of live LLM calls; needs the real
index (QDRANT_PATH) and an LLM key in .env.

Usage:
    .venv/bin/python scripts/smoke_queries.py            # scorecard (200-char heads)
    .venv/bin/python scripts/smoke_queries.py --full     # full answer texts
    GST_WEB_PROVIDER=off .venv/bin/python scripts/...    # skip the live web tier

Expected routes (laptop, statute index only):
    chitchat -> chitchat | provision/paraphrase -> provision | computation -> computation
    rate (seeded HSN) -> rate | multi_hop -> multi_hop | corpus-absent -> web or general
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QDRANT_PATH", "./qdrant_data")
os.environ.pop("QDRANT_URL", None)

BATTERY = [
    # (tag, expected routes, query)
    ("chitchat", {"chitchat"}, "hello"),
    ("provision", {"provision", "cache"},
     "What are the conditions for claiming input tax credit under Section 16?"),
    ("paraphrase", {"provision", "multi_hop", "cache"},
     "Can I claim ITC on a car bought for my business?"),
    ("computation", {"computation"},
     "How much interest do I owe on Rs 1,00,000 GST paid 30 days late?"),
    ("rate", {"rate"},
     "What is the GST rate on mobile phones HSN 8517?"),
    ("multi_hop", {"multi_hop", "provision"},
     "How does Section 16 interact with Rule 42 when inputs are used partly for exempt supplies?"),
    # hybrid = calc + legal context in one ask. Retrieval sees the calc-stripped legal
    # half (route reflects that); the exact figures ride in as a [COMPUTED] block.
    ("hybrid", {"provision", "multi_hop"},
     "Can I claim input tax credit on a car bought for my business, and how much "
     "interest do I owe on Rs 2,00,000 GST paid 45 days late?"),
    # NOTE: "latest GST Council meeting" is NOT corpus-absent — the index holds the
    # 56th-meeting doc (Sept 2025) and answers it grounded. Use a genuinely foreign
    # question so this row tests the labelled fallback chain: official web (won't have
    # UK VAT) -> open internet (route "internet", the usual winner) -> general.
    ("corpus_absent", {"general", "web", "internet"},
     "What is the VAT registration threshold in the United Kingdom?"),
]


def main() -> int:
    full = "--full" in sys.argv
    # seed the in-memory rate table (postgres is usually absent on the laptop)
    try:
        import json

        from gst_rag.config import DATA_DIR
        from gst_rag.rates.db import get_rates_db
        from gst_rag.schema import RateRow
        rows = [RateRow(**r) for r in json.loads((DATA_DIR / "rates_seed.json").read_text())]
        get_rates_db().upsert(rows)
    except Exception as e:
        print(f"(rate seed skipped: {e})")

    from gst_rag.pipeline import answer_query

    failures = 0
    for tag, expected, q in BATTERY:
        t0 = time.perf_counter()
        try:
            a = answer_query(q)
        except Exception as e:
            print(f"✗ {tag:13s} EXCEPTION: {e}")
            failures += 1
            continue
        ms = (time.perf_counter() - t0) * 1000
        ok = a.route in expected and not (a.abstained and tag != "corpus_absent")
        mark = "✓" if ok else "✗"
        if not ok:
            failures += 1
        print(f"{mark} {tag:13s} route={a.route:11s} conf={a.confidence:.2f} "
              f"abstained={a.abstained!s:5s} cites={len(a.citations)} {ms:6.0f}ms")
        body = a.text if full else a.text[:200].replace("\n", " ")
        print(f"    {body}\n")
    print(f"{'ALL GOOD' if failures == 0 else f'{failures} FAILURES'} "
          f"({len(BATTERY)} queries)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
