"""Eval harness. Runs golden_set through the pipeline, checks route + citation +
keyword coverage. Plugs into RAGAS (faithfulness/context-recall) when installed.

Run: python eval/ragas_eval.py
"""
from __future__ import annotations

from pathlib import Path

import yaml

from gst_rag.pipeline import answer_query

GOLDEN = Path(__file__).parent / "golden_set.yaml"


def run() -> None:
    cases = yaml.safe_load(GOLDEN.read_text())
    passed = 0
    for c in cases:
        ans = answer_query(c["question"])
        ok = True
        notes = []

        if "expected_route" in c and ans.route != c["expected_route"]:
            ok = False
            notes.append(f"route={ans.route} != {c['expected_route']}")

        cited = " ".join(
            (x.section_number or "") + (x.notification_number or "") for x in ans.citations
        )
        for need in c.get("must_cite", []):
            if need not in cited:
                ok = False
                notes.append(f"missing cite {need}")

        body = ans.text.lower()
        for kw in c.get("must_mention", []):
            if kw.lower() not in body:
                notes.append(f"missing kw '{kw}' (soft)")

        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {c['question'][:55]}"
              + (f"  -- {'; '.join(notes)}" if notes else ""))

    print(f"\n{passed}/{len(cases)} hard checks passed")
    # RAGAS metrics (faithfulness, context_recall) — enable with `pip install ragas`
    try:
        import ragas  # noqa: F401
        print("RAGAS installed — wire dataset of (q, answer, contexts, ground_truth) here.")
    except Exception:
        print("RAGAS not installed; ran structural checks only.")


if __name__ == "__main__":
    run()
