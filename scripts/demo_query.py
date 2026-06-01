"""One-shot query against the pipeline. Usage: python scripts/demo_query.py "..." """
from __future__ import annotations

import sys

from gst_rag.pipeline import answer_query


def main() -> None:
    q = " ".join(sys.argv[1:]) or "What is the GST treatment of ITC for motor vehicles?"
    ans = answer_query(q)
    print("=" * 70)
    print("Q:", ans.query)
    print("ROUTE:", ans.route, "| confidence:", ans.confidence,
          "| abstained:", ans.abstained, "| debated:", ans.debated)
    print("-" * 70)
    print(ans.text)
    print("-" * 70)
    print("CITATIONS:")
    for c in ans.citations:
        print(f"  {c.marker} {c.label}"
              + (f" | {c.notification_number}" if c.notification_number else "")
              + (f" | eff {c.effective_date}" if c.effective_date else "")
              + (f" | {c.source_url}" if c.source_url else ""))
    if ans.as_of:
        print("AS OF:", ans.as_of)
    print(ans.disclaimer)


if __name__ == "__main__":
    main()
