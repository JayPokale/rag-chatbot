"""Answer a curated set of questions and write a human-readable Q&A markdown file.
Writes incrementally so a mid-run kill still leaves a usable file.
Usage: python scripts/sample_qa.py [out.md]
"""
import sys
import time

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/sample_qa.md"

# Curated: the formerly-broken cases first, then a few already-working provision queries.
QUESTIONS = [
    "Who is NRTP?",
    "What is TDS under GST?",
    "explain TCS provisions",
    "which return composite taxpayer need to file?",
    "Types of Refunds under GST",
    "what is the threshold limit for registering under GST?",
    "timelimit to issue credit note against b2b invoice",
    "what is section 17(5)",
    "what are the goods liable for RCM under section 9(3)?",
    "what is section 50 of gst",
]


def main():
    from gst_rag.pipeline import answer_query

    with open(OUT, "w") as f:
        f.write("# GST RAG — sample questions & answers\n\n")
        f.write("Generated live from the pipeline (post-fix build). Each answer shows the "
                "route, confidence, and the official citations it was grounded in.\n\n")
        f.flush()
        for i, q in enumerate(QUESTIONS, 1):
            t = time.perf_counter()
            try:
                a = answer_query(q)
                dt = round(time.perf_counter() - t, 1)
                cites = [c.label for c in (a.citations or [])] or ["—"]
                block = (
                    f"## Q{i}. {q}\n\n"
                    f"**Route:** `{a.route}` · **Confidence:** {round(a.confidence or 0, 3)} · "
                    f"**Abstained:** {a.abstained} · **{dt}s**\n\n"
                    f"**Citations:** {', '.join(cites)}\n\n"
                    f"{(a.text or '_(empty)_').strip()}\n\n---\n\n"
                )
            except Exception as e:
                block = f"## Q{i}. {q}\n\n[ERROR] {e}\n\n---\n\n"
            f.write(block)
            f.flush()
            print(f"Q{i:02d} done: {q[:40]}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
