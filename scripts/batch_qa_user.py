"""Run the user's question battery through the pipeline, write full Q&A to markdown.
Incremental writes so a throttle-kill still leaves a usable file."""
import sys
import time

OUT = sys.argv[1] if len(sys.argv) > 1 else "tmp/batch_qa_user.md"

QUESTIONS = [
    "explain about Ineligible ITC? For what kind of purchases user can't availe ? What are the sections in it. What are the latest rules and amendments. In which return taxpayer need to submit those details",
    "What is DRC 01 ? When will department issue DRC 01 to taxpayers?",
    "What is GStR 01 ? When a taxpayer need to file that?",
    "what is u/s74",
    "which return composite taxpayer need to file ? its frequency of filling and due date for filing ?",
    "tell me about Gst Returns in brief & in concise way ?",
    "what is GST",
    "What is GST ?",
    "what is RCM and explain section sec 9(5)",
    "How to Pay GST tax ?",
    "timelimits for sec 73",
    "how to pay Gst liability ?",
    "late fees for GSTR-09 and 9c?",
    "Rule 14A of CGST Rules",
    "What is TDS under GST?",
    "GST Registration Process?",
    "I applied for Gst Registation , i got GST Reg 03 , what is GST Reg 03 ?",
    "i have GST liability of Rs.18,000 .How can i pay ?",
    "Can i pay GST amount through UPI or netbanking ?",
    "supply definition",
    "F.y 2022-23 what are the rates ammended",
    "how many types of registrations are there in GST",
    "explain rule 42 & also calculation",
    "what is section 50 of gst",
    "How Many Types of registrations under GST",
    "Time limit to issue notice under section 74A of CGST Act,2017?",
    "explain categories of refunds to claim in gst",
    "Types of Registration for Tax Deductor",
    "Impact on Pricing of Outward Supplies Exempt from Tax",
    "Pls Explain Registration procedure for TDS",
    "Please expalin about Non resident taxable person?",
    "Who is NRTP?",
    "explain TCS provisions",
    "what is the threshold limit for registering under GST?",
    "what is section 17(5)",
    "What is GSTR3B?",
    "what are covered in section 17(5)",
    "What are the Fields Contains In Form REG01",
    "what are the due dates for all GST returns?",
    "Gst rules for e-commerce transactions",
    "Types of Refunds under GST",
    "Does section 73 & 74 subsumed to section 74A",
    "explain DRC series of forms",
    "Implications for incorrect issuance of invoice for export of services and claim of refund of input tax credit on the basis of such export of service related invoices",
    "in which form gst registration has to be applied",
    "Can i file gstr 3b without filing gstr 1",
    "explain place of supply in case of movement of goods",
    "timelimit to issue credit note against b2b invoice",
    "what are the goods liable for RCM under section 9(3)?",
    "what is section 34(2) of gst",
    "what is section 16 covered in gst",
    "what is GSTR 01",
    "GSTR -1",
    "How to pay GST tax",
    "Monthly payment of GST liability",
    "What is ARN?",
    "Time of Supply in GST",
    "what is the penalty under section 73",
    "explain section 9(5)",
    "what is section 17(5) in gst",
    "what is sec 52 in gst",
    "what is composition scheme",
    "explain TCS provision along with the applicability & conditions with example",
    "what is electronic credit ledger",
    "what type of payments i need to make in electronic cash ledger",
    "what is section 61 of gst",
    "what is section 64 of gst",
    "what is section 9(5)",
]


def main():
    from gst_rag.pipeline import answer_query

    with open(OUT, "w") as f:
        f.write("# GST RAG — user question battery (post-fix build)\n\n")
        f.write(f"{len(QUESTIONS)} questions · live pipeline · each answer shows route, "
                "confidence, and the official citations it was grounded in.\n\n")
        f.write("| # | Question | Route | Conf | Cited |\n|---|---|---|---|---|\n")
        summary_rows = []
        f.flush()
        details = []
        for i, q in enumerate(QUESTIONS, 1):
            t = time.perf_counter()
            try:
                a = answer_query(q)
                dt = round(time.perf_counter() - t, 1)
                cites = [c.label for c in (a.citations or [])] or ["—"]
                cite_short = (cites[0].split(" — ")[-1] if cites[0] != "—" else "—")
                summary_rows.append(
                    f"| {i} | {q[:55].replace('|', '/')} | {a.route} | "
                    f"{round(a.confidence or 0, 3)} | {cite_short[:28]} |")
                details.append(
                    f"## Q{i}. {q}\n\n"
                    f"**Route:** `{a.route}` · **Confidence:** {round(a.confidence or 0, 3)} · "
                    f"**Abstained:** {a.abstained} · **{dt}s**\n\n"
                    f"**Citations:** {', '.join(cites)}\n\n"
                    f"{(a.text or '_(empty)_').strip()}\n\n---\n")
            except Exception as e:
                summary_rows.append(f"| {i} | {q[:55]} | ERROR | 0 | — |")
                details.append(f"## Q{i}. {q}\n\n[ERROR] {e}\n\n---\n")
            # rewrite whole file each iteration (summary table + details) for a live doc
            with open(OUT, "w") as f2:
                f2.write("# GST RAG — user question battery (post-fix build)\n\n")
                f2.write(f"{len(QUESTIONS)} questions · live pipeline · {i} done.\n\n")
                f2.write("| # | Question | Route | Conf | Cited |\n|---|---|---|---|---|\n")
                f2.write("\n".join(summary_rows) + "\n\n## Full answers\n\n")
                f2.write("\n".join(details))
            print(f"Q{i:02d} {a.route if 'a' in dir() else '?':11} {q[:44]}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
