"""Phase 2: run the FULL pipeline on the eval queries and report route / abstained /
confidence / answer snippet. Paced to avoid free-tier 429. Stub answers (LLM throttled
/ offline) are labelled LLM-DOWN so they aren't confused with a logic abstain."""
import os, sys, time
sys.path.insert(0, os.getcwd())
from gst_rag.pipeline import answer_query

QUERIES = [
    "explain about Ineligible ITC? For what kind of purchases user can't avail? What sections, latest rules/amendments, and in which return are those details submitted?",
    "What is DRC 01 ? When will department issue DRC 01 to taxpayers?",
    "What is GStR 01 ? When a taxpayer need to file that?",
    "what is u/s74",
    "which return composite taxpayer need to file ? its frequency of filling and due date for filing ?",
    "tell me about Gst Returns in brief & in concise way ?",
    "what is GST",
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
]

for q in QUERIES:
    try:
        a = answer_query(q)
        stub = a.text.lstrip().startswith("[STUB ANSWER")
        tag = "LLM-DOWN" if stub else ("ABSTAIN" if a.abstained else "ANSWER ")
        snip = " ".join(a.text.split())[:140]
        print(f"\n[{tag}] route={a.route:10} conf={a.confidence:.2f} | {q[:50]}")
        print(f"        {snip}")
    except Exception as e:
        print(f"\n[ERROR] {q[:50]} -> {type(e).__name__}: {e}")
    time.sleep(3)  # pace LLM calls (free-tier 429 guard)
