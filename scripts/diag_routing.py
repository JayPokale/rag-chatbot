"""Phase 1: route + normalization for the eval queries. No models, no LLM — pure
regex understanding + router, so it's instant and memory-free. Shows which queries
normalization fixed, which route is taken, and whether the general fallback can fire."""
import os, sys
sys.path.insert(0, os.getcwd())
from gst_rag.query.understanding import understand
from gst_rag.query.router import route, Route

QUERIES = [
    "explain about Ineligible ITC? For what kind of purchases user can't availe? What are the sections in it. What are the latest rules and amendments. In which return taxpayer need to submit those details",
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
]
# routes that abstain WITHOUT the general fallback (rate/computation return early)
BYPASS = {Route.rate, Route.computation}

for q in QUERIES:
    qa = understand(q)
    r = route(qa)
    fb = "—(bypass)" if r in BYPASS else "fallback-OK"
    # show only the canonical tokens normalization injected (the "(...)" parts)
    import re
    injected = re.findall(r"\(([^)]*)\)", qa.normalized)
    inj = "; ".join(t for t in injected if "-" in t or "section" in t)[:60]
    print(f"[{r.value:11}] {fb:11} | {q[:46]:46} | {inj}")
