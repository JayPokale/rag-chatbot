import json
import httpx

qs = [
 "What is DRC-01 and when does the department issue it to a taxpayer?",
 "What is GSTR-1 and when does a taxpayer need to file it?",
 "What is section 74 of the CGST Act about?",
 "Which return does a composition taxpayer file, and what is its frequency and due date?",
 "What is RCM and explain section 9(5) of the CGST Act.",
 "What are the time limits for issuing a notice under section 73 of the CGST Act?",
 "What is Rule 14A of the CGST Rules?",
 "What is TDS under GST?",
 "What is the definition of supply under GST?",
 "I have a GST liability of Rs.18,000. How can I pay it?",
 "For FY 2022-23, which GST rates were amended?",
]

with httpx.Client(timeout=120) as c:
    for i, q in enumerate(qs, 1):
        print("\n" + "=" * 92)
        print(f"Q{i}: {q}")
        print("-" * 92)
        try:
            a = c.post("http://localhost:8000/query", json={"query": q}).json()
            cites = [(x.get("label") or x.get("doc_id")) for x in (a.get("citations") or [])][:5]
            print(f"ROUTE: {a.get('route')} | abstained: {a.get('abstained')} | conf: {round(a.get('confidence') or 0, 3)}")
            print(f"CITES: {cites}")
            print("ANS:", (a.get("text") or "")[:1400])
        except Exception as e:
            print("[ERROR]", e)
