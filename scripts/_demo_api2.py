import httpx

qs = [
    "Explain ineligible ITC and what section covers it.",
    "What is RCM and explain section 9(5) of the CGST Act.",
    "What conditions must be satisfied to claim input tax credit?",
    "What are the time limits for issuing a notice under section 73?",
    "What is section 74 of the CGST Act about?",
    "What is the value of supply under GST?",
    "What is GST and how does it work?",
    "What is Rule 14A of the CGST Rules?",
    "What is the latest GST e-invoicing turnover threshold?",
    "How do I pay my GST liability online?",
]

with httpx.Client(timeout=90) as c:
    for i, q in enumerate(qs, 1):
        print("\n" + "=" * 92)
        print(f"Q{i}: {q}")
        print("-" * 92)
        try:
            a = c.post("http://localhost:8000/query", json={"query": q}).json()
            cites = [(x.get("label") or x.get("doc_id")) for x in (a.get("citations") or [])][:4]
            print(f"ROUTE: {a.get('route')} | conf: {round(a.get('confidence') or 0, 3)} | abstained: {a.get('abstained')}")
            print(f"CITES: {cites}")
            print("ANS:", (a.get("text") or "")[:1100])
        except Exception as e:
            print("[ERROR]", e)
