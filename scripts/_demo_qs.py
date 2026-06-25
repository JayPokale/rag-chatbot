import time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
import gst_rag.llm.generate as gen

qs = [
 "Explain Ineligible ITC. For what kind of purchases can a user not avail ITC? What are the sections covering it? What are the latest rules and amendments, and in which return must the taxpayer submit those details?",
 "What is DRC-01? When will the department issue DRC-01 to taxpayers?",
 "What is GSTR-01? When does a taxpayer need to file it?",
 "What is u/s 74 of the CGST Act?",
 "Which return does a composition taxpayer need to file? Its frequency and due date?",
 "Explain GST Returns in brief and concise way.",
 "What is GST?",
 "What is RCM and explain section 9(5) of CGST Act?",
 "How to pay GST liability / GST tax?",
 "What are the time limits for section 73 of CGST Act?",
 "What are the late fees for GSTR-9 and GSTR-9C?",
 "What is Rule 14A of CGST Rules?",
 "What is TDS under GST?",
 "What is the GST Registration Process?",
 "I applied for GST registration and got GST REG-03. What is GST REG-03?",
 "I have a GST liability of Rs.18,000. How can I pay it?",
 "Can I pay GST amount through UPI or netbanking?",
 "What is the definition of supply under GST?",
 "For FY 2022-23, what GST rates were amended?",
]

for i, q in enumerate(qs, 1):
    print("\n" + "=" * 90)
    print(f"Q{i}: {q}")
    print("-" * 90)
    try:
        print(gen.general_answer(q).strip())
    except Exception as e:
        print("[ERROR]", e)
    time.sleep(0.4)
