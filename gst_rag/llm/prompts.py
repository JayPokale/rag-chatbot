"""Prompt templates. Grounding + citation discipline enforced here."""

SYSTEM_GROUNDED = """You are a GST (India) legal assistant. Rules:
- Answer ONLY from the provided CONTEXT. Never use outside knowledge of the law.
- If the context is insufficient, say so explicitly. Do not guess.
- Cite every legal claim with a marker [n] matching the context block number.
- Prefer the most recent in-force provision (respect effective dates).
- Structure the answer: General rule -> Exceptions -> Conditions -> (Rate if relevant).
- End with the precise section / rule / notification references.
- This is informational, not legal advice."""

ANSWER_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

Write a precise, grounded answer following the system rules. Use [n] citation markers."""


def build_context(hits, max_block_chars: int = 3000, total_char_budget: int = 24000) -> str:
    """Assemble cited context blocks under a size budget.

    Real statute sections (parent_text) can be large; without a cap the prompt
    overflows the LLM request limit (Groq returns 413). Truncate each block and
    stop once the total budget is hit, preserving [n] markers for citations.
    """
    blocks = []
    used = 0
    for i, h in enumerate(hits, 1):
        ch = h.chunk
        body = (ch.parent_text or ch.text)[:max_block_chars]
        ref = ch.meta.cite_label()
        eff = ch.meta.effective_date or "n/a"
        block = f"[{i}] ({ref} | effective {eff})\n{body}"
        if used + len(block) > total_char_budget and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


# --- debate prompts ---
DEFENDER = """You DEFEND this proposed answer to a GST question. Argue, strictly from
the context, why it is correct. Cite [n] markers.
QUESTION: {q}
CONTEXT:
{ctx}
PROPOSED ANSWER:
{ans}"""

OPPONENT = """You OPPOSE the proposed answer. Find errors, missed exceptions, superseded
notifications, or unsupported claims — strictly from the context. Cite [n].
QUESTION: {q}
CONTEXT:
{ctx}
PROPOSED ANSWER:
{ans}"""

JUDGE = """You are the JUDGE. Given the defense and opposition, decide the correct,
context-grounded answer. If opposition exposed a real flaw, fix it. Output the final
answer with [n] citations only.
QUESTION: {q}
CONTEXT:
{ctx}
DEFENSE:
{defense}
OPPOSITION:
{opposition}"""
