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


def build_context(hits, max_block_chars: int = 1800, total_char_budget: int = 10000) -> str:
    """Assemble cited context blocks under a size budget.

    Real statute sections (parent_text) can be large; without a cap the prompt
    overflows the LLM request limit (Groq returns 413). Truncate each block and
    stop once the total budget is hit, preserving [n] markers for citations.

    Budget kept modest (10k chars ~ 2.5k tokens) so the generate + verify passes fit
    the free-tier tokens-per-minute cap — an over-large context was a top contributor
    to the 429 -> stub problem. The top ~4-5 reranked provisions still fit, which is
    what a grounded GST answer needs. Widen once the LLM is self-hosted.
    """
    blocks = []
    used = 0
    for i, h in enumerate(hits, 1):
        ch = h.chunk
        # small-to-big feeds the parent section for context, but a parent larger than
        # the block budget is truncated FROM THE TOP — which can drop the very clause
        # that matched (e.g. §17(5)(a) motor vehicles sits deep in a long §17, so a
        # top-truncated parent shows only §17(1)-(2) and the LLM says "context doesn't
        # mention motor vehicles"). When the parent overflows, use the precise matched
        # chunk text instead, so the relevant provision is never truncated away.
        full = ch.parent_text or ch.text or ""
        body = (full if len(full) <= max_block_chars else (ch.text or full))[:max_block_chars]
        ref = ch.meta.cite_label()
        eff = ch.meta.effective_date or "n/a"
        # 6.B: definition hits are labeled so the LLM knows they define a term
        label = "[definition] " if getattr(h, "source", None) == "definition" else ""
        block = f"[{i}] {label}({ref} | effective {eff})\n{body}"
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
