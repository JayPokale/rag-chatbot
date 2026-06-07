"""Grounded answer generation."""
from __future__ import annotations

from ..config import get_settings
from ..schema import RetrievalHit
from .client import get_llm
from .prompts import ANSWER_TEMPLATE, SYSTEM_GROUNDED, build_context


def generate_answer(question: str, hits: list[RetrievalHit]) -> tuple[str, str]:
    """Return (answer_text, context_used)."""
    s = get_settings()
    ctx = build_context(hits)
    prompt = ANSWER_TEMPLATE.format(context=ctx, question=question)
    text = get_llm().complete(
        prompt,
        system=SYSTEM_GROUNDED,
        model="primary",
        temperature=s.p("generation", "temperature", default=0.1),
        max_tokens=s.p("generation", "max_tokens", default=1200),
    )
    return text, ctx


def generate_answer_stream(question: str, hits: list[RetrievalHit]):
    """Stream the draft answer. Returns (token_iterator, context_used). The caller
    accumulates tokens; the final text is re-verified before being trusted."""
    s = get_settings()
    ctx = build_context(hits)
    prompt = ANSWER_TEMPLATE.format(context=ctx, question=question)
    tokens = get_llm().stream(
        prompt,
        system=SYSTEM_GROUNDED,
        model="primary",
        temperature=s.p("generation", "temperature", default=0.1),
        max_tokens=s.p("generation", "max_tokens", default=1200),
    )
    return tokens, ctx
