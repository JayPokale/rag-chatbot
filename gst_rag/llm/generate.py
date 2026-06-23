"""Grounded answer generation."""
from __future__ import annotations

from ..config import get_settings
from ..schema import RetrievalHit
from .client import get_llm
from .prompts import (
    ANSWER_TEMPLATE,
    GENERAL_TEMPLATE,
    SYSTEM_GENERAL,
    SYSTEM_GROUNDED,
    build_context,
)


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


def general_answer(question: str) -> str:
    """Plain-language, general-knowledge GST answer used ONLY as the assistant fallback
    when grounded retrieval can't answer (see pipeline). No document context — the model
    is told not to invent specific numbers/citations. Returns the client's stub marker
    when no live LLM is configured, so the caller can fall back to a hard abstain instead
    of emitting a useless stub."""
    s = get_settings()
    prompt = GENERAL_TEMPLATE.format(question=question)
    return get_llm().complete(
        prompt,
        system=SYSTEM_GENERAL,
        model="primary",
        temperature=s.p("general_fallback", "temperature", default=0.3),
        max_tokens=s.p("general_fallback", "max_tokens", default=700),
    )
