"""Grounded answer generation."""
from __future__ import annotations

import re

from ..config import get_settings
from ..schema import RetrievalHit
from .client import get_llm
from .prompts import (
    ANSWER_TEMPLATE,
    BLEND_FALLBACK_TEMPLATE,
    GENERAL_GROUNDED_TEMPLATE,
    GENERAL_TEMPLATE,
    SYSTEM_BLEND_FALLBACK,
    SYSTEM_GENERAL,
    SYSTEM_GROUNDED,
    SYSTEM_GROUNDED_BLEND,
    SYSTEM_WEB,
    WEB_SUMMARY_TEMPLATE,
    build_context,
)


def _grounded_system() -> str:
    """Strict context-only system, or the blended grounded+own-knowledge system when
    generation.blend_mode is on (one woven answer; specifics stay cited + verified)."""
    return (SYSTEM_GROUNDED_BLEND
            if get_settings().p("generation", "blend_mode", default=False)
            else SYSTEM_GROUNDED)


_COMPUTED_HEADER = (
    "\n\n[COMPUTED] Deterministic statutory-calculator result — authoritative for the "
    "arithmetic. Use these figures VERBATIM in the answer (never recompute or round "
    "differently); cite the named provision in prose, no [n] marker for this block:\n"
)


def _with_computed(ctx: str, computed: str | None) -> str:
    """Append the deterministic engine's result to the generation context (hybrid
    calc+context questions). The block carries no [n] marker so citation resolution
    is untouched, and it is part of `ctx` so the verifier grounds the figures."""
    return ctx + _COMPUTED_HEADER + computed if computed else ctx


def generate_answer(question: str, hits: list[RetrievalHit],
                    computed: str | None = None) -> tuple[str, str]:
    """Return (answer_text, context_used)."""
    s = get_settings()
    ctx = _with_computed(build_context(hits), computed)
    prompt = ANSWER_TEMPLATE.format(context=ctx, question=question)
    text = get_llm().complete(
        prompt,
        system=_grounded_system(),
        model="primary",
        temperature=s.p("generation", "temperature", default=0.1),
        max_tokens=s.p("generation", "max_tokens", default=1200),
    )
    return text, ctx


def generate_answer_stream(question: str, hits: list[RetrievalHit],
                           computed: str | None = None, emit_think: bool = False):
    """Stream the draft answer. Returns (token_iterator, context_used). The caller
    accumulates tokens; the final text is re-verified before being trusted.
    emit_think=True switches the iterator to ('think'|'answer', text) tuples so the
    reasoning phase can be surfaced live (see LLMClient.stream)."""
    s = get_settings()
    ctx = _with_computed(build_context(hits), computed)
    prompt = ANSWER_TEMPLATE.format(context=ctx, question=question)
    tokens = get_llm().stream(
        prompt,
        system=_grounded_system(),
        model="primary",
        temperature=s.p("generation", "temperature", default=0.1),
        max_tokens=s.p("generation", "max_tokens", default=1200),
        emit_think=emit_think,
    )
    return tokens, ctx


def general_answer(question: str, hits: list[RetrievalHit] | None = None,
                   computed: str | None = None) -> str:
    """Plain-language GST answer used as the assistant fallback when grounded retrieval
    can't pass the confidence gate (see pipeline). When `hits` are supplied (1.1), the top
    excerpts are shown to the model so it can answer OPEN-BOOK from the actual corpus
    instead of pure memory (the source of the worst fabrications); without hits it stays
    closed-book. Either way the model is told not to invent specifics it cannot see.
    Returns the client's stub marker when no live LLM is configured, so the caller can fall
    back to a hard abstain instead of emitting a useless stub."""
    s = get_settings()
    if hits:
        excerpts = build_context(hits[:3])
        prompt = GENERAL_GROUNDED_TEMPLATE.format(question=question, excerpts=excerpts)
    else:
        prompt = GENERAL_TEMPLATE.format(question=question)
    if computed:
        # hybrid calc+context: the deterministic engine already did the arithmetic —
        # the model must use those figures verbatim, never re-derive them (LLM math
        # measured wrong: ₹4,438.36 became "Rs 3,000" when left to its own devices).
        prompt += (
            "\n\nA deterministic statutory calculator has ALREADY computed the arithmetic "
            "for this question:\n" + computed +
            "\nUse these exact figures verbatim in your answer — do not recompute, "
            "re-round, or estimate them."
        )
    return get_llm().complete(
        prompt,
        system=SYSTEM_GENERAL,
        model="primary",
        temperature=s.p("general_fallback", "temperature", default=0.3),
        max_tokens=s.p("general_fallback", "max_tokens", default=700),
    )


def _blend_prompt(question: str, hits: list[RetrievalHit] | None,
                  web, computed: str | None) -> str:
    """Prompt for the blended fallback. `web` is an orchestration WebResult or None.
    Callers slice `hits` themselves and MUST resolve [n] citations against the same
    slice they pass here (build_context numbers blocks in list order)."""
    excerpts = build_context(hits) if hits else "(no relevant extracts were found)"
    web_text = (web.text or "").strip()[:6000] if web is not None else ""
    prompt = BLEND_FALLBACK_TEMPLATE.format(
        question=question,
        excerpts=excerpts,
        url=(web.url if web is not None else "none"),
        web=web_text or "(no web source was available)",
    )
    if computed:
        prompt += (
            "\n\nA deterministic statutory calculator has ALREADY computed the arithmetic "
            "for this question:\n" + computed +
            "\nUse these exact figures verbatim in your answer — do not recompute, "
            "re-round, or estimate them."
        )
    return prompt


def blended_answer(question: str, hits: list[RetrievalHit] | None = None,
                   web=None, computed: str | None = None) -> str:
    """ONE pass over all three evidence tiers — corpus extracts (citable [n]), a fetched
    web page, own knowledge — trust-ordered corpus > web > memory. Replaces the old
    fallback chain's summarise -> summarise -> general sequence (3 LLM calls, earlier
    tiers' work discarded). Returns the stub marker when no live LLM is configured."""
    s = get_settings()
    return get_llm().complete(
        _blend_prompt(question, hits, web, computed),
        system=SYSTEM_BLEND_FALLBACK,
        model="primary",
        temperature=s.p("general_fallback", "temperature", default=0.3),
        max_tokens=s.p("general_fallback", "max_tokens", default=700),
    )


def blended_answer_stream(question: str, hits: list[RetrievalHit] | None = None,
                          web=None, computed: str | None = None,
                          emit_think: bool = False):
    """Streaming twin of blended_answer, so fallback answers stream like grounded ones
    instead of leaving the UI caret dead while a non-streamed tier chain runs.
    emit_think=True -> ('think'|'answer', text) tuples (see LLMClient.stream)."""
    s = get_settings()
    return get_llm().stream(
        _blend_prompt(question, hits, web, computed),
        system=SYSTEM_BLEND_FALLBACK,
        model="primary",
        temperature=s.p("general_fallback", "temperature", default=0.3),
        max_tokens=s.p("general_fallback", "max_tokens", default=700),
        emit_think=emit_think,
    )


# fix B: a section/rule number or a rate in the "general context" supplement means the
# model ignored the no-citation rule -> drop the whole supplement so the cited answer keeps
# the ONLY citations. High-precision (number-anchored), so plain prose isn't rejected.
_SUPP_FORBIDDEN = re.compile(r"\b(?:section|sec\.?|rule)\s*\d|\d+\s*%|₹|\brs\.?\s*\d", re.I)

_SUPP_SYS = (
    "You add brief, plain-language general context to a GST answer that was already given "
    "from official sources. You are a helpful tax explainer, not a citation engine."
)
_SUPP_PROMPT = (
    "An official, source-cited answer was already given for the question below. Add at "
    "most 2-3 sentences of helpful GENERAL context a practitioner might add — practical "
    "clarification, a common pitfall, or plain-language framing.\n"
    "STRICT RULES:\n"
    "- Do NOT cite or invent any section numbers, rule numbers, rates, dates, or form "
    "names — those belong to the official answer.\n"
    "- Do NOT repeat what the answer already says.\n"
    "- If you have nothing genuinely useful to add, output exactly: NONE\n\n"
    "QUESTION: {q}\n\nOFFICIAL ANSWER:\n{ans}\n\nGENERAL CONTEXT:"
)


def general_supplement(question: str, grounded_answer: str) -> str:
    """Short model-knowledge note to fence onto a GROUNDED answer (fix B). Returns "" when
    the model declines (NONE), is stubbed, or breaks the no-citation rule — so the cited
    answer is never polluted with un-sourced section/rate claims."""
    s = get_settings()
    llm = get_llm()
    if not llm.is_real:
        return ""
    try:
        out = llm.complete(
            _SUPP_PROMPT.format(q=question, ans=grounded_answer[:1500]),
            system=_SUPP_SYS, model="small",
            temperature=s.p("generation", "supplement_temperature", default=0.3),
            max_tokens=s.p("generation", "supplement_max_tokens", default=220),
        ).strip()
    except Exception:
        return ""
    if not out or out.upper().startswith("NONE") or out.startswith("[STUB"):
        return ""
    if _SUPP_FORBIDDEN.search(out):           # leaked a citation/rate -> distrust, drop
        return ""
    return out


def web_summarize(question: str, source_text: str, url: str) -> str:
    """Condense a fetched OFFICIAL-source page into a tight answer to `question`. The
    source is trusted (allowlist-checked + injection-scanned upstream), so quoting its
    specific figures is allowed — but the model is told to use ONLY the source text.
    Returns the client's stub marker when no live LLM is configured, so the caller can
    fall back to presenting the raw snippet instead of a useless stub."""
    s = get_settings()
    # qwen3.x are hybrid THINKING models: by default they emit a <think>…</think> chain
    # before the answer, which wastes the token budget and would leak into the reply. This
    # is an extractive task — no deliberation needed — so request non-thinking mode
    # (`/no_think`, honoured by qwen3.x; harmless text to other models) and strip any think
    # block defensively in case one slips through.
    prompt = WEB_SUMMARY_TEMPLATE.format(question=question, url=url, source=source_text)
    out = get_llm().complete(
        prompt,
        system=SYSTEM_WEB,
        model=s.p("orchestration", "web_summary_model", default="qwen/qwen3.6-27b"),
        temperature=s.p("orchestration", "web_summary_temperature", default=0.1),
        max_tokens=s.p("orchestration", "web_summary_max_tokens", default=600),
    )
    # reasoning_effort="none" is applied automatically for qwen by the client, so no
    # <think> trace is emitted; _strip_think stays as belt-and-suspenders.
    return _strip_think(out)


_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*$", re.S | re.I)   # unclosed (budget cut mid-think)


def _strip_think(text: str) -> str:
    """Remove qwen-style <think> reasoning so only the answer remains. A closed block
    ("<think>…</think> answer") leaves the answer; an UNCLOSED one (truncated mid-think)
    drops from the tag to the end — what follows is reasoning, not answer. Primary defence
    is Groq reasoning_format=hidden; this is the belt-and-suspenders for a leaked tag."""
    if "<think>" not in text.lower():
        return text.strip()
    cleaned = _THINK_BLOCK.sub("", text)
    if "<think>" in cleaned.lower():               # still open -> drop from the tag onward
        cleaned = _THINK_OPEN.sub("", cleaned)
    return cleaned.strip()
