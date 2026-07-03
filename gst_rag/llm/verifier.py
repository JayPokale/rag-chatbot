"""Faithfulness verifier — always on.

Checks the answer is grounded in the retrieved context. The critic judges ONLY
against that context (never its own knowledge of the law), and any flag that does
not map back to a real sentence in the answer is dropped. That filter is what
makes a small critic safe: it strips the model's own inventions, rewrites, and
outside-law opinions, leaving only genuine "this claim is not in the sources"
findings. Flags are surfaced, never silently dropped — tax law needs a paper trail.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from ..config import get_settings
from .client import get_llm

_CRITIC = """You verify whether an ANSWER is grounded in the provided CONTEXT.
Your only task: find sentences in the ANSWER whose factual claim is absent from the CONTEXT.

RULES:
- Judge ONLY against the CONTEXT below. Never use outside knowledge of GST or any law.
- Paraphrasing, summarising, or combining several context blocks counts as SUPPORTED.
- A claim carrying a marker [n] whose context block contains that claim is SUPPORTED.
- Do NOT rewrite, correct, or comment on the answer. Do NOT suggest a better answer.
- Flag a sentence ONLY when its factual claim appears nowhere in the CONTEXT.

Return STRICT JSON and nothing else:
{{"unsupported": ["<sentence copied verbatim from the ANSWER>", ...]}}
If every sentence is grounded, return {{"unsupported": []}}.

CONTEXT:
{ctx}

ANSWER:
{ans}"""


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;:])\s+|\n+", text)
    return [s.strip() for s in parts if len(s.strip()) > 15]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _lexical_support(sentence: str, context: str) -> float:
    toks = _words(sentence)
    if not toks:
        return 1.0
    return len(toks & _words(context)) / len(toks)


# An honest "the context doesn't cover this" sentence makes NO factual claim to
# ground — it IS the abstention. Flagging it as "unsupported" is a false positive,
# so these meta-statements are excluded from the unsupported list (real factual
# claims are still checked normally).
_INSUFFICIENCY = re.compile(
    r"context (?:provided |here )?does not|"
    r"\binsufficient\b|not (?:enough|sufficient) (?:context|information)|"
    r"cannot be (?:answered|determined)|not possible to determine|"
    # text-about-the-text verbs only (contain/mention/...): a meta-statement of what
    # the sources do/don't say. Deliberately NOT allow/permit/apply — those are real
    # legal claims ("section 17 does not allow credit") that must stay checkable.
    r"do(?:es)? not (?:contain|provide|mention|reference|address|cover|specify|discuss)|"
    r"no (?:relevant|sufficient) (?:information|context|provision)|"
    r"unable to (?:answer|determine)|consult a (?:gst )?professional",
    re.I,
)


def _is_insufficiency(s: str) -> bool:
    return bool(_INSUFFICIENCY.search(s))


# A "specific" = a concrete legal fact that is dangerous if wrong: a section/rule/
# notification/form number, a rate, a money amount, a time limit, a year. In blend mode
# the answer deliberately mixes cited specifics with uncited general framing — so a flagged
# sentence carrying NO specific can't assert a wrong number (it's just framing) and is not a
# faithfulness risk. Keep only flags that DO carry a specific, so the verifier polices the
# numbers (its real job) without nuking legitimate plain-language explanation.
_SPECIFIC = re.compile(
    r"\b(?:section|sec\.?|rule|notification|notif\.?|form|gstr|drc|reg|cmp|pmt|asmt|rfd)\s*-?\s*\d"
    r"|\d+\s*%|₹|\brs\.?\s*\d"
    r"|\b\d+\s*(?:days?|months?|years?)\b"
    r"|\b(?:19|20)\d{2}\b",
    re.I,
)


def _norm_specific(tok: str) -> str:
    """Canonicalise a specific token for context membership: lowercase, drop spaces and
    hyphens so 'GSTR-1' / 'GSTR 1' / 'gstr1' compare equal, and 'section 17' ~ 'section17'."""
    return re.sub(r"[\s\-]+", "", tok.lower())


def _ungrounded_specific(sentence: str, context: str) -> bool:
    """True iff the sentence states a SPECIFIC (section/rate/date/form number) whose value
    is NOT present in the context. A specific that DOES appear in context is grounded — so a
    framing sentence that merely names the cited form ('GSTR-1 acts as a sales register')
    isn't treated as a risk. Only an unsupported number/section/date keeps the flag."""
    ctx = _norm_specific(context)
    for m in _SPECIFIC.finditer(sentence):
        if _norm_specific(m.group(0)) not in ctx:
            return True
    return False


def _parse_unsupported(raw: str) -> Optional[list[str]]:
    """Extract the JSON object from the critic reply. None if unparseable."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except Exception:
        return None
    items = data.get("unsupported")
    if not isinstance(items, list):
        return None
    return [str(x) for x in items]


def _real_flags(flagged: list[str], answer: str, threshold: float) -> list[str]:
    """Keep only flags that map to an actual answer sentence — drops critic inventions."""
    ans_sents = _sentences(answer)
    kept = []
    for f in flagged:
        fw = _words(f)
        if fw and any(_jaccard(fw, _words(s)) >= threshold for s in ans_sents):
            kept.append(f.strip())
    return kept


def verify(answer: str, context: str) -> dict:
    """Return {'ok': bool, 'unsupported': [...], 'method': str}."""
    if not answer.strip():
        return {"ok": True, "unsupported": [], "method": "empty"}

    # blend mode: the answer intentionally carries uncited general framing alongside cited
    # specifics, so the verifier only polices ungrounded SPECIFICS (numbers/sections/dates).
    blend = bool(get_settings().p("generation", "blend_mode", default=False))
    llm = get_llm()
    if llm.is_real:
        cfg = get_settings()
        model = cfg.p("verifier", "model", default="small")
        threshold = float(cfg.p("verifier", "fuzzy_threshold", default=0.6))
        raw = llm.complete(
            _CRITIC.format(ctx=context, ans=answer),
            model=model, temperature=0.0, max_tokens=500,
        )
        flagged = _parse_unsupported(raw)
        if flagged is not None:
            real = _real_flags(flagged, answer, threshold)
            real = [s for s in real if not _is_insufficiency(s)]
            if blend:                         # only ungrounded specifics; framing allowed
                real = [s for s in real if _ungrounded_specific(s, context)]
            return {"ok": not real, "unsupported": real, "method": "llm_critic"}
        # unparseable critic reply -> fall through to the lexical heuristic below

    sentences = _sentences(answer)
    unsupported = [
        s for s in sentences
        if _lexical_support(s, context) < 0.3 and not _is_insufficiency(s)
        and (not blend or _ungrounded_specific(s, context))  # blend: ungrounded specifics only
    ]
    return {"ok": not unsupported, "unsupported": unsupported, "method": "lexical_heuristic"}
