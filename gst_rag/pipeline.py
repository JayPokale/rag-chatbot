"""Query pipeline — wires the whole v2 path.

UNDERSTAND -> ROUTE -> (cache | rate-SQL | graph multi-hop | hybrid RAG)
-> RERANK -> small-to-big -> CONFIDENCE GATE -> GENERATE -> VERIFY
-> [DEBATE escalation] -> CITE -> audit.
"""
from __future__ import annotations

from .config import get_settings
from .llm.confidence import names_top_provision, reference_dominated, score_confidence, should_abstain
from .llm.debate import debate, needs_debate
from .llm.generate import general_supplement, generate_answer
from .llm.verifier import verify
from .logging_utils import audit, get_logger, log_answer, trace
from .query import route, understand
from .query.condense import condense
from .query.normalize import normalize_query
from .query.router import Route
from .schema import Answer
from .citations import resolve_and_renumber

log = get_logger("pipeline")

_ROUTE_STATUS = {
    "provision":  "Looking up the relevant provisions",
    "procedural": "Finding the procedure",
    "rate":       "Looking up the official rate",
    "multi_hop":  "Connecting multiple provisions",
}

# Trail label for whichever fallback tier ended up answering.
_FALLBACK_STATUS = {
    "web":      "Found it on an official GST source",
    "internet": "Found it on the internet — unofficial source",
    "general":  "Answering from general GST knowledge…",
}

# Short, human provision labels for the live activity trail (no LLM, no I/O).
import re as _re
_SEC_PATH = _re.compile(r"\b(?:Section|Sec\.?)\s*([0-9]+[A-Za-z()0-9]*)", _re.I)
_RULE_PATH = _re.compile(r"\bRule\s*([0-9]+[A-Za-z()0-9]*)", _re.I)


def _provision_label(chunk) -> str:
    """A short, honest label for one retrieved chunk — e.g. "§16", "Rule 42",
    or the document title. Derived purely from existing chunk metadata."""
    path = chunk.parent_section_path or ""
    m = _SEC_PATH.search(path)
    if m:
        return f"§{m.group(1)}"
    m = _RULE_PATH.search(path)
    if m:
        return f"Rule {m.group(1)}"
    sn = getattr(chunk.meta, "section_number", None)
    if sn:
        return f"§{sn}"
    title = (getattr(chunk.meta, "title", "") or "").strip()
    return (title[:48] + "…") if len(title) > 48 else (title or "source")


def _provision_items(hits, limit: int = 4) -> list[str]:
    """Up to `limit` distinct provision labels from the retrieved hits, in order."""
    items: list[str] = []
    for h in hits:
        lbl = _provision_label(h.chunk)
        if lbl and lbl not in items:
            items.append(lbl)
        if len(items) >= limit:
            break
    return items


def _cache_meta(qa, route_str: str) -> dict:
    """Metadata dict for cache key — must match exactly for a hit (4.3)."""
    return {
        "route": route_str,
        "sections": sorted(qa.sections),
        "rules": sorted(qa.rules),
        "as_of": str(qa.as_of) if qa.as_of else None,
    }


def _is_stub(text: str) -> bool:
    """The LLM client returns this marker when no provider answered (all throttled
    / offline). Verifying or debating a stub just burns more throttled calls."""
    return text.lstrip().startswith("[STUB ANSWER")


# The model declining because the RETRIEVED SOURCES don't cover the question —
# distinct from a legal negative ("ITC is NOT available for X"). Targets phrases
# about the context/source lacking info, so a real negative answer is not caught.
_INSUFFICIENT = _re.compile(
    # (a) "the context/sources ... do(es) not mention/contain/cover ..."
    r"(?:context|information|sources?|passages?|provided\s+(?:text|material|context))"
    r"[^.]{0,50}?\b(?:do(?:es)?\s+not|don'?t|doesn'?t)\s+"
    r"(?:mention|contain|specify|reference|include|address|provide|cover|discuss|indicate)"
    # (b) "(it is) not possible / unable / cannot to determine/find/answer ..." (a
    #     decline to answer — the verbs are about answering, not legal acts)
    r"|\b(?:not\s+possible|unable|cannot|can'?t)\s+to\s+"
    r"(?:determine|find|answer|conclude|ascertain|tell|provide\s+an?\s+answer)"
    # (c) "no information/mention/details about/on/regarding ..."
    r"|\bno\s+(?:information|mention|reference|details?|data)\s+"
    r"(?:is\s+\w+\s+)?(?:about|on|regarding|of)\b"
    # (d) decline phrased with INSUFFICIENCY rather than "does not contain": e.g.
    #     "the provided context is insufficient to define GST" (the 'what is GST'
    #     non-answer) or "insufficient information to answer". The grounded model
    #     declines, so fall back to the general LLM answer instead of shipping this.
    r"|(?:context|information|sources?|passages?|provided\s+(?:text|material|context))"
    r"[^.]{0,40}?\b(?:insufficient|inadequate|not\s+sufficient|lacking|silent)\b"
    r"|\binsufficient\s+(?:context|information|sources?|material|details?|data)\b",
    _re.I,
)


def _looks_insufficient(text: str) -> bool:
    """True when the answer is a 'the sources don't cover this' non-answer, so it
    should become a clean scoped abstain rather than a verbose decline that cites
    irrelevant provisions. A BLANK draft counts too: a thinking run whose budget
    died mid-reasoning streams zero answer tokens, and `bool(text) and …` used to
    wave the empty string through every guard — an empty card with only the POL
    disclaimer shipped to a tester (staging, 2026-07-14)."""
    return not text.strip() or bool(_INSUFFICIENT.search(text))


# fix B: visible trust boundary between the cited grounded answer (above) and the
# model's own-knowledge context (below). Markdown rule + labelled, so the UI renders a
# clear separation and the reader always knows which part is sourced.
_SUPPLEMENT_HEADER = (
    "\n\n---\n\n**ℹ️ Extra background (general knowledge)**\n\n"
    "The answer above comes from the official GST documents. The note below is added "
    "general explanation to give more context — it is **not** taken from those documents, "
    "so please double-check any section numbers, rates, or dates on the CBIC / GST portal "
    "or with a GST professional.\n\n"
)


# Statutory duration claims ("within 5 years", "3 months prior") in a GENERAL-tier
# answer to a PROVISION-SPECIFIC question. The general LLM guessing a limitation
# period is the worst hallucination class we shipped ("SCN u/s 73 → 5 years", actual:
# order within 3 years, notice 3 months before that). If the asserted duration appears
# in neither the question nor the retrieved excerpts, it is a guess — abstain instead
# (owner directive 2026-07-06: "abstain instead of guessing").
_DURATION = _re.compile(r"\b(\d+)\s*(year|month|day)s?\b", _re.I)


_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
              "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
              "twelve": "12", "eighteen": "18", "twenty-four": "24", "thirty": "30"}


def _durations(text: str) -> set:
    """(number, unit) duration claims in `text`, with spelled-out numbers the statute
    uses ("three years", "six months") normalised to digits."""
    low = (text or "").lower()
    for w, d in _NUM_WORDS.items():
        low = low.replace(w + " ", d + " ")
    return {(m.group(1), m.group(2).lower()) for m in _DURATION.finditer(low)}


def _unsupported_durations(body: str, query: str, hits) -> bool:
    """True when the general answer asserts a duration found in neither the question
    nor any retrieved chunk text — i.e. a fabricated statutory time limit."""
    claims = _durations(body)
    if not claims:
        return False
    supported = _durations((query or "") + " " + " ".join(
        (h.chunk.text or "") for h in (hits or [])))
    return bool(claims - supported)


# Leading retrieval-narration sentence ("The provided evidence does not contain...",
# "Based on the available context..."): every answer prompt forbids these — the reader
# cannot see any "provided evidence" — but the model still opens with one on corpus
# misses (observed live 2026-07-10; testers also reported "The provided context is
# insufficient to explain Section 9(5)"). Deterministic strip beats re-prompting.
_META_NARRATION = _re.compile(
    r"^(?:(?:based\s+on\s+)?the\s+(?:provided|available|given)\s+"
    r"(?:evidence|context|extracts?|documents?|sources?|excerpts?))\b[^.\n]*[.:]\s*",
    _re.I,
)


def _strip_meta_narration(body: str) -> str:
    """Drop LEADING sentences that narrate the retrieval. Leading only — a mid-answer
    legal negative ("the notification does not cover X") is content, not narration.
    Fail-safe: if stripping would empty the answer, keep the original."""
    out = body.lstrip()
    for _ in range(2):                      # at most the first two sentences
        m = _META_NARRATION.match(out)
        if not m:
            break
        out = out[m.end():].lstrip()
    out = out.strip()
    return out if out else body


def _general_fallback_answer(query: str, qa, route_name: str, confidence: float,
                             hits=None, computed=None):
    """Assistant-style fallback for when grounded retrieval can't answer — the bot
    replies like a normal chatbot instead of dead-ending. When `hits` are supplied (1.1)
    the answer is generated OPEN-BOOK from those low-confidence chunks instead of pure
    memory. `computed` carries the deterministic engine's exact figures for a hybrid
    calc+context question, so arithmetic is never LLM-guessed even on this path.

    Provenance lives in the METADATA (route="general" + disclaimer field), not in the
    text — no banner, no appended warnings (owner directive 2026-07-04: plain normal
    response; the UI shows the route badge). Returns None when the fallback is disabled
    or no live LLM answered (caller then abstains)."""
    s = get_settings()
    # Config default is ON (2026-07-04). Code default stays False so a missing config
    # fails safe. Grounded answers always take precedence — this only runs after the gate.
    if not s.p("general_fallback", "enabled", default=False):
        return None
    try:
        from .llm.generate import general_answer
        body = general_answer(query, hits=hits, computed=computed)
    except Exception as e:  # never break the pipeline on the fallback path
        log.warning("general fallback error (%s); abstaining instead", e)
        return None
    if _is_stub(body) or not body.strip():
        return None  # no live LLM -> a stub general answer is useless; abstain instead
    # Guardrail: a provision-specific question ("time limit u/s 73") that reached the
    # general tier must not ship a GUESSED statutory duration. If the body asserts a
    # duration that appears in neither the question nor the excerpts, abstain — an
    # honest "could not find" beats a confident wrong limitation period.
    if ((getattr(qa, "sections", None) or getattr(qa, "rules", None))
            and _unsupported_durations(body, query, hits)):
        log.warning("general fallback asserted an unsupported statutory duration for a "
                    "provision-specific question; abstaining instead")
        return None
    return Answer(
        query=query, route="general", text=_strip_meta_narration(body.strip()),
        confidence=confidence, abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer="General information, not legal advice and not from the official "
                   "document set. Verify specifics against CBIC / the GST portal.",
    )


# Blended-fallback labelling: route -> (confidence floor, disclaimer). Floors mirror the
# old exclusive tiers so the UI badges keep their meaning; route reflects the STRONGEST
# non-corpus source that contributed (official web > open internet > memory).
_BLEND_META = {
    "web": (0.5, "Blends the retrieved documents, an official GST source and general "
                 "knowledge — grounded citations preferred. Verify against the live page."),
    "internet": (0.35, "Blends the retrieved documents, an open-internet source and "
                       "general knowledge. Treat web specifics as pointers, not authority "
                       "— verify against CBIC / the GST portal."),
    "general": (0.0, "Blends the closest retrieved documents with general knowledge — "
                     "retrieval confidence was low. Verify specifics against CBIC / the "
                     "GST portal."),
}


def _blended_fallback_answer(query: str, qa, route_name: str, confidence: float,
                             hits=None, computed=None):
    """Combined fallback (owner ask 2026-07-09): ONE generation over all three evidence
    tiers — low-confidence corpus extracts (the only citable source), one fetched web
    page (attributed by a Source line), general knowledge — trust-ordered corpus > web >
    memory. Replaces the old chain's summarise -> summarise -> general sequence, whose
    2-3 sequential LLM calls discarded earlier tiers' work and ran minutes at self-hosted
    token rates. Returns None on a stubbed LLM or a tripped duration guardrail (caller
    then walks the old tier chain / abstains)."""
    from .citations import resolve_and_renumber as _resolve
    from .llm.generate import blended_answer
    from .orchestration import gather_web

    wr, tier = gather_web(query, qa)
    bhits = (hits or [])[:5]
    question = getattr(qa, "normalized", None) or query
    try:
        body = blended_answer(question, bhits, web=wr, computed=computed)
    except Exception as e:  # never break the pipeline on the fallback path
        log.warning("blended fallback error (%s)", e)
        return None
    body = _strip_meta_narration((body or "").strip())
    if not body or _is_stub(body):
        return None
    # Same guardrail as the general tier: a provision-specific question must not ship a
    # GUESSED statutory duration. Web text counts as support (it is attributed).
    if ((getattr(qa, "sections", None) or getattr(qa, "rules", None))
            and _unsupported_durations(
                body, query + " " + ((wr.text or "") if wr is not None else ""), bhits)):
        log.warning("blended fallback asserted an unsupported statutory duration; skipping")
        return None
    text, citations = _resolve(body, bhits)
    if wr is not None:
        text += f"\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
    fb_route = tier or "general"   # NOT `route`: that name is the router fn module-wide
    floor, disclaimer = _BLEND_META[fb_route]
    return Answer(
        query=query, route=fb_route, text=text, citations=citations,
        confidence=max(confidence, floor), abstained=False,
        as_of=str(qa.as_of) if getattr(qa, "as_of", None) else None,
        disclaimer=disclaimer,
    )


def _orchestrated_fallback(query: str, qa, route_name: str, confidence: float,
                           hits=None, computed=None, allow_blend: bool = True):
    """Tier-2 escalation entrypoint used at every abstain/miss site. With
    orchestration.blend_fallback on, first try ONE blended generation over corpus
    extracts + web page + general knowledge (grounded-first); on None fall back to the
    classic exclusive chain: official-domain web -> open internet -> general knowledge.
    `hits` (1.1) are forwarded so the general/blend tiers answer open-book from the
    low-confidence chunks; `computed` forwards a hybrid question's deterministic figures
    so no tier ever re-does the math. `allow_blend=False` is passed by callers that
    already ran the blended pass themselves (the streaming path)."""
    from .orchestration import orchestrate_fallback

    if allow_blend and get_settings().p("orchestration", "blend_fallback", default=False):
        ans = _blended_fallback_answer(query, qa, route_name, confidence,
                                       hits=hits, computed=computed)
        if ans is not None:
            return ans

    def _general(q, qa2, rn, conf, hits=None):
        return _general_fallback_answer(q, qa2, rn, conf, hits=hits, computed=computed)

    return orchestrate_fallback(query, qa, route_name, confidence,
                                general_fn=_general, hits=hits)


def _named_retry_extras(qa, have_ids: set) -> list:
    """Full-provision context for the insufficient-context retry: every graph chunk of
    each NAMED section/rule not already in context (subsection-preferred order). The
    first-pass context may hold only a marginal sub-clause of the named provision (the
    'u/s 74 → appellate clause' miss); the retry deserves the whole provision. Returns
    [] when nothing is named / graph is empty. Never raises."""
    try:
        from .graph import canon_ref, get_graph
        from .retrieval.core import _graph_ids_for, _prefer_subsection
        from .vectorstore import get_store
        secs = list(getattr(qa, "sections", []) or [])
        rules = list(getattr(qa, "rules", []) or [])
        if not (secs or rules):
            return []
        graph, store = get_graph(), get_store()
        keys = [canon_ref(f"section {s}") for s in secs] + [canon_ref(f"rule {r}") for r in rules]
        out = []
        for key in keys:
            ids, sub = _graph_ids_for(graph, key, per_node=12)
            fetch = [c for c in ids if c not in have_ids]
            out.extend(_prefer_subsection(store, fetch, sub)[:4])
        return out[:6]
    except Exception:
        return []


def _hybrid_computation(qa) -> bool:
    """True when a computation-routed query ALSO asks something interpretive (names a
    provision / mentions credit / bundles several asks) — the bare computed number would
    answer only half the question. Deliberately NOT is_complex(): that threshold (2)
    gates the controller; one mixed-tool signal is already enough to need both engines."""
    try:
        from .query.complexity import complexity_signals
        sigs = set(complexity_signals(qa))
    except Exception:
        return False
    return bool(sigs & {"mixed_tool", "multi_provision", "multi_intent", "multi_question"})


def _reranked() -> bool:
    """True when a real cross-encoder is loaded, so retrieval scores are absolute
    relevance (not raw RRF). Tells the confidence gate which regime to use, removing
    the HyDE-driven flap. Cheap: the reranker is already loaded by retrieval time."""
    try:
        from .retrieval.reranker import ready
        return ready()
    except Exception:
        return False


def _verify_maybe(text: str, ctx: str, confidence: float) -> dict:
    """Run the grounding verifier, but on the high-confidence path use the local
    NLI model (zero API cost) instead of a blind skip. Falls back to today's
    behavior when the NLI model is absent. `verifier.skip_above_confidence: 0`
    = always use the LLM verifier."""
    if _is_stub(text):
        return {"ok": True, "method": "skipped-stub", "unsupported": []}
    # Verification is LOCAL-ONLY now (2026-07-06): use the NLI model (DeBERTa), never a
    # second LLM generation. On a single shared vLLM that extra verify() call doubled
    # per-query latency (the "working on response…" hang), and its result is no longer
    # shown to the user — only logged. NLI gives the same signal for free. Set
    # verifier.llm_verify: true to restore the old LLM verifier pass.
    if get_settings().p("verifier", "llm_verify", default=False):
        return verify(text, ctx)
    from .llm.nli import nli_verify
    vr = nli_verify(text, ctx)
    if vr["method"] == "skipped-no-nli":
        return {"ok": True, "method": "skipped-no-nli", "unsupported": []}
    return vr



def _retrieve_for_route(qa, r: Route):
    """Return (hits, route_name). Routes through the shared retrieval core:
    multi_hop -> deep=True (cross-ref expansion); provision/procedural -> deep=False."""
    from .retrieval.core import retrieve
    from .vectorstore.qdrant_store import active_filter

    flt = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )

    # Complexity gate (adaptive compute): escalate to the hierarchical controller ONLY
    # for genuinely complex queries (multi-provision / conditional / cross-reference /
    # multi-intent), and only when it is enabled. Simple queries — even if routed
    # multi_hop — take the cheaper deterministic path. The controller degrades to deep
    # retrieval internally without a live LLM, so this is always safe.
    from .query.complexity import is_complex
    from .query.controller import controller_retrieve, enabled as _ctrl_on
    if _ctrl_on() and is_complex(qa):
        return controller_retrieve(qa, flt), "multi_hop"

    if r == Route.multi_hop:
        return retrieve(qa.normalized, flt, deep=True, qa=qa), "multi_hop"

    # provision / procedural -> standard single-pass hybrid (qa enables named-provision
    # guaranteed fetch so a section-named question can't miss its own provision)
    return retrieve(qa.normalized, flt, deep=False, qa=qa), r.value


def _append_definitions(hits: list, qa) -> list:
    """Append §2 definition chunks to the hit list for generation context (6.B).

    Looks up matched definition chunk_ids, fetches from the store, and appends
    any not already present in hits. Capped at definition_max. No-op if
    definitions.json is absent or definition_linking is disabled.
    """
    from .query.definitions import match_definitions
    from .vectorstore import get_store

    try:
        def_ids = match_definitions(qa.normalized)
        if not def_ids:
            return hits
        existing = {h.chunk.chunk_id for h in hits}
        new_ids = [cid for cid in def_ids if cid not in existing]
        if not new_ids:
            return hits
        def_hits = get_store().get_by_ids(new_ids)
        # tag definition hits so build_context can label them
        for dh in def_hits:
            dh.chunk.meta.document_type  # ensure accessible
            object.__setattr__(dh, "source", "definition")
        return hits + def_hits
    except Exception:
        return hits  # never break the pipeline on definition errors


def _full_named_hits(qa, have_ids: set) -> list:
    """Every chunk of each explicitly-named provision that the trimmed context is
    still missing, in document order. Ends the sub-clause lottery: a bare
    'Section 43A?' ask reranked clauses (1)/(9)/(10) into context and answered
    without the 3-month rule sitting in clause (2) (tester 2026-07-14). Fail-soft:
    any error returns [] and the trimmed context ships as-is."""
    secs = list(getattr(qa, "sections", []) or [])
    rules = list(getattr(qa, "rules", []) or [])
    if not (secs or rules):
        return []
    try:
        from .graph import canon_ref, get_graph
        from .retrieval.core import _graph_ids_for
        from .vectorstore import get_store
        keys = [canon_ref(f"section {n}") for n in secs] + [canon_ref(f"rule {n}") for n in rules]
        graph, store = get_graph(), get_store()
        fetch: list[str] = []
        for key in keys:
            ids, _sub = _graph_ids_for(graph, key)
            fetch.extend(c for c in ids if c not in have_ids and c not in fetch)
        if not fetch:
            return []
        out = store.get_by_ids(fetch)
        out.sort(key=lambda h: (h.chunk.doc_id, h.chunk.chunk_index))
        return out
    except Exception:
        return []


def _select_context_hits(hits: list, qa=None) -> list:
    """Tier-1 context trim: feed the answer only the most relevant chunks. Drops the
    low-relevance tail (chunks below `generation.context_min_rel` x the top rerank score)
    and caps the count at `generation.context_max_blocks`, so the answer isn't padded with
    tangential provisions and the model has fewer chunks to wrongly cite. §2 definition
    chunks (appended for context) are always kept; the top hit is always kept. Order is
    preserved so the [n] markers the model sees match resolve_citations' indexing.

    Chunks of a provision the query EXPLICITLY names are exempt from the relevance
    floor: a subsection ask ("blocked credits u/s 17(5)") pins the exact-match chunk
    at boost height, which puts every sibling clause under the relative floor and trims
    the context back to one fragment — the enumeration the user asked for needs them.

    WHOLE-SECTION guarantee (generation.full_named_sections): after the trim, every
    remaining chunk of each explicitly-named provision is appended in document order
    (up to full_section_max_blocks total) — the reranker choosing WHICH sub-clauses
    of the asked section to keep is how the 3-month rule in §43A(2) went missing."""
    s = get_settings()
    max_blocks = int(s.p("generation", "context_max_blocks", default=5))
    min_rel = float(s.p("generation", "context_min_rel", default=0.0))
    reg = [h for h in hits if getattr(h, "source", None) != "definition"]
    defs = [h for h in hits if getattr(h, "source", None) == "definition"]
    if reg and min_rel > 0.0:
        top = max(float(h.score) for h in reg)
        floor = min_rel * top
        try:
            from .retrieval.core import _named_keys
            from .graph import provision_key
            named = _named_keys(qa)
        except Exception:
            named = set()
        reg = [h for h in reg
               if float(h.score) >= floor
               or (named and provision_key(h.chunk) in named)] or reg[:1]
    kept = reg[:max_blocks]
    if qa is not None and s.p("generation", "full_named_sections", default=True):
        cap = int(s.p("generation", "full_section_max_blocks", default=24))
        room = cap - len(kept)
        if room > 0:
            extra = _full_named_hits(qa, {h.chunk.chunk_id for h in kept})[:room]
            if extra:
                # graph-fetched hits carry score=0.0 (scroll has no score); inherit
                # the kept floor so downstream score consumers see sane values
                floor_score = min((float(h.score) for h in kept), default=0.0)
                for e in extra:
                    if float(e.score) <= 0.0:
                        e.score = floor_score
                kept = kept + extra
    return kept + defs


def _crag_loop(hits: list, qa, r: Route, route_name: str) -> tuple[list, bool]:
    """Corrective retrieval loop (6.A). Returns (hits, corrected).

    corrected=True when at least one correction iteration ran (regardless of
    whether it improved the result). corrected=False when the first grade was
    already "strong" (zero extra cost) or CRAG is disabled.
    """
    from .retrieval import expand_to_parents, hybrid_retrieve, rerank
    from .retrieval.grader import grade
    from .retrieval.hyde import augment_query
    from .vectorstore.qdrant_store import active_filter

    cfg = get_settings()
    if not cfg.p("crag", "enabled", default=True):
        return hits, False

    if grade(hits, qa) == "strong":
        return hits, False

    max_iters = int(cfg.p("crag", "max_iters", default=2))
    tried: set[str] = set()
    corrected = False
    # Standard filter (keep as_of for bitemporal correctness; NEVER widen it)
    flt_std = active_filter(
        as_of=qa.as_of,
        doc_types=(["faq", "circular", "act", "rule"] if r == Route.procedural else None),
    )
    flt_wide = active_filter(as_of=qa.as_of, doc_types=None)  # widen doc_types only

    strategies = ["rewrite_abbrev", "relax_types", "hyde_variant"]

    for _iter in range(max_iters):
        corrected = True  # entering even one iteration = we attempted correction
        strat = strategies[_iter % len(strategies)] if _iter < len(strategies) else None
        if strat is None:
            break

        candidate: str | None = None
        use_flt = flt_std

        if strat == "rewrite_abbrev":
            # 6.P acronym/entity rewrite: normalise expanded form of the query
            try:
                from .query.understanding import _normalize
                candidate = _normalize(qa.normalized)
            except Exception:
                candidate = qa.normalized

        elif strat == "relax_types":
            # widen doc_types (but keep as_of)
            candidate = qa.normalized
            use_flt = flt_wide

        elif strat == "hyde_variant":
            # augment with HyDE
            try:
                candidate = augment_query(qa.normalized)
            except Exception:
                candidate = qa.normalized

        if candidate is None or candidate in tried:
            continue
        tried.add(candidate)

        try:
            new_hits = hybrid_retrieve(candidate, use_flt)
            new_ranked = rerank(augment_query(candidate), new_hits)
            new_expanded = expand_to_parents(new_ranked)
            if new_expanded and grade(new_expanded, qa) == "strong":
                log.debug("CRAG iter %d strategy=%s improved retrieval", _iter + 1, strat)
                return new_expanded, True
            # merge: take best from both pools
            if new_expanded:
                seen = {h.chunk.chunk_id for h in hits}
                hits = hits + [h for h in new_expanded if h.chunk.chunk_id not in seen]
        except Exception as e:
            log.debug("CRAG iter %d strategy=%s error: %s", _iter + 1, strat, e)

    return hits, corrected


def answer_query(query: str, history: list[dict] | None = None,
                 thinking: bool | None = None) -> Answer:
    """Public entry point. Wraps the implementation so EVERY return path (chitchat, cache,
    rate, computation, abstain, web, general, grounded) lands one rich record in the query
    log — the log the owner reviews for answer quality. `thinking` toggles extended
    reasoning (Qwen3.x) for this query; None = server default (GST_THINKING)."""
    import time as _t
    from .llm.client import reset_thinking, set_thinking
    tok = set_thinking(thinking)
    t0 = _t.perf_counter()
    try:
        ans = _answer_query_impl(query, history)
    finally:
        reset_thinking(tok)
    try:
        log_answer(query, ans, latency_ms=(_t.perf_counter() - t0) * 1000,
                   extra={"thinking": bool(thinking)} if thinking is not None else None)
    except Exception:
        pass
    return ans


def _answer_query_impl(query: str, history: list[dict] | None = None) -> Answer:
    import uuid
    s = get_settings()
    query_id = str(uuid.uuid4())
    t0 = __import__("time").perf_counter

    # security gate (v2 SEC): strip prompt-injection directives + redact PII BEFORE
    # the text reaches condense / the LLM. The user's original `query` is kept for
    # display; everything downstream runs on the sanitised text.
    from .query.security import scan_input
    clean_query, sec = scan_input(query)

    # multi-turn: resolve a follow-up into a standalone question before the
    # (stateless) pipeline runs. No-op + zero LLM cost when history is empty.
    _ts = t0()
    standalone = condense(clean_query, history)
    trace(query_id, "condense", ms=round((t0() - _ts) * 1000, 1), standalone=standalone)

    # fix B: gated spelling/grammar repair. No-op (no LLM) unless the query has a
    # misspelled GST keyword, so clean queries pay zero latency. Runs AFTER condense so
    # a follow-up is resolved first, BEFORE understand so the cleaned text drives the
    # section-anchor regex + sparse retrieval.
    _ts = t0()
    standalone = normalize_query(standalone)
    trace(query_id, "normalize", ms=round((t0() - _ts) * 1000, 1), normalized=standalone)

    _ts = t0()
    qa = understand(standalone)
    trace(query_id, "understand", ms=round((t0() - _ts) * 1000, 1),
          sections=qa.sections, rules=qa.rules, as_of=str(qa.as_of))

    _ts = t0()
    r = route(qa)
    from .query.complexity import tier as _tier
    trace(query_id, "route", ms=round((t0() - _ts) * 1000, 1), route=r.value,
          complexity=_tier(qa))

    # --- chitchat: greeting / thanks / meta — reply directly, no retrieval ---
    if r == Route.chitchat:
        from .query.chitchat import chitchat_reply
        text = chitchat_reply(standalone, history)
        ans = Answer(query=query, route="chitchat", text=text,
                     confidence=1.0, abstained=False, disclaimer="")
        audit(clean_query, {"route": "chitchat"})
        return ans

    # --- ambiguity: a bare topic ("ITC", "refund") -> ask ONE clarifying question
    # with quick-reply chips instead of retrieving on noise. Conservative; only
    # fires on a vague first-turn query (see clarify.detect_ambiguity). ---
    from .query.clarify import detect_ambiguity
    amb = detect_ambiguity(qa, history)
    if amb:
        audit(clean_query, {"route": "clarify", "topic": amb["question"]})
        return Answer(query=query, route="clarify", text=amb["question"],
                      confidence=1.0, abstained=False,
                      clarify_options=amb["chips"], disclaimer="")

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized, _cache_meta(qa, r.value))
        if cached:
            cached.route = "cache"
            audit(clean_query, {"route": "cache", "hit": True})
            return cached

    # --- broad conceptual ("what is GST?") -> general tier directly. Umbrella
    # questions have no statutory anchor; retrieval force-fits the charging sections
    # (§9 levy trivia) instead of explaining the tax. Falls through to normal
    # retrieval when the general LLM is unavailable. ---
    from .query.router import is_broad_conceptual
    if is_broad_conceptual(qa):
        fb = _general_fallback_answer(clean_query, qa, "general", 0.6)
        if fb is not None:
            audit(clean_query, {"route": "general", "fallback": "broad_conceptual"})
            _maybe_cache(fb, qa)
            return fb

    # --- rate route: structured SQL, exact ---
    if r == Route.rate:
        from .rates import answer_rate_query

        ans = answer_rate_query(qa)
        if ans.abstained:
            # rate not in the table — offer a general assistant answer (e.g. "rates were
            # revised at the 47th Council meeting; verify on CBIC") instead of dead-ending.
            fb = _orchestrated_fallback(query, qa, "rate", ans.confidence)
            if fb is not None:
                audit(clean_query, {"route": "general", "fallback": "rate_miss"})
                return fb
            ans.text = s.p("confidence", "abstain_message", default="Insufficient source.")
        audit(clean_query, {"route": "rate", "confidence": ans.confidence, "abstained": ans.abstained})
        _maybe_cache(ans, qa)
        return ans

    # --- computation route: deterministic engine (interest/late fee), exact ---
    computed_note = None  # hybrid calc+context: exact figures carried into generation
    qa_ret = qa           # retrieval-view of the query (hybrid strips the calc clause)
    if r == Route.computation:
        from .compute import answer_computation

        ans = answer_computation(qa)
        if ans is not None and not _hybrid_computation(qa):
            ans.query = query  # keep the user's original text for display
            audit(clean_query, {"route": "computation", "confidence": ans.confidence})
            return ans
        if ans is not None:
            # HYBRID question ("can I claim ITC on a car AND how much interest…"):
            # returning the bare number would swallow the legal half. Keep the exact
            # computed result as an authoritative context note and continue into
            # retrieval for the legal half. Retrieval sees ONLY the legal ask — the
            # calc clause is already answered and measurably dilutes the reranker
            # (conf 0.40 with it vs 0.79 without). Generation keeps the FULL question.
            computed_note = ans.text
            from .compute.route import strip_calc_clause
            stripped = strip_calc_clause(qa.raw)
            if stripped != qa.raw:
                qa_ret = understand(stripped)
            r = route(qa_ret)
            if r not in (Route.provision, Route.procedural, Route.multi_hop):
                r = Route.provision
        else:
            # operands not confidently extractable -> fall back to provision retrieval
            r = Route.provision

    # --- retrieval routes ---
    _ts = t0()
    hits, route_name = _retrieve_for_route(qa_ret, r)
    hits, _ = _crag_loop(hits, qa_ret, r, route_name)
    trace(query_id, "retrieve", ms=round((t0() - _ts) * 1000, 1),
          route=route_name, n_hits=len(hits),
          top_scores=[round(h.score, 4) for h in hits[:5]])

    _ts = t0()
    confidence = score_confidence(hits, reranked=_reranked())
    if names_top_provision(hits, qa.sections, qa.rules):
        confidence = max(confidence, float(get_settings().p("confidence", "named_provision_floor", default=0.7)))
    ref_dom = reference_dominated(hits)
    abstain = bool(not hits or should_abstain(confidence, reference_dominated=ref_dom))
    trace(query_id, "gate", ms=round((t0() - _ts) * 1000, 1), confidence=confidence,
          abstained=abstain, reference_dominated=ref_dom)

    if abstain:
        fb = _orchestrated_fallback(query, qa, route_name, confidence, hits=hits,
                                    computed=computed_note)
        if fb is not None:
            audit(clean_query, {"route": "general", "confidence": confidence,
                          "fallback": "low_confidence"})
            return fb
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source."),
            confidence=confidence, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )
        audit(clean_query, {"route": route_name, "confidence": confidence, "abstained": True})
        return ans

    # --- definition linking (6.B): append §2 definition chunks to context ---
    hits = _append_definitions(hits, qa)
    all_hits = hits  # keep the full pool for the insufficient-context retry (1.2)
    # Tier-1: trim to the most-relevant chunks BEFORE generate + cite (same list, so [n]
    # numbering stays consistent and the answer isn't padded with tangential provisions).
    hits = _select_context_hits(hits, qa)

    # --- generate ---
    _ts = t0()
    text, ctx = generate_answer(qa.normalized, hits, computed=computed_note)
    trace(query_id, "generate", ms=round((t0() - _ts) * 1000, 1),
          tokens=len(text.split()))

    # Retry-before-surrender (1.2): a single "sources don't cover this" decline used to
    # discard a high-confidence grounded answer forever. When we're reasonably confident
    # AND there are more retrieved chunks than we fed the model, widen the context once and
    # regenerate before falling back to the parametric answer.
    if (not _is_stub(text) and _looks_insufficient(text)
            and s.p("generation", "insufficient_retry", default=True)
            and confidence >= 0.55):
        wide_n = int(s.p("generation", "retry_max_blocks", default=8))
        wide_hits = all_hits[:wide_n]
        # named-provision deep context: the whole asked-for section, not just whatever
        # sub-clause the first pass held (see _named_retry_extras)
        wide_hits = wide_hits + _named_retry_extras(qa, {h.chunk.chunk_id for h in wide_hits})
        if len(wide_hits) > len(hits):
            _ts = t0()
            text2, ctx2 = generate_answer(qa.normalized, wide_hits, computed=computed_note)
            trace(query_id, "insufficient_retry", ms=round((t0() - _ts) * 1000, 1),
                  blocks=len(wide_hits), recovered=not _looks_insufficient(text2))
            if not _is_stub(text2) and not _looks_insufficient(text2):
                hits, text, ctx = wide_hits, text2, ctx2

    # If the model declined because the retrieved sources don't cover the question,
    # return a clean scoped abstain instead of a verbose non-answer with irrelevant
    # citations (the "tax rates 2017 -> cites §132" problem).
    if not _is_stub(text) and _looks_insufficient(text):
        fb = _orchestrated_fallback(query, qa, route_name, confidence, hits=hits,
                                    computed=computed_note)
        if fb is not None:
            audit(clean_query, {"route": "general", "confidence": confidence,
                          "fallback": "insufficient_context"})
            return fb
        ans = Answer(
            query=query, route=route_name,
            text="The indexed GST documents do not cover this question, and the "
                 "assistant model is currently unavailable for a general answer. "
                 "Please try again shortly, rephrase the question, or check the "
                 "relevant CBIC notification (cbic-gst.gov.in).",
            confidence=confidence, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )
        audit(clean_query, {"route": route_name, "abstained": True, "reason": "insufficient_context"})
        return ans

    # --- verify (conditional — skips the 2nd 70B pass when confidence is high) ---
    _ts = t0()
    vr = _verify_maybe(text, ctx, confidence)
    trace(query_id, "verify", ms=round((t0() - _ts) * 1000, 1),
          method=vr.get("method"), ok=vr.get("ok"))

    # --- debate escalation (rare) ---
    debated = False
    if s.debate_enabled and not _is_stub(text) and needs_debate(query, confidence, ctx):
        text = debate(qa.normalized, ctx, text)
        debated = True
        vr = verify(text, ctx)

    text, citations = resolve_and_renumber(text, hits)
    # verifier outcome is recorded in the audit/query log for review, but NOT appended to
    # the user-facing answer (owner 2026-07-06: no "⚠ could not ground…" flag in the reply).

    # --- POL gate (v2): policy + freshness + citation coverage ---
    from .verify import pol_check
    pol_ok, pol_reasons, pol_sev = pol_check(hits, qa, has_citations=bool(citations))
    trace(query_id, "pol", severity=pol_sev, reasons=pol_reasons)
    if pol_sev == "block":
        # cited law is stale / not-yet-effective for the asked as-of date -> abstain
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message",
                     default="Insufficient authoritative source.")
                 + " (The provisions found are not valid law for the requested date: "
                 + "; ".join(pol_reasons) + ".)",
            confidence=confidence, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )
        audit(clean_query, {"route": route_name, "abstained": True, "pol": pol_reasons})
        return ans
    if pol_reasons:  # warn-level: answer stands, caution appended
        text += "\n\n⚠ " + "; ".join(pol_reasons) + "."

    # --- fix B: fenced general-knowledge supplement on a grounded answer ---
    # The cited answer stays strict (statute only); the model's own knowledge is added
    # AFTER it, behind a visible "not from cited sources" boundary, so the two never blur.
    # Gated to a real, verifier-ok grounded answer (no supplement on flags/abstains).
    # SKIPPED in blend_mode: the blended prompt already weaves own-knowledge into `text`,
    # so a second fenced supplement would duplicate it.
    if (s.p("generation", "general_supplement", default=False)
            and not s.p("generation", "blend_mode", default=False)
            and route_name in ("provision", "procedural")
            and not _is_stub(text) and vr.get("ok")):
        supp = general_supplement(qa.normalized, text)
        if supp:
            text += _SUPPLEMENT_HEADER + supp

    # --- output scan (v2): redact any PII leaked into the answer; flag echoed injection ---
    from .query.security import scan_output
    text, out_report = scan_output(text)

    ans = Answer(
        query=query, route=route_name, text=text, citations=citations,
        confidence=confidence, debated=debated,
        as_of=str(qa.as_of) if qa.as_of else None,
    )
    audit(clean_query, {
        "route": route_name, "confidence": confidence, "debated": debated,
        "verifier": vr["method"], "verifier_ok": vr["ok"],
        "cited": [c.label for c in citations],
        "chunks": [h.chunk.chunk_id for h in hits],
        "security": sec, "pol": pol_sev,
    })
    _maybe_cache(ans, qa)
    return ans


def answer_query_stream(query: str, history: list[dict] | None = None,
                        thinking: bool | None = None):
    """Streaming variant of answer_query. Yields event dicts:

      {"type": "status", "stage", "label", "count"?}         — per-stage progress, before meta
      {"type": "meta",  "route", "confidence", "abstained"}   — once, after the gate
      {"type": "think", "text"}                               — live reasoning trace (thinking on)
      {"type": "token", "text"}                               — draft tokens, live
      {"type": "final", "answer": <Answer dict>}              — verified + cited

    Status events are emitted before meta, at real pipeline boundaries. The
    streamed tokens are an UNVERIFIED draft; the `final` event carries the
    verifier outcome, citations and any grounding warning. Non-streamed routes
    (cache / rate / abstain) emit meta + final with no token events.

    `think` events are DISPLAY-ONLY: the reasoning phase used to be silently
    buffered (thinking mode left the UI caret dead for the whole trace —
    staging feedback 2026-07-14), now it streams as its own channel. It is
    never accumulated into the draft, the saved answer, or the chat store.
    """
    import time as _t
    import uuid
    s = get_settings()
    query_id = str(uuid.uuid4())
    _t0 = _t.perf_counter()

    from .llm.client import set_thinking
    set_thinking(thinking)   # extended reasoning for this streamed query (contextvar)

    def _status(stage: str, label: str, **extra) -> dict:
        # t_ms = elapsed since request start; makes slow stages visible in the SSE
        # stream itself (agents / curl can diff consecutive events to find the hog).
        ev: dict = {"type": "status", "stage": stage, "label": label,
                    "t_ms": int((_t.perf_counter() - _t0) * 1000)}
        ev.update(extra)
        return ev

    from .query.security import scan_input
    clean_query, sec = scan_input(query)
    standalone = condense(clean_query, history)
    standalone = normalize_query(standalone)   # fix B: gated typo/grammar repair (no-op if clean)
    yield _status("reading", "Reading your question…")

    qa = understand(standalone)
    try:
        items = []
        for sec in qa.sections[:3]:
            items.append(f"Section {sec}")
        for rule in qa.rules[:max(0, 3 - len(items))]:
            items.append(f"Rule {rule}")
        if items:
            yield _status("identify", f"Identified {', '.join(items)}")
        else:
            yield _status("identify", "Understanding the question…")
    except Exception:
        yield _status("identify", "Understanding the question…")

    r = route(qa)
    trace(query_id, "route", route=r.value)
    yield _status("route", _ROUTE_STATUS.get(r.value, "Searching the law"))

    def _final(ans: Answer):
        try:
            log_answer(query, ans)     # same rich query-log record as the non-stream path
        except Exception:
            pass
        return {"type": "final", "answer": ans.model_dump(mode="json")}

    # --- chitchat: direct reply, no token stream ---
    if r == Route.chitchat:
        from .query.chitchat import chitchat_reply
        text = chitchat_reply(standalone, history)
        ans = Answer(query=query, route="chitchat", text=text,
                     confidence=1.0, abstained=False, disclaimer="")
        audit(clean_query, {"route": "chitchat"})
        yield {"type": "meta", "route": "chitchat", "confidence": 1.0,
               "abstained": False}
        yield _final(ans)
        return

    # --- ambiguity -> clarify (quick-reply chips, no retrieval) ---
    from .query.clarify import detect_ambiguity
    amb = detect_ambiguity(qa, history)
    if amb:
        ans = Answer(query=query, route="clarify", text=amb["question"],
                     confidence=1.0, abstained=False,
                     clarify_options=amb["chips"], disclaimer="")
        audit(clean_query, {"route": "clarify"})
        yield {"type": "meta", "route": "clarify", "confidence": 1.0, "abstained": False}
        yield _final(ans)
        return

    # --- cache ---
    if s.cache_enabled:
        from .cache import get_cache

        cached = get_cache().get(qa.normalized, _cache_meta(qa, r.value))
        if cached:
            cached.route = "cache"
            audit(clean_query, {"route": "cache", "hit": True})
            yield {"type": "meta", "route": "cache", "confidence": cached.confidence,
                   "abstained": cached.abstained}
            yield _final(cached)
            return

    # --- broad conceptual ("what is GST?") -> general tier directly (see the
    # non-stream path for the rationale). ---
    from .query.router import is_broad_conceptual
    if is_broad_conceptual(qa):
        yield _status("general", "Broad question — answering from general GST knowledge…")
        fb = _general_fallback_answer(clean_query, qa, "general", 0.6)
        if fb is not None:
            yield {"type": "meta", "route": fb.route, "confidence": fb.confidence,
                   "abstained": False}
            audit(clean_query, {"route": "general", "fallback": "broad_conceptual"})
            _maybe_cache(fb, qa)
            yield _final(fb)
            return

    # --- rate route: structured, no token stream ---
    if r == Route.rate:
        from .rates import answer_rate_query

        yield _status("search", "Looking up the official rate table")
        ans = answer_rate_query(qa)
        if ans.abstained:
            fb = _orchestrated_fallback(query, qa, "rate", ans.confidence)
            if fb is not None:
                audit(clean_query, {"route": "general", "fallback": "rate_miss"})
                yield {"type": "meta", "route": "general", "confidence": fb.confidence,
                       "abstained": False}
                yield _final(fb)
                return
            ans.text = s.p("confidence", "abstain_message", default="Insufficient source.")
        audit(clean_query, {"route": "rate", "confidence": ans.confidence, "abstained": ans.abstained})
        _maybe_cache(ans, qa)
        yield {"type": "meta", "route": "rate", "confidence": ans.confidence,
               "abstained": ans.abstained}
        yield _final(ans)
        return

    # --- computation route: deterministic engine, no token stream ---
    computed_note = None  # hybrid calc+context: exact figures carried into generation
    qa_ret = qa           # retrieval-view of the query (hybrid strips the calc clause)
    if r == Route.computation:
        from .compute import answer_computation

        yield _status("search", "Computing from the statutory formula")
        ans = answer_computation(qa)
        if ans is not None and not _hybrid_computation(qa):
            ans.query = query
            audit(clean_query, {"route": "computation", "confidence": ans.confidence})
            yield {"type": "meta", "route": "computation", "confidence": ans.confidence,
                   "abstained": False}
            yield _final(ans)
            return
        if ans is not None:
            # hybrid ask: keep the exact figures, retrieve ONLY the legal half
            # (parity with answer_query — the calc clause dilutes the reranker).
            computed_note = ans.text
            from .compute.route import strip_calc_clause
            stripped = strip_calc_clause(qa.raw)
            if stripped != qa.raw:
                qa_ret = understand(stripped)
            r = route(qa_ret)
            if r not in (Route.provision, Route.procedural, Route.multi_hop):
                r = Route.provision
            yield _status("compute", "Computed the exact figures — now retrieving the law…")
        else:
            r = Route.provision  # operands unclear -> fall back to retrieval below

    # --- retrieval routes ---
    hits, route_name = _retrieve_for_route(qa_ret, r)
    hits, corrected = _crag_loop(hits, qa_ret, r, route_name)
    if hits:
        items = _provision_items(hits)
        yield _status("search", f"Found {len(hits)} relevant passages",
                      count=len(hits), items=items)
    else:
        yield _status("search", "Searched the corpus — no strong match found")
    if corrected:
        yield _status("recheck", "Re-checked the sources for a closer match")

    confidence = score_confidence(hits, reranked=_reranked())
    if names_top_provision(hits, qa.sections, qa.rules):
        confidence = max(confidence, float(get_settings().p("confidence", "named_provision_floor", default=0.7)))
    as_of = str(qa.as_of) if qa.as_of else None

    if not hits or should_abstain(confidence, reference_dominated=reference_dominated(hits)):
        # assistant fallback for general/conceptual questions before a hard abstain.
        # Announce it FIRST — the chain (official web -> open internet -> general) can
        # take a while, and the trail should say why nothing is streaming yet.
        yield _status("fallback", "Not in the documents — checking official sources and the internet…")
        # Blended fallback (owner ask 2026-07-09), STREAMED: one generation over corpus
        # extracts + fetched web page + general knowledge instead of the tier chain's
        # 2-3 sequential non-streamed LLM calls — those left the caret dead for 1-2
        # minutes at self-hosted token rates while summaries were built and discarded.
        if s.p("orchestration", "blend_fallback", default=False):
            from .llm.client import _strip_think
            from .llm.generate import blended_answer_stream
            from .orchestration import gather_web

            wr, tier = gather_web(query, qa)
            if wr is not None:
                dom = wr.url.split("/")[2] if "://" in wr.url else wr.url
                yield _status("web", f"Read {dom} — blending it with the document set…")
            fb_route = tier or "general"   # NOT `route`: that name is the router fn above
            floor, disclaimer = _BLEND_META[fb_route]
            conf = max(confidence, floor)
            bhits = (hits or [])[:5]
            tokens = blended_answer_stream(qa.normalized, bhits, web=wr,
                                           computed=computed_note, emit_think=True)
            # peek the first ANSWER chunk before emitting meta: a stubbed LLM yields one
            # "[STUB…" chunk, which must not stream to the UI — fall through to the
            # classic chain instead. Reasoning ('think') items pass through live while
            # peeking, so a thinking-mode trace shows even before the route commits.
            first = ""
            for kind, tok in tokens:
                if kind == "think":
                    yield {"type": "think", "text": tok}
                    continue
                first = tok
                break
            if first and not _is_stub(first):
                yield {"type": "meta", "route": fb_route, "confidence": conf,
                       "abstained": False}
                yield _status("generate",
                              "Writing the answer — cited documents first, then web and "
                              "general knowledge…")
                parts = [first]
                yield {"type": "token", "text": first}
                for kind, tok in tokens:
                    if kind == "think":
                        yield {"type": "think", "text": tok}
                        continue
                    parts.append(tok)
                    yield {"type": "token", "text": tok}
                # strip fixes the SAVED answer; the streamed draft may briefly show the
                # narration sentence, but the final event replaces the draft wholesale
                text = _strip_meta_narration(_strip_think("".join(parts)))
                guard = ((qa.sections or qa.rules) and _unsupported_durations(
                    text, query + " " + ((wr.text or "") if wr is not None else ""), bhits))
                if text and not _is_stub(text) and not guard:
                    text, citations = resolve_and_renumber(text, bhits)
                    if wr is not None:
                        text += f"\n\nSource: {wr.url} (retrieved {wr.fetched_at})"
                    ans = Answer(
                        query=query, route=fb_route, text=text, citations=citations,
                        confidence=conf, abstained=False, as_of=as_of,
                        disclaimer=disclaimer,
                    )
                    audit(clean_query, {"route": fb_route, "confidence": conf,
                                        "fallback": "blend",
                                        "cited": [c.label for c in citations]})
                    yield _final(ans)
                    return
            # stub LLM or guardrail trip -> classic chain (blend already tried here)
        fb = _orchestrated_fallback(query, qa, route_name, confidence, hits=hits,
                                    computed=computed_note, allow_blend=False)
        if fb is not None:
            yield {"type": "meta", "route": fb.route, "confidence": fb.confidence,
                   "abstained": False}
            yield _status("general", _FALLBACK_STATUS.get(fb.route, "Answering from general GST knowledge…"))
            audit(clean_query, {"route": fb.route, "confidence": fb.confidence,
                          "fallback": "low_confidence"})
            yield _final(fb)
            return
        yield {"type": "meta", "route": route_name, "confidence": confidence,
               "abstained": True}
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source."),
            confidence=confidence, abstained=True, as_of=as_of,
        )
        audit(clean_query, {"route": route_name, "confidence": confidence, "abstained": True})
        yield _final(ans)
        return

    yield {"type": "meta", "route": route_name, "confidence": confidence,
           "abstained": False}

    # --- definition linking (6.B) ---
    hits = _append_definitions(hits, qa)
    hits = _select_context_hits(hits, qa)   # Tier-1 context trim (same list -> consistent [n])

    # --- generate (streamed draft) ---
    from .llm.generate import generate_answer_stream

    yield _status("generate", "Writing a grounded answer…")
    tokens, ctx = generate_answer_stream(qa.normalized, hits, computed=computed_note,
                                         emit_think=True)
    parts: list[str] = []
    for kind, tok in tokens:
        if kind == "think":
            # live reasoning trace — display-only side channel, never appended to
            # `parts`, so it structurally cannot reach the saved answer
            yield {"type": "think", "text": tok}
            continue
        parts.append(tok)
        yield {"type": "token", "text": tok}
    # thinking-on streams a <think>…</think> block ahead of the answer; the UI shows the
    # activity trail (not live tokens), so nothing leaks, but the accumulated FINAL text
    # must have the reasoning block removed before it becomes the answer.
    from .llm.client import _strip_think
    text = _strip_think("".join(parts))

    # Parity with the non-stream path: a "sources don't cover this" draft gets ONE
    # widened retry (full named-provision context), then the web tier, then the labelled
    # general-knowledge fallback; the hard abstain below only fires when even the
    # fallback LLM is unavailable. The streamed draft already went out live (documented
    # as unverified); the `final` event is authoritative and replaces it in the UI.
    if (not _is_stub(text) and _looks_insufficient(text)
            and s.p("generation", "insufficient_retry", default=True)
            and confidence >= 0.55):
        wide_n = int(s.p("generation", "retry_max_blocks", default=8))
        wide_hits = hits + _named_retry_extras(qa, {h.chunk.chunk_id for h in hits})
        if len(wide_hits) > len(hits):
            # the draft already streamed; this retry is non-streamed and slow — say so,
            # or the UI caret just freezes with no explanation (tester 2026-07-14)
            yield _status("retry", "The draft wasn't fully supported by the sources — "
                                   "retrying with the complete named provisions…")
            from .llm.generate import generate_answer as _gen
            text2, ctx2 = _gen(qa.normalized, wide_hits[:wide_n + 6], computed=computed_note)
            if not _is_stub(text2) and not _looks_insufficient(text2):
                hits, text, ctx = wide_hits[:wide_n + 6], text2, ctx2
    if not _is_stub(text) and _looks_insufficient(text):
        # mid-answer route pivot: the streamed draft is being abandoned for the
        # web/general tier. Non-streamed and slow — label the wait so the frozen
        # caret has an explanation; the final event replaces the draft wholesale.
        yield _status("fallback", "The documents don't fully cover this — switching to "
                                  "official sources and general knowledge…")
        fb = _orchestrated_fallback(query, qa, route_name, confidence, hits=hits,
                                    computed=computed_note)
        if fb is not None:
            audit(clean_query, {"route": "general", "confidence": confidence,
                                "fallback": "insufficient_context", "security": sec})
            yield _final(fb)
            return
        ans = Answer(
            query=query, route=route_name,
            text="The indexed GST documents do not cover this question, and the "
                 "assistant model is currently unavailable for a general answer. "
                 "Please try again shortly, rephrase the question, or check the "
                 "relevant CBIC notification (cbic-gst.gov.in).",
            confidence=confidence, abstained=True, as_of=as_of,
        )
        audit(clean_query, {"route": route_name, "abstained": True,
                            "reason": "insufficient_context", "security": sec})
        yield _final(ans)
        return

    # --- verify (grounding check) ---
    # The NLI verifier's result is LOGGED-ONLY (blend mode: not shown to the user, see
    # below) yet it BLOCKS the final event. On CPU over the 20k-chunk context it runs
    # 100s+ per answer — generation finishes at ~37s, then the user waits ~120s on a
    # check nobody sees (2026-07-07: every provision query on gst.jaypokale.me stalled
    # here). Skip it on the stream by default; flip verifier.nli_on_stream to re-enable
    # (only sane once nli_device is cuda). The non-stream answer_query path still verifies.
    if s.p("verifier", "nli_on_stream", default=False):
        yield _status("verify", "Verifying the answer against the sources…")
        vr = _verify_maybe(text, ctx, confidence)
    else:
        vr = {"ok": True, "method": "skipped-stream-latency", "unsupported": []}

    # --- debate escalation (rare) ---
    debated = False
    if s.debate_enabled and not _is_stub(text) and needs_debate(query, confidence, ctx):
        text = debate(qa.normalized, ctx, text)
        debated = True
        vr = verify(text, ctx)

    text, citations = resolve_and_renumber(text, hits)
    # verifier outcome is recorded in the audit/query log for review, but NOT appended to
    # the user-facing answer (owner 2026-07-06: no "⚠ could not ground…" flag in the reply).

    # --- POL gate (1.8 parity): stale / not-yet-effective cited law -> abstain; warn-level
    # appends a caution. Was MISSING from the stream path (frontend never got this check). ---
    from .verify import pol_check
    pol_ok, pol_reasons, pol_sev = pol_check(hits, qa, has_citations=bool(citations))
    if pol_sev == "block":
        ans = Answer(
            query=query, route=route_name,
            text=s.p("confidence", "abstain_message", default="Insufficient authoritative source.")
                 + " (The provisions found are not valid law for the requested date: "
                 + "; ".join(pol_reasons) + ".)",
            confidence=confidence, abstained=True, as_of=as_of,
        )
        audit(clean_query, {"route": route_name, "abstained": True, "pol": pol_reasons})
        yield _final(ans)
        return
    if pol_reasons:
        text += "\n\n⚠ " + "; ".join(pol_reasons) + "."

    # fix B: fenced general-knowledge supplement (parity with answer_query); streamed as a
    # trailing block so the UI shows it under the visible "not from cited sources" rule.
    # SKIPPED in blend_mode (own-knowledge already woven into the streamed answer).
    if (s.p("generation", "general_supplement", default=False)
            and not s.p("generation", "blend_mode", default=False)
            and route_name in ("provision", "procedural")
            and not _is_stub(text) and vr.get("ok")):
        supp = general_supplement(qa.normalized, text)
        if supp:
            block = _SUPPLEMENT_HEADER + supp
            text += block
            yield {"type": "token", "text": block}

    # --- output scan (1.8 parity): redact PII leaked into the answer; was MISSING here ---
    from .query.security import scan_output
    text, _out_report = scan_output(text)

    ans = Answer(
        query=query, route=route_name, text=text, citations=citations,
        confidence=confidence, debated=debated, as_of=as_of,
    )
    audit(clean_query, {
        "route": route_name, "confidence": confidence, "debated": debated,
        "verifier": vr["method"], "verifier_ok": vr["ok"],
        "cited": [c.label for c in citations],
        "chunks": [h.chunk.chunk_id for h in hits],
        "security": sec, "pol": pol_sev,
    })
    _maybe_cache(ans, qa)
    yield _final(ans)


def _maybe_cache(ans: Answer, qa) -> None:
    # Never cache a STUB (all LLM providers throttled): it has no real answer text, and
    # caching it pins the throttle artifact for the whole TTL so later (un-throttled)
    # queries keep returning the stub from cache instead of a real grounded answer.
    # QUALITY FLOOR (RC-5): never cache a below-gate or ungrounded-route answer either —
    # the cache replayed a wrong low-confidence "what is GST" verbatim for every rephrase.
    s = get_settings()
    if not s.cache_enabled or ans.abstained or _is_stub(ans.text):
        return
    if ans.route in ("general", "web"):
        return
    if ans.confidence < s.confidence_threshold:
        return
    from .cache import get_cache

    meta = _cache_meta(qa, ans.route)
    get_cache().put(qa.normalized, meta, ans)
