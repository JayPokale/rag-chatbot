"""Map [n] markers in the answer to retrieved-chunk metadata. Every answer must
expose retrieved docs + section refs + notification refs."""
from __future__ import annotations

import os
import re

from ..config import get_settings
from ..schema import Citation, RetrievalHit

_MARKER = re.compile(r"\[(\d+)\]")
_WORD = re.compile(r"[a-z]{4,}")


def _shared_terms(answer_text: str, chunk_text: str) -> int:
    """Count of distinct content words (>=4 letters) the answer and the cited chunk share.
    A grounded citation's chunk is paraphrased in the answer and shares several terms; a
    wrongly-cited chunk shares almost none. Cheap, language-agnostic faithfulness signal."""
    aw = set(_WORD.findall(answer_text.lower()))
    cw = set(_WORD.findall((chunk_text or "").lower()))
    return len(aw & cw)


# Scanned/letterhead PDFs leave mojibake in the parsed title + section path. These
# glyphs (and very-low-letter segments) mark a segment as garbage to drop.
_MOJI = set("£¢¬©®°±µ¶·¤¥§�")
_HASH_SUFFIX = re.compile(r"-[0-9a-f]{12,}$")
_PROV = re.compile(r"\b(?:Section|Rule)\s+\d+[A-Z]?(?:\([0-9A-Za-z]+\))*", re.I)
_PARA = re.compile(r"\b(\d+(?:\.\d+)+)\b")   # paragraph/clause numbering: 3.1, 3.1.1


def _para_num(path: str) -> str:
    """Extract a paragraph/clause number (3.1.1, 3.1) from a section path, deepest
    segment first. These tokens survive OCR even when the surrounding words are
    garbled, so they disambiguate citations from the same heavily-scanned doc."""
    for seg in reversed([s.strip() for s in (path or "").split(">") if s.strip()]):
        m = _PARA.search(seg)
        if m:
            return m.group(1)
    return ""


_SECNUM = re.compile(r"\b(?:Section|Rule)\s+(\d+[A-Z]?(?:\([0-9A-Za-z]+\))*)", re.I)


def _section_from_path(path: str, fallback=None):
    """Per-chunk section/rule number from the breadcrumb. The doc-level
    meta.section_number is a whole-PDF artifact (e.g. '73' stamped on every bare-law
    chunk), so trust the path; fall back to the doc value only when the path names no
    provision (e.g. a single-topic circular)."""
    if path:
        m = _SECNUM.search(path)
        if m:
            return m.group(1)
    return fallback


def _norm_lbl(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _echoes(a: str, b: str) -> bool:
    """True when two labels are the same up to punctuation/whitespace/case."""
    return bool(_norm_lbl(a)) and _norm_lbl(a) == _norm_lbl(b)


def _doc_name(m) -> str:
    """Clean, stable document name. The parsed `title` is often a garbled
    letterhead/date on scanned PDFs, and source_url is frequently empty — but the
    doc_id is built as '<filename-slug>-<hash>', so recover the slug from it."""
    did = (getattr(m, "doc_id", "") or "").strip()
    slug = _HASH_SUFFIX.sub("", did)
    if slug:
        return slug.replace("-", " ").strip().title()
    if m.source_url:
        base = os.path.splitext(os.path.basename(m.source_url.rstrip("/")))[0]
        base = re.sub(r"[._\-]+", " ", base).strip()
        if base:
            return base
    return (m.title or m.document_type.value).strip()


def _clean_seg(s: str) -> bool:
    """A breadcrumb segment worth showing: short, mojibake-free, has a real word."""
    s = s.strip()
    if not s or len(s) > 60:
        return False
    if any(c in _MOJI for c in s):
        return False
    if re.fullmatch(r"\d+[A-Za-z]?(?:\([0-9A-Za-z]+\))*", s):  # clause leaf '17(5)(a)'
        return True
    if not re.search(r"[A-Za-z]{3}", s):     # rejects 'o t lr rl', 'o'>t', etc.
        return False
    letters = sum(c.isalpha() for c in s)
    return letters >= max(3, 0.4 * len(s))


def _provision(path: str, m) -> str:
    """Best clean provision label from the (often garbled) section path."""
    doc = _doc_name(m)
    if path:
        segs = [seg.strip() for seg in path.split(">") if seg.strip()]
        for seg in reversed(segs):           # most specific clean leaf that isn't the doc echo
            if _clean_seg(seg) and not _echoes(seg, doc):
                return seg
        para = _para_num(path)               # garbled leaf, but the para number is intact
        if para:
            return f"¶{para}"
        mref = _PROV.search(path)            # else any 'Section N' / 'Rule N' mention
        if mref:
            return mref.group(0)
        for seg in reversed(segs):           # last resort: any clean seg (caller drops echoes)
            if _clean_seg(seg):
                return seg
    if m.notification_number:
        return f"Notification {m.notification_number}"
    if m.circular_number:
        return f"Circular {m.circular_number}"
    return ""


def _cite_label(ch) -> str:
    """Per-chunk citation label. Once a section has been opened (LLM-cleaned), reuse
    that nice title; otherwise build '<doc> — <clean provision>' from doc_id + a
    sanitised section path (raw title/section_number are unreliable artifacts)."""
    from ..llm.section_render import cached_title

    m = ch.meta
    nice = cached_title(ch.text, ch.parent_section_path or "")
    if nice:
        label = nice
    else:
        doc = _doc_name(m)
        prov = _provision(ch.parent_section_path or "", m)
        if prov and _echoes(prov, doc):      # never emit 'X — X'
            prov = ""
        label = f"{doc} — {prov}" if prov else doc
    # Date matters for legal citations (which version / instruction).
    dt = m.effective_date or m.issue_date
    if dt:
        label += f" · {dt.strftime('%d %b %Y')}"
    return label


def _disambiguate(cites: list[Citation]) -> list[Citation]:
    """No two citations may share an identical visible label. Collisions get a
    paragraph suffix (— ¶3.1.1) when one is recoverable from the path, else a · #n
    ordinal — so the UI never shows two rows that look the same."""
    from collections import Counter

    counts = Counter(c.label for c in cites)
    final: set[str] = set()
    for i, c in enumerate(cites, 1):
        if counts[c.label] > 1:
            para = _para_num(c.section_path or "")
            cand = f"{c.label} — ¶{para}" if (para and f"¶{para}" not in c.label) else ""
            if not cand or cand in final:
                cand = f"{c.label} · #{i}"
            c.label = cand
        final.add(c.label)
    return cites


def _make_cite(marker: str, ch) -> Citation:
    m = ch.meta
    return Citation(
        marker=marker,
        label=_cite_label(ch),
        doc_type=m.document_type.value,
        section_number=_section_from_path(ch.parent_section_path, m.section_number),
        notification_number=m.notification_number,
        effective_date=str(m.effective_date) if m.effective_date else None,
        source_url=m.source_url,
        doc_id=ch.doc_id,
        chunk_id=ch.chunk_id,
        section_path=ch.parent_section_path,
    )


def _build_pruned(answer_text: str, hits: list[RetrievalHit]) -> list[Citation]:
    """Shared core: build citations for the [n] markers found in the answer, prune the
    low-overlap ones (config-gated). Citation.marker keeps the ORIGINAL [n]."""
    s = get_settings()
    prune = bool(s.p("generation", "prune_citations", default=False))
    min_shared = int(s.p("generation", "citation_min_shared", default=3))

    used = sorted({int(m) for m in _MARKER.findall(answer_text)})
    built: list[tuple[Citation, int]] = []     # (citation, shared-term count with answer)
    for n in used:
        if n < 1 or n > len(hits):
            continue
        ch = hits[n - 1].chunk
        built.append((_make_cite(f"[{n}]", ch), _shared_terms(answer_text, ch.text or "")))

    if built:
        cites = [c for c, _ in built]
        # Tier-1: drop a cited source that barely overlaps the answer ("wrong things
        # referred"). Conservative — only when there is more than one citation, only when
        # the answer is substantive enough for overlap to be meaningful (a 3-word answer
        # shares nothing with anything), and never prune to zero (keep the best as a floor).
        ans_words = len(set(_WORD.findall(answer_text.lower())))
        if prune and len(built) > 1 and ans_words >= 6:
            kept = [c for c, sh in built if sh >= min_shared]
            cites = kept or [max(built, key=lambda cs: cs[1])[0]]
    else:
        # Model cited nothing: surface the single best source ONLY when it actually
        # overlaps the answer — attaching an unrelated top hit was itself a citation
        # error (the "what is GST → DRC-03 apartment rates" case).
        cites = []
        if hits and _shared_terms(answer_text, hits[0].chunk.text or "") >= min_shared:
            cites = [_make_cite("[1]", hits[0].chunk)]
    return cites


def resolve_citations(answer_text: str, hits: list[RetrievalHit]) -> list[Citation]:
    return _disambiguate(_build_pruned(answer_text, hits))


def resolve_and_renumber(answer_text: str, hits: list[RetrievalHit]) -> tuple[str, list[Citation]]:
    """resolve_citations + marker hygiene: after pruning, the [n] markers in the text
    used to keep their original numbers while the visible citation list shrank — answers
    showing "[5]" against a 3-row list. Here the surviving citations are renumbered
    sequentially in first-appearance order, every kept marker in the text is rewritten to
    its new number, and dangling markers (pruned, or out of range — a model-invented
    "[7]" with 5 sources) are stripped. Returns (rewritten_text, citations)."""
    cites = _build_pruned(answer_text, hits)
    kept_old = []                                  # old n, in first-appearance order
    kept_set = {int(c.marker.strip("[]")) for c in cites}
    for m in _MARKER.finditer(answer_text):
        n = int(m.group(1))
        if n in kept_set and n not in kept_old:
            kept_old.append(n)
    mapping = {old: i + 1 for i, old in enumerate(kept_old)}

    def _sub(m: re.Match) -> str:
        n = int(m.group(1))
        return f"[{mapping[n]}]" if n in mapping else ""

    text = _MARKER.sub(_sub, answer_text)
    text = re.sub(r"[ \t]+([.,;:)\]])", r"\1", text)   # tidy space left by stripped markers
    text = re.sub(r"[ \t]{2,}", " ", text)
    by_old = {int(c.marker.strip("[]")): c for c in cites}
    ordered = [by_old[old] for old in kept_old]
    for c in ordered:
        c.marker = f"[{mapping[int(c.marker.strip('[]'))]}]"
    # a no-marker answer with a rescued top-source keeps its [1]
    if not ordered and cites:
        ordered = cites
    return text, _disambiguate(ordered)
