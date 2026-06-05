"""Map [n] markers in the answer to retrieved-chunk metadata. Every answer must
expose retrieved docs + section refs + notification refs."""
from __future__ import annotations

import os
import re

from ..schema import Citation, RetrievalHit

_MARKER = re.compile(r"\[(\d+)\]")


# Scanned/letterhead PDFs leave mojibake in the parsed title + section path. These
# glyphs (and very-low-letter segments) mark a segment as garbage to drop.
_MOJI = set("£¢¬©®°±µ¶·¤¥§�")
_HASH_SUFFIX = re.compile(r"-[0-9a-f]{12,}$")
_PROV = re.compile(r"\b(?:Section|Rule)\s+\d+[A-Z]?(?:\([0-9A-Za-z]+\))*", re.I)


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
    if path:
        segs = [seg.strip() for seg in path.split(">") if seg.strip()]
        for seg in reversed(segs):           # prefer the most specific clean leaf
            if _clean_seg(seg):
                return seg
        mref = _PROV.search(path)            # else any 'Section N' / 'Rule N' mention
        if mref:
            return mref.group(0)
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
        label = f"{doc} — {prov}" if prov else doc
    # Date matters for legal citations (which version / instruction).
    dt = m.effective_date or m.issue_date
    if dt:
        label += f" · {dt.strftime('%d %b %Y')}"
    return label


def resolve_citations(answer_text: str, hits: list[RetrievalHit]) -> list[Citation]:
    used = sorted({int(m) for m in _MARKER.findall(answer_text)})
    cites: list[Citation] = []
    for n in used:
        if n < 1 or n > len(hits):
            continue
        ch = hits[n - 1].chunk
        m = ch.meta
        cites.append(
            Citation(
                marker=f"[{n}]",
                label=_cite_label(ch),
                doc_type=m.document_type.value,
                section_number=m.section_number,
                notification_number=m.notification_number,
                effective_date=str(m.effective_date) if m.effective_date else None,
                source_url=m.source_url,
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                section_path=ch.parent_section_path,
            )
        )
    # If the model cited nothing, surface the top sources anyway (no silent gaps).
    if not cites:
        for i, h in enumerate(hits[:3], 1):
            m = h.chunk.meta
            cites.append(
                Citation(
                    marker=f"[{i}]", label=_cite_label(h.chunk), doc_type=m.document_type.value,
                    section_number=m.section_number, notification_number=m.notification_number,
                    effective_date=str(m.effective_date) if m.effective_date else None,
                    source_url=m.source_url,
                    doc_id=h.chunk.doc_id, chunk_id=h.chunk.chunk_id,
                    section_path=h.chunk.parent_section_path,
                )
            )
    return cites
