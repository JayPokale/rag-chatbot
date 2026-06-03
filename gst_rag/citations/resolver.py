"""Map [n] markers in the answer to retrieved-chunk metadata. Every answer must
expose retrieved docs + section refs + notification refs."""
from __future__ import annotations

import re

from ..schema import Citation, RetrievalHit

_MARKER = re.compile(r"\[(\d+)\]")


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
                label=m.cite_label(),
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
                    marker=f"[{i}]", label=m.cite_label(), doc_type=m.document_type.value,
                    section_number=m.section_number, notification_number=m.notification_number,
                    effective_date=str(m.effective_date) if m.effective_date else None,
                    source_url=m.source_url,
                    doc_id=h.chunk.doc_id, chunk_id=h.chunk.chunk_id,
                    section_path=h.chunk.parent_section_path,
                )
            )
    return cites
