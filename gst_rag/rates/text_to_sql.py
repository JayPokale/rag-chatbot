"""Rate-route handler. Extract HSN/keyword from query -> structured lookup ->
exact, citable answer. No hallucinated percentages."""
from __future__ import annotations

import re

from ..query.understanding import QueryAnalysis
from ..schema import Answer, Citation
from .db import get_rates_db

_STOP = {"gst", "rate", "tax", "on", "of", "the", "what", "is", "for", "much", "how"}


def _keyword(qa: QueryAnalysis) -> str | None:
    words = [w for w in re.findall(r"[a-zA-Z]{3,}", qa.raw.lower()) if w not in _STOP]
    return words[-1] if words else None


def answer_rate_query(qa: QueryAnalysis) -> Answer:
    db = get_rates_db()
    hsn = qa.hsn_codes[0] if qa.hsn_codes else None
    rows = db.lookup(hsn=hsn, keyword=None if hsn else _keyword(qa), as_of=qa.as_of)

    if not rows:
        return Answer(
            query=qa.raw, route="rate", text="",
            confidence=0.0, abstained=True,
            as_of=str(qa.as_of) if qa.as_of else None,
        )

    lines, cites = [], []
    for i, r in enumerate(rows[:5], 1):
        total = r.cgst + r.sgst if r.cgst else r.igst
        # every rate names the notification it came from (document provenance), so a
        # reader never sees a bare number with no source.
        src = f" — Notification {r.notification_ref}" if r.notification_ref else ""
        eff = f", w.e.f. {r.effective_date}" if r.effective_date else ""
        lines.append(
            f"- {r.description} (HSN {r.hsn_code}): {total:.0f}% GST "
            f"(CGST {r.cgst:.1f}% + SGST {r.sgst:.1f}% / IGST {r.igst:.1f}%)"
            f"{src}{eff} [{i}]"
        )
        cites.append(
            Citation(
                marker=f"[{i}]",
                label=f"Rate schedule — HSN {r.hsn_code}",
                doc_type="rate_schedule",
                notification_number=r.notification_ref,
                effective_date=str(r.effective_date) if r.effective_date else None,
                source_url=r.source_url,
            )
        )
    return Answer(
        query=qa.raw, route="rate",
        text="GST rate(s):\n" + "\n".join(lines),
        citations=cites, confidence=0.9,
        as_of=str(qa.as_of) if qa.as_of else None,
    )
