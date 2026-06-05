"""Extract DocMeta from parsed text. Regex-first (cheap, deterministic);
LLM fallback for fuzzy title/date when regex misses."""
from __future__ import annotations

import re
import uuid
from datetime import date, datetime
from typing import Optional

from ..schema import DocMeta, DocType, content_hash

_NOTIF = re.compile(r"Notification\s+No\.?\s*(\d{1,3}/\d{4}(?:-[A-Za-z ]+)?)", re.I)
_CIRCULAR = re.compile(r"Circular\s+No\.?\s*(\d+/\d+/?\d*)", re.I)
_SECTION = re.compile(r"\bSection\s+(\d+[A-Z]?)", re.I)
_RULE = re.compile(r"\bRule\s+(\d+[A-Z]?)", re.I)
_DATE = re.compile(
    r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})", re.I
)
_EFFECTIVE = re.compile(r"(?:with effect from|w\.e\.f\.?|effective from)\s+" + _DATE.pattern, re.I)

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["", "January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}


def _parse_date(m: Optional[re.Match]) -> Optional[date]:
    if not m:
        return None
    try:
        d, mon, y = m.group(1), m.group(2).lower(), m.group(3)
        return date(int(y), _MONTHS.get(mon, 1), int(d))
    except Exception:
        return None


def _classify(text: str, filename: str) -> DocType:
    low = (text[:2000] + " " + filename).lower()
    if "notification" in low:
        return DocType.notification
    if "circular" in low:
        return DocType.circular
    if "rule" in low and "section" not in low[:200]:
        return DocType.rule
    if "judgment" in low or "appellant" in low or "hon'ble" in low:
        return DocType.judgment
    if "faq" in low or "frequently asked" in low:
        return DocType.faq
    return DocType.act


def extract_meta(text: str, filename: str, source_url: Optional[str] = None) -> DocMeta:
    dtype = _classify(text, filename)
    notif = _NOTIF.search(text)
    circ = _CIRCULAR.search(text)
    sec = _SECTION.search(text)
    rule = _RULE.search(text)
    eff = _parse_date(_EFFECTIVE.search(text))
    issue = _parse_date(_DATE.search(text))

    title = filename.rsplit(".", 1)[0].replace("_", " ").strip()
    first_line = next((l.strip() for l in text.splitlines() if len(l.strip()) > 10), "")
    if first_line:
        title = first_line[:120]

    # Deterministic doc_id = filename slug + content hash. Re-ingesting the same
    # file produces the same doc_id (hence the same chunk_ids and point ids), so
    # upserts overwrite instead of piling up duplicates. Editing a file changes
    # the hash -> new doc_id (supersession is handled separately).
    chash = content_hash(text)
    stem = re.sub(r"[^a-z0-9]+", "-", filename.rsplit(".", 1)[0].lower()).strip("-")[:40]
    doc_id = f"{stem or 'doc'}-{chash[:12]}"

    return DocMeta(
        doc_id=doc_id,
        document_type=dtype,
        title=title,
        section_number=sec.group(1) if sec else None,
        rule_number=f"Rule {rule.group(1)}" if rule else None,
        notification_number=notif.group(1) if notif else None,
        circular_number=circ.group(1) if circ else None,
        issue_date=issue,
        effective_date=eff or issue,
        valid_from=eff or issue,
        valid_to=None,
        is_active=True,
        source_url=source_url,
        content_hash=chash,
    )
