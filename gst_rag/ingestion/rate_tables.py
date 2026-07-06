"""Rate-schedule table auto-extraction from notification PDFs (6.C).

Extracts (S.No | HSN/Chapter | description | rate%) from schedule tables in
rate notifications and converts them to RateRow upserts. Gated by
ingestion.rate_table_extraction config. Never blocks ingest — any failure logs
and returns [].

Quality gate: require ≥3 columns, at least one numeric rate value, and a
recognizable HSN/description column. Messy/merged-cell tables are skipped.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ..logging_utils import get_logger
from ..schema import DocMeta

log = get_logger("rate_tables")

# Heuristics for table column roles
_RATE_HEADER_RE = re.compile(r"\brate|cgst|sgst|igst|gst\b", re.I)
_HSN_HEADER_RE = re.compile(r"\bhsn|chapter|heading|tariff|sac\b", re.I)
_DESC_HEADER_RE = re.compile(r"\bdescription|commodity|goods|services|name\b", re.I)
_RATE_VAL_RE = re.compile(r"(\d+\.?\d*)\s*%?")
_SCHEDULE_TRIGGER_RE = re.compile(r"\bSchedule\b|\bS\.\s*No\.\b|\bSerial\s+No\b", re.I)
# "65% of the applicable rate" (leased-vehicle abatement, notif 37/38-2017) is a
# percentage OF a rate, not a rate — ingesting it produced "EVs: 130% GST".
_PCT_OF_RATE_RE = re.compile(
    r"(?:%|per\s*cent\.?)\s*of\b|of\s+the\s+(?:applicable|aggregate|central|state|said)?\s*"
    r"(?:tax\s+)?rate", re.I)
# Highest real GST slab (40% demerit rate, 2025 rationalisation). Anything above is a
# parse artifact (a "65% of rate" abatement, a serial number, a cess column bleed).
_MAX_GST_RATE = 40.0


def _is_rate_notification(meta: DocMeta) -> bool:
    doc_type = meta.document_type.value if meta.document_type else ""
    title = (meta.title or "").lower()
    notif = (meta.notification_number or "").lower()
    return doc_type == "notification" and (
        "rate" in title or "rate" in notif or "ctr" in notif or "itr" in notif
    )


def _map_columns(headers: list[str]) -> dict[str, int]:
    """Map column roles to indices from header row. Returns {} if ambiguous."""
    roles: dict[str, int] = {}
    for i, h in enumerate(headers):
        h_clean = (h or "").strip().lower()
        if not h_clean:
            continue
        if "sno" in h_clean.replace(" ", "").replace(".", "") or h_clean in ("sl", "s.no", "sr"):
            roles.setdefault("sno", i)
        elif _HSN_HEADER_RE.search(h_clean):
            roles.setdefault("hsn", i)
        elif _DESC_HEADER_RE.search(h_clean):
            roles.setdefault("desc", i)
        elif _RATE_HEADER_RE.search(h_clean):
            roles.setdefault("rate", i)
    return roles


def _parse_rate(val: str) -> Optional[float]:
    if not val:
        return None
    s = str(val)
    if _PCT_OF_RATE_RE.search(s):
        return None                      # "65% of the applicable rate" is not a rate
    m = _RATE_VAL_RE.search(s)
    if m:
        try:
            r = float(m.group(1))
            if 0 <= r <= _MAX_GST_RATE:
                return r
        except ValueError:
            pass
    return None


def extract_rate_tables(pdf_path: Path, meta: DocMeta) -> list:
    """Extract RateRow objects from schedule tables in a notification PDF.

    Returns [] if:
    - rate_table_extraction is disabled
    - document is not a rate notification
    - pdfplumber unavailable
    - no recognizable schedule tables found
    Never raises — always returns a list (possibly empty).
    """
    from ..config import get_settings
    if not get_settings().p("ingestion", "rate_table_extraction", default=True):
        return []
    if not _is_rate_notification(meta):
        return []

    try:
        import pdfplumber
    except ImportError:
        log.debug("pdfplumber not available; rate table extraction skipped")
        return []

    from ..schema import RateRow

    rows: list[RateRow] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in (tables or []):
                    extracted = _parse_table(table, meta)
                    rows.extend(extracted)
    except Exception as e:
        log.warning("rate table extraction failed for %s: %s", pdf_path.name, e)
    return rows


def _parse_table(table: list[list], meta: DocMeta) -> list:
    """Parse one pdfplumber table into RateRow objects. Returns [] on any quality failure."""
    if not table or len(table) < 2:
        return []
    # Quality gate: must have ≥3 columns
    col_count = max(len(row) for row in table)
    if col_count < 3:
        return []

    # Find header row (first row with recognizable headers)
    headers = None
    data_start = 0
    for i, row in enumerate(table[:3]):
        cells = [str(c or "").strip() for c in row]
        if _HSN_HEADER_RE.search(" ".join(cells)) or _RATE_HEADER_RE.search(" ".join(cells)):
            headers = cells
            data_start = i + 1
            break

    if headers is None:
        return []

    roles = _map_columns(headers)
    if "desc" not in roles and "hsn" not in roles:
        return []
    if "rate" not in roles:
        return []

    from ..schema import RateRow

    results = []
    for row in table[data_start:]:
        cells = [str(c or "").strip() for c in row]
        if len(cells) <= max(roles.values()):
            continue
        desc = cells[roles["desc"]] if "desc" in roles else ""
        hsn = cells[roles["hsn"]] if "hsn" in roles else ""
        rate_raw = cells[roles["rate"]]
        rate = _parse_rate(rate_raw)
        if rate is None:
            continue
        if not desc and not hsn:
            continue
        # Split into CGST + SGST half-rates (assume IGST = full rate). _parse_rate
        # bounds rate to a real slab, so halving is always correct — the old
        # "rate>50 → cgst=sgst=rate" branch is what turned a mis-parsed 65 into 130%.
        cgst = rate / 2
        sgst = cgst
        igst = rate
        try:
            results.append(RateRow(
                hsn_code=hsn or None,
                description=desc or hsn,
                cgst=cgst,
                sgst=sgst,
                igst=igst,
                effective_date=meta.effective_date,
                notification_ref=meta.notification_number,
                source_url=meta.source_url,
            ))
        except Exception:
            continue

    if results:
        log.info("rate table: extracted %d rows from %s", len(results), meta.cite_label())
    return results
