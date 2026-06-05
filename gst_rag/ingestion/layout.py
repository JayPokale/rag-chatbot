"""Layout-aware PDF parsing: detect headings by font, not regex.

Plain text extraction throws away the visual cues a reader uses to see structure —
font size, bold, position. For statutes that print "Section 16." the regex splitter
is enough, but circulars, instructions and notifications use *visual* headings
("Clarification regarding ...", "Issue", "2. Background") that no statute regex
catches, so they collapse into one giant chunk.

This pass reads PyMuPDF's structured `dict` output, finds the body font size (the
most common line size), and marks any line that is visually a heading (larger or
bold + short) with a sentinel the splitter understands:

    \x1fHEADING\x1f<level>\x1f<text>

`\x1f` (ASCII Unit Separator) never appears in real text, so the marker round-trips
safely and the splitter strips it before emitting chunk text. Non-PDF inputs and
any PyMuPDF failure return None, and the caller falls back to plain `parse()`.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional

from ..chunking.markers import HEAD_PREFIX, HSEP
from ..logging_utils import get_logger

log = get_logger("layout")

_BOLD_FLAG = 1 << 4  # PyMuPDF span flag bit for bold


def _is_bold(span: dict) -> bool:
    if span.get("flags", 0) & _BOLD_FLAG:
        return True
    return "bold" in span.get("font", "").lower()


def _looks_heading(text: str, size: float, body_size: float, bold: bool) -> bool:
    """Visual heading heuristic, deliberately conservative (false splits hurt)."""
    words = text.split()
    if not words or len(words) > 16:
        return False
    if len(text) > 110:
        return False
    # running prose usually ends with a period/semicolon; headings rarely do
    if text.endswith((".", ";", ",")) and not bold and size <= body_size * 1.05:
        return False
    if size >= body_size * 1.12:          # clearly larger type
        return True
    if bold and len(words) <= 12:          # bold short line
        return True
    # ALL-CAPS short line (common circular section labels)
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(words) <= 10:
        return True
    return False


def _size_level(size: float, body_size: float) -> int:
    if size >= body_size * 1.35:
        return 1
    if size >= body_size * 1.18:
        return 2
    return 3


def parse_layout(path: Path) -> Optional[str]:
    """Return text with heading lines marked, or None if unavailable."""
    if path.suffix.lower() != ".pdf":
        return None
    try:
        import fitz  # PyMuPDF
    except Exception:
        return None
    try:
        doc = fitz.open(path)
        lines: list[tuple[float, bool, str]] = []  # (size, bold, text)
        for page in doc:
            d = page.get_text("dict")
            for block in d.get("blocks", []):
                if block.get("type") != 0:      # 0 = text block
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    text = unicodedata.normalize("NFKC", text)
                    if not text:
                        continue
                    size = max((s.get("size", 0.0) for s in spans), default=0.0)
                    bold = any(_is_bold(s) for s in spans)
                    lines.append((round(size, 1), bold, text))
        if len(lines) < 3:
            return None  # scanned/empty -> let OCR path handle it
        # body size = most common line size (the running paragraph type)
        body_size = Counter(s for s, _, _ in lines).most_common(1)[0][0] or 10.0

        out: list[str] = []
        heads = 0
        for size, bold, text in lines:
            if _looks_heading(text, size, body_size, bold):
                lvl = _size_level(size, body_size)
                out.append(f"{HEAD_PREFIX}{lvl}{HSEP}{text}")
                heads += 1
            else:
                out.append(text)
        marked = "\n".join(out).strip()
        if len(marked) < 50:
            return None
        log.info("layout parse %s: %d headings / %d lines", path.name, heads, len(lines))
        return marked
    except Exception as e:  # pragma: no cover - depends on env
        log.warning("layout parse failed (%s); falling back to plain text", e)
        return None
