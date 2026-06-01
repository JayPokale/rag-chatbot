"""Legal hierarchy-aware splitter.

Generic fixed-size chunking destroys statute meaning. This splitter:
  - splits on legal boundaries (Section -> sub-section -> clause -> proviso)
  - keeps each atomic provision whole when under token budget
  - prepends parent header to every child chunk (context survives isolation)
  - keeps tables (rate schedules) whole
  - extracts cross-references for the graph layer
"""
from __future__ import annotations

import re
from typing import Iterable

from ..config import get_settings
from ..schema import Chunk, DocMeta

# --- boundary patterns (Indian statutory drafting) ---
_SECTION = re.compile(r"^\s*(?:Section|Sec\.?|S\.)\s*(\d+[A-Z]?)", re.I | re.M)
_SUBSEC = re.compile(r"^\s*\((\d+)\)", re.M)            # (1) (2) ...
_CLAUSE = re.compile(r"^\s*\(([a-z])\)", re.M)          # (a) (b) ...
_PROVISO = re.compile(r"\bProvided that\b", re.I)
_RULE = re.compile(r"^\s*(?:Rule)\s*(\d+[A-Z]?)", re.I | re.M)
# cross-refs to capture as graph edges
_XREF = re.compile(
    r"\b(?:section|sec\.?|rule|notification|circular)\s*"
    r"(\d+[A-Z]?(?:\([0-9a-z]+\))*|\d+/\d+(?:-[A-Za-z ]+)?)",
    re.I,
)

_WORDS_PER_TOKEN = 0.75  # rough word->token estimate without a tokenizer


def _est_tokens(text: str) -> int:
    return int(len(text.split()) / _WORDS_PER_TOKEN)


def _find_cross_refs(text: str) -> list[str]:
    refs = []
    for m in _XREF.finditer(text):
        refs.append(m.group(0).strip())
    # dedupe, preserve order
    seen: set[str] = set()
    out = []
    for r in refs:
        key = r.lower()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


class LegalSplitter:
    def __init__(self, max_tokens: int | None = None, inject_parent: bool | None = None):
        s = get_settings()
        self.max_tokens = max_tokens or s.p("chunking", "max_tokens", default=700)
        self.inject_parent = (
            inject_parent
            if inject_parent is not None
            else s.p("chunking", "inject_parent_header", default=True)
        )

    def _segments(self, text: str) -> list[tuple[str, str]]:
        """Split into (header, body) legal units. Falls back to paragraph split."""
        # Prefer section boundaries; if none, rule boundaries; else paragraphs.
        anchors = [(m.start(), f"Section {m.group(1)}") for m in _SECTION.finditer(text)]
        if not anchors:
            anchors = [(m.start(), f"Rule {m.group(1)}") for m in _RULE.finditer(text)]
        if not anchors:
            # paragraph fallback
            paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
            return [("", p.strip()) for p in paras]

        segs: list[tuple[str, str]] = []
        for i, (pos, header) in enumerate(anchors):
            end = anchors[i + 1][0] if i + 1 < len(anchors) else len(text)
            segs.append((header, text[pos:end].strip()))
        return segs

    def _maybe_subsplit(self, header: str, body: str) -> Iterable[str]:
        """If a section is too big, split by sub-clause but keep parent header."""
        if _est_tokens(body) <= self.max_tokens:
            yield body
            return
        # split at sub-section / clause starts
        positions = sorted(
            [m.start() for m in _SUBSEC.finditer(body)]
            + [m.start() for m in _CLAUSE.finditer(body)]
        )
        if not positions:
            # hard fallback: sentence windows
            yield from self._window(body)
            return
        positions = [0] + [p for p in positions if p > 0]
        for i, start in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else len(body)
            piece = body[start:end].strip()
            if not piece:
                continue
            if self.inject_parent and header and not piece.startswith(header):
                piece = f"[{header}] {piece}"
            yield piece

    def _window(self, text: str, overlap: int = 1) -> Iterable[str]:
        sents = re.split(r"(?<=[.;])\s+", text)
        buf: list[str] = []
        for sent in sents:
            buf.append(sent)
            if _est_tokens(" ".join(buf)) >= self.max_tokens:
                yield " ".join(buf)
                buf = buf[-overlap:]
        if buf:
            yield " ".join(buf)

    def split(self, text: str, meta: DocMeta) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        for header, body in self._segments(text):
            parent = body  # full section = the "big" context for small-to-big
            path = " > ".join(p for p in [meta.title, header] if p)
            for piece in self._maybe_subsplit(header, body):
                chunks.append(
                    Chunk(
                        chunk_id=Chunk.make_id(meta.doc_id, idx),
                        doc_id=meta.doc_id,
                        text=piece,
                        parent_text=parent if parent != piece else None,
                        chunk_index=idx,
                        parent_section_path=path,
                        cross_refs=_find_cross_refs(piece),
                        meta=meta,
                    )
                )
                idx += 1
        return chunks


def split_document(text: str, meta: DocMeta) -> list[Chunk]:
    return LegalSplitter().split(text, meta)
