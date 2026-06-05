"""Legal hierarchy-aware splitter.

Generic fixed-size chunking destroys statute meaning. This splitter:
  - splits on legal boundaries (Section -> sub-section -> clause -> proviso)
  - for unstructured docs (circulars/instructions) splits on layout headings
    (font/bold, supplied by ingestion.layout) or on semantic topic shifts
  - sizes chunks with the real bge-m3 tokenizer so nothing is silently truncated
  - prepends the full breadcrumb (Chapter > Section) to every child for recall
  - keeps each atomic provision whole when under the token budget
  - extracts cross-references for the graph layer
"""
from __future__ import annotations

import re
from typing import Iterable

from ..config import get_settings
from ..schema import Chunk, DocMeta
from .markers import HEAD_PREFIX, HSEP
from .semantic import semantic_split
from .tokenize import count_tokens, effective_max_tokens

# --- boundary patterns (Indian statutory drafting) ---
# A real section heading has a distinct signature: <optional * marker> Section <N>.
# <Capitalised Title>. The trailing period + capitalised title rejects the false
# anchors that wreck retrieval (line-wrapped cross-references, footnotes).
_SECTION = re.compile(r"^[ \t*]*(?:Section|Sec\.?)\s+(\d+[A-Z]?)\.\s+[A-Z]", re.M)
_SUBSEC = re.compile(r"^\s*\((\d+)\)", re.M)            # (1) (2) ...
_CLAUSE = re.compile(r"^\s*\(([a-z])\)", re.M)          # (a) (b) ...
_PROVISO = re.compile(r"\bProvided that\b", re.I)
_RULE = re.compile(r"^[ \t*]*Rule\s+(\d+[A-Z]?)\.\s+[A-Z]", re.M)
_CHAPTER = re.compile(r"^[ \t*]*CHAPTER\s+([IVXLCDM]+|\d+)\b", re.M | re.I)
# layout heading sentinel emitted by ingestion.layout: \x1fHEADING\x1f<level>\x1f<text>
_LHEAD = re.compile(rf"^{re.escape(HEAD_PREFIX)}(\d+){re.escape(HSEP)}(.*)$", re.M)
_MARKER = re.compile(rf"{re.escape(HEAD_PREFIX)}\d+{re.escape(HSEP)}")
# cross-refs to capture as graph edges
_XREF = re.compile(
    r"\b(?:section|sec\.?|rule|notification|circular)\s*"
    r"(\d+[A-Z]?(?:\([0-9a-z]+\))*|\d+/\d+(?:-[A-Za-z ]+)?)",
    re.I,
)

_MIN_STATUTE_ANCHORS = 3   # >= this many Section/Rule anchors => treat as statute


def _strip_markers(text: str) -> str:
    """Remove layout sentinels, keeping the heading text itself."""
    return _MARKER.sub("", text)


def _find_cross_refs(text: str) -> list[str]:
    refs = []
    for m in _XREF.finditer(text):
        refs.append(m.group(0).strip())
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
        configured = max_tokens or s.p("chunking", "max_tokens", default=480)
        # cap at the embedder window so chunks are never silently truncated
        self.max_tokens = effective_max_tokens(configured)
        self.min_piece_tokens = max(24, self.max_tokens // 12)
        self.overlap_sentences = int(s.p("chunking", "overlap_sentences", default=1) or 0)
        self.semantic_fallback = bool(s.p("chunking", "semantic_fallback", default=True))
        self.inject_parent = (
            inject_parent
            if inject_parent is not None
            else s.p("chunking", "inject_parent_header", default=True)
        )

    # --- segmentation ------------------------------------------------------
    def _chapter_for(self, pos: int, chapters: list[tuple[int, str]]) -> str:
        label = ""
        for cpos, clabel in chapters:
            if cpos <= pos:
                label = clabel
            else:
                break
        return label

    def _segments(self, text: str) -> list[tuple[str, str, str]]:
        """Return (header, body, chapter) units.

        Routing: a document with enough Section/Rule anchors is a statute -> use the
        legal regex path (clean citations). Otherwise it is unstructured (circular/
        instruction) -> use layout-heading anchors if present, else fall back to a
        single block that the semantic/window splitter handles.
        """
        clean = _strip_markers(text)
        legal = [(m.start(), f"Section {m.group(1)}") for m in _SECTION.finditer(clean)]
        legal += [(m.start(), f"Rule {m.group(1)}") for m in _RULE.finditer(clean)]
        legal.sort()

        if len(legal) >= _MIN_STATUTE_ANCHORS:
            return self._statute_segments(clean, legal)

        layout = [(m.start(), m.group(2).strip()) for m in _LHEAD.finditer(text)]
        if len(layout) >= 2:
            return self._layout_segments(text, layout)

        # no structure at all: one block, sized later by semantic/window split
        body = clean.strip()
        return [("", body, "")] if body else []

    def _statute_segments(self, clean: str, anchors: list[tuple[int, str]]):
        chapters = [(m.start(), f"Chapter {m.group(1).upper()}") for m in _CHAPTER.finditer(clean)]
        raw: list[tuple[int, str, str]] = []
        for i, (pos, header) in enumerate(anchors):
            end = anchors[i + 1][0] if i + 1 < len(anchors) else len(clean)
            raw.append((pos, header, clean[pos:end].strip()))
        # A table of contents lists every "Section N <title>" back-to-back, yielding
        # short heading-only stubs that duplicate (and outrank) the real bodies. For
        # each label keep only the longest segment — the actual body — drop the stub.
        best: dict[str, tuple[int, str]] = {}
        for pos, header, body in raw:
            if header not in best or len(body) > len(best[header][1]):
                best[header] = (pos, body)
        ordered = sorted(best.items(), key=lambda kv: kv[1][0])
        return [(h, body, self._chapter_for(pos, chapters)) for h, (pos, body) in ordered]

    def _layout_segments(self, marked: str, anchors: list[tuple[int, str]]):
        out: list[tuple[str, str, str]] = []
        for i, (pos, header) in enumerate(anchors):
            end = anchors[i + 1][0] if i + 1 < len(anchors) else len(marked)
            body = _strip_markers(marked[pos:end]).strip()
            if body:
                out.append((header[:80], body, ""))
        return out

    # --- sub-splitting -----------------------------------------------------
    # `budget` is the per-segment token ceiling: the embed window minus the
    # breadcrumb prefix that split() prepends, so the *assembled* chunk text never
    # crosses the window (no silent truncation, regardless of crumb length).
    def _maybe_subsplit(self, header: str, body: str, budget: int) -> Iterable[str]:
        if count_tokens(body) <= budget:
            yield body
            return
        is_legal = header.startswith(("Section", "Rule"))
        if is_legal:
            # statute body: split by sub-section / clause, keep parent header
            positions = sorted(
                [m.start() for m in _SUBSEC.finditer(body)]
                + [m.start() for m in _CLAUSE.finditer(body)]
            )
            pieces = list(self._clause_split(body, positions)) if positions else [body]
        elif self.semantic_fallback:
            # unstructured prose: split on meaning shifts
            pieces = semantic_split(body, budget)
        else:
            pieces = list(self._window(body, budget))
        # hard budget enforcement: a clause/sentence still over the window is
        # sentence-windowed, and a pathological run-on with no sentence boundary is
        # word-windowed, so nothing is ever silently truncated at encode time.
        for piece in pieces:
            if count_tokens(piece) <= budget:
                yield piece
                continue
            for win in self._window(piece, budget):
                if count_tokens(win) > budget:
                    yield from self._word_window(win, budget)
                else:
                    yield win

    def _clause_split(self, body: str, positions: list[int]) -> Iterable[str]:
        positions = [0] + [p for p in positions if p > 0]
        pieces: list[str] = []
        for i, start in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else len(body)
            piece = body[start:end].strip()
            if piece:
                pieces.append(piece)
        # merge a too-small fragment into its neighbour so a single condition/proviso
        # is never stranded alone in its own chunk (overlap intent, row 6)
        merged: list[str] = []
        for piece in pieces:
            if merged and count_tokens(piece) < self.min_piece_tokens:
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        for piece in merged:
            yield piece

    def _window(self, text: str, budget: int, overlap: int | None = None) -> Iterable[str]:
        overlap = self.overlap_sentences if overlap is None else overlap
        sents = re.split(r"(?<=[.;])\s+", text)
        buf: list[str] = []
        for sent in sents:
            # close the window *before* adding a sentence that would overflow, so a
            # piece never crosses the budget (only a lone over-budget sentence does,
            # and that is handled by _word_window upstream).
            if buf and count_tokens(" ".join(buf + [sent])) > budget:
                yield " ".join(buf)
                buf = buf[-overlap:] if overlap > 0 else []
            buf.append(sent)
        if buf:
            yield " ".join(buf)

    def _word_window(self, text: str, budget: int) -> Iterable[str]:
        """Last-resort split for a single sentence that exceeds the budget (long
        enumerated lists with no '.'/';'). Guarantees every piece fits the window."""
        buf: list[str] = []
        for word in text.split():
            if buf and count_tokens(" ".join(buf + [word])) > budget:
                yield " ".join(buf)
                buf = []
            buf.append(word)
        if buf:
            yield " ".join(buf)

    # --- assembly ----------------------------------------------------------
    def split(self, text: str, meta: DocMeta) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        for header, body, chapter in self._segments(text):
            parent = body  # full unit = the "big" context for small-to-big (clean)
            full_path = " > ".join(p for p in [meta.title, chapter, header] if p)
            # compact breadcrumb prepended to the embedded text for recall (no title,
            # which is constant within a doc and just spends tokens)
            crumb = " > ".join(p for p in [chapter, header] if p)
            # reserve the crumb's tokens so the assembled chunk stays within the
            # embed window even after the prefix is added.
            reserve = count_tokens(f"[{crumb}] ") if (self.inject_parent and crumb) else 0
            budget = max(32, self.max_tokens - reserve)
            for piece in self._maybe_subsplit(header, body, budget):
                text_unit = piece
                if self.inject_parent and crumb and not piece.startswith(crumb):
                    text_unit = f"[{crumb}] {piece}"
                chunks.append(
                    Chunk(
                        chunk_id=Chunk.make_id(meta.doc_id, idx),
                        doc_id=meta.doc_id,
                        text=text_unit,
                        parent_text=parent if parent != piece else None,
                        chunk_index=idx,
                        parent_section_path=full_path or None,
                        cross_refs=_find_cross_refs(piece),
                        meta=meta,
                    )
                )
                idx += 1
        return chunks


def split_document(text: str, meta: DocMeta) -> list[Chunk]:
    return LegalSplitter().split(text, meta)
