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
from ..schema import Chunk, DocMeta, content_hash
from .markers import HEAD_PREFIX, HSEP
from .semantic import semantic_split
from .tokenize import count_tokens, effective_max_tokens

# --- boundary patterns (Indian statutory drafting) ---
# A real section heading has a distinct signature: <optional * marker> Section <N>.
# <Capitalised Title>. The trailing period + capitalised title rejects the false
# anchors that wreck retrieval (line-wrapped cross-references, footnotes).
#
# AMENDMENT-MARKER TOLERANCE (RC-1, docs/analysis_report.md): amended/inserted provisions
# in the bare-law PDF carry footnote superscripts that fuse into the extracted text and
# defeated a bare line-start match, silently DROPPING the provision (its body then glued
# onto the previous anchor — the 'Rule 59 indexed as Rule 58' drift). Real formats seen:
#   '15Section 51. Tax deduction at source.-'        digits fused to the word
#   '7[Section 74A. Determination of tax…'           amendment bracket prefix
#   '51[Rule 80. Annual return .-'                   amendment bracket prefix
#   'Rule 62. 19[Form and manner of submission…'     marker before the TITLE capital
# A leading quote ('"Rule 61. …', a footnote quoting the PRE-substitution text) is
# deliberately NOT matched — that text is the repealed version, not the current law.
_AMEND_PRE = r"(?:\d{1,3}\s*\[)?\s*|\d{1,3}"            # '51[' / '15' fused / nothing
_TITLE_PRE = r"(?:\d{1,3}\[)?\s*"                       # '19[' before the title capital
_SECTION = re.compile(
    rf"^[ \t*]*(?:{_AMEND_PRE})(?:Section|Sec\.?)\s+(\d+[A-Z]?)\.\s*{_TITLE_PRE}[A-Z]", re.M)
_SUBSEC = re.compile(r"^\s*\((\d+)\)", re.M)            # (1) (2) ...
_CLAUSE = re.compile(r"^\s*\(([a-z])\)", re.M)          # (a) (b) ...
_PROVISO = re.compile(r"\bProvided that\b", re.I)
_RULE = re.compile(
    rf"^[ \t*]*(?:{_AMEND_PRE})Rule\s+(\d+[A-Z]?)\.\s*{_TITLE_PRE}[A-Z]", re.M)
_CHAPTER = re.compile(r"^[ \t*]*CHAPTER\s+([IVXLCDM]+|\d+)\b", re.M | re.I)
# layout heading sentinel emitted by ingestion.layout: \x1fHEADING\x1f<level>\x1f<text>
_LHEAD = re.compile(rf"^{re.escape(HEAD_PREFIX)}(\d+){re.escape(HSEP)}(.*)$", re.M)
_MARKER = re.compile(rf"{re.escape(HEAD_PREFIX)}\d+{re.escape(HSEP)}")
# markdown ATX heading ("## FACTS", "### HELD") — the structure of case-law .md docs,
# which carry NO statute anchors and would otherwise fall to the per-sentence semantic
# splitter (embeds at chunk-time = slow + over-fragmented).
_MDHEAD = re.compile(r"^(#{1,6})\s+(\S.*)$", re.M)
_MIN_MD_HEADS = 1          # >= this many markdown headings => treat as a markdown doc
# cross-refs to capture as graph edges
_XREF = re.compile(
    r"\b(?:section|sec\.?|rule|notification|circular)\s*"
    r"(\d+[A-Z]?(?:\([0-9a-z]+\))*|\d+/\d+(?:-[A-Za-z ]+)?)",
    re.I,
)

_MIN_STATUTE_ANCHORS = 3   # >= this many Section/Rule anchors => treat as statute

# Act/Rules PART boundaries inside a multi-Act compendium (the bare-law PDF holds the
# CGST Act, CGST Rules, IGST Act/Rules, UTGST Act and the Compensation Act back-to-back).
# Without these, 'Section 12' of the IGST Act and 'Section 12' of the CGST Act collide on
# one breadcrumb/graph key and the wrong Act's provision gets boosted (the 'time of
# supply → IGST §12 place-of-supply' miss). Case-SENSITIVE on purpose: real part titles
# are ALL-CAPS at line start (and may wrap mid-phrase, hence \s+); in-text references
# ('…means the Central Goods and Services Tax Act…') are lower/Title case and must NOT
# create a boundary. The Compensation Act's title is Title-Case with a capital 'To'
# ('(Compensation To States)') which references never use.
_ACT_PARTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^[ \t]*THE\s+CENTRAL\s+GOODS\s+AND\s+SERVICES\s+TAX\s+ACT", re.M), "CGST Act"),
    (re.compile(r"^[ \t]*THE\s+CENTRAL\s+GOODS\s+AND\s+SERVICES\s+TAX\s+RULES", re.M), "CGST Rules"),
    (re.compile(r"^[ \t]*THE\s+INTEGRATED\s+GOODS\s+AND\s+SERVICES\s+TAX\s+ACT", re.M), "IGST Act"),
    (re.compile(r"^[ \t]*THE\s+INTEGRATED\s+GOODS\s+AND\s+SERVICES\s+TAX\s+RULES", re.M), "IGST Rules"),
    (re.compile(r"^[ \t]*THE\s+UNION\s+TERRITORY\s+GOODS\s+AND\s+SERVICES\s+TAX\s+ACT", re.M), "UTGST Act"),
    (re.compile(r"^[ \t]*The\s+Goods\s+and\s+Services\s+Tax\s+\(Compensation\s+To\s+States\)\s+Act", re.M), "Compensation Act"),
    (re.compile(r"^[ \t]*THE\s+GOODS\s+AND\s+SERVICES\s+TAX\s+\(COMPENSATION\s+TO\s+STATES\)\s+ACT", re.M), "Compensation Act"),
]


def _strip_markers(text: str) -> str:
    """Remove layout sentinels, keeping the heading text itself."""
    return _MARKER.sub("", text)


def _norm_for_hash(text: str) -> str:
    """Normalize for cross-doc dedup: the same legal text quoted in different docs
    (with varying whitespace / casing) hashes identically, so the repeat is dropped."""
    return re.sub(r"\s+", " ", text).strip().lower()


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
        # markdown case-law path: paragraph-pack (deterministic, no chunk-time embed)
        # instead of per-sentence semantic_split. Set per-document in _segments.
        self.case_markdown = bool(s.p("chunking", "case_markdown", default=True))
        # Reference (case-law) index slimming: keep only the headnote (self-contained
        # catchline + holding summary) plus the listed sections (default HELD = the
        # ratio). Drops FACTS / CASE REVIEW / CASES REFERRED TO / ORDER from the index
        # -> ~2-3 chunks/case instead of ~13. Cuts index size + brute-force search ~5x.
        # The full text is still kept as parent text for /document + /section display.
        self.cases_summary_only = bool(s.p("chunking", "cases_summary_only", default=False))
        keep = s.p("chunking", "cases_keep_headings", default=["HELD"]) or []
        self.cases_keep_heads = {h.upper() for h in keep}
        self._md_doc = False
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
        self._md_doc = False
        legal = [(m.start(), f"Section {m.group(1)}") for m in _SECTION.finditer(clean)]
        legal += [(m.start(), f"Rule {m.group(1)}") for m in _RULE.finditer(clean)]
        legal.sort()

        if len(legal) >= _MIN_STATUTE_ANCHORS:
            return self._statute_segments(clean, legal)

        layout = [(m.start(), m.group(2).strip()) for m in _LHEAD.finditer(text)]
        if len(layout) >= 2:
            return self._layout_segments(text, layout)

        # markdown case-law: split on ATX headings, paragraph-pack each (no chunk-time
        # embed). Triggered only by real markdown structure, so statute/circulars are
        # untouched.
        if self.case_markdown and len(_MDHEAD.findall(clean)) >= _MIN_MD_HEADS:
            self._md_doc = True
            return self._markdown_segments(clean)

        # no structure at all: one block. A headingless markdown/case doc still
        # paragraph-packs deterministically (no chunk-time embed); only when
        # case_markdown is off does this fall to the semantic/window split.
        body = clean.strip()
        if body and self.case_markdown:
            self._md_doc = True
        return [("", body, "")] if body else []

    def _markdown_segments(self, clean: str):
        """Split a markdown doc at ATX headings into (header, body, "") units. The
        preamble before the first heading (the case headnote) is kept as its own
        unit. Bodies are paragraph-packed by _maybe_subsplit, not semantic-split."""
        heads = [(m.start(), m.group(2).strip()[:80]) for m in _MDHEAD.finditer(clean)]
        out: list[tuple[str, str, str]] = []
        pre = clean[: heads[0][0]].strip()
        if pre:
            out.append(("", pre, ""))                 # headnote — always kept
        for i, (pos, header) in enumerate(heads):
            end = heads[i + 1][0] if i + 1 < len(heads) else len(clean)
            body = clean[pos:end].strip()
            if not body:
                continue
            # summary-only: index headnote + whitelisted sections (e.g. HELD); skip the
            # rest. Match on the heading's leading word so "HELD", "## HELD" variants and
            # "HELD (contd.)" all hit. Headnote (no header) already appended above.
            if self.cases_summary_only:
                lead = header.lstrip("# ").strip().upper().split()[:1]
                if not lead or lead[0] not in self.cases_keep_heads:
                    continue
            out.append((header, body, ""))
        return out

    def _paragraph_split(self, body: str, budget: int) -> Iterable[str]:
        """Pack blank-line-separated paragraphs up to `budget` (deterministic, no
        embedding). An over-budget paragraph is sentence-windowed. This is the
        markdown/case path's stand-in for semantic_split."""
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf: list[str] = []
        for p in paras:
            if buf and count_tokens(" ".join(buf + [p])) > budget:
                yield "\n\n".join(buf)
                buf = []
            buf.append(p)
        if buf:
            yield "\n\n".join(buf)

    def _statute_segments(self, clean: str, anchors: list[tuple[int, str]]):
        chapters = [(m.start(), f"Chapter {m.group(1).upper()}") for m in _CHAPTER.finditer(clean)]
        # Act-part labels: prefix each chapter with its Act ('IGST Act > Chapter V') so
        # same-numbered provisions of different Acts stay distinct downstream (breadcrumb,
        # graph key, reranker boost). No-op for single-Act docs (no part titles found).
        parts = sorted(
            (m.start(), label) for pat, label in _ACT_PARTS for m in pat.finditer(clean)
        )
        if parts:
            chapters = [(cpos, f"{self._chapter_for(cpos, parts) or ''} > {clabel}".lstrip(" >"))
                        for cpos, clabel in chapters]
        raw: list[tuple[int, str, str]] = []
        for i, (pos, header) in enumerate(anchors):
            end = anchors[i + 1][0] if i + 1 < len(anchors) else len(clean)
            raw.append((pos, header, clean[pos:end].strip()))
        # A table of contents lists every "Section N <title>" back-to-back, yielding
        # short heading-only stubs that duplicate (and outrank) the real bodies. For
        # each label keep only the longest segment — the actual body — drop the stub.
        # Keyed by (ACT PART, header), NOT header alone: in the multi-Act compendium
        # 'Section 12' exists in both the CGST and IGST Acts, and a bare-header key let
        # the longer Act's body silently DELETE the other Act's provision (how CGST §7
        # vanished while the Compensation Act's §7 survived).
        best: dict[tuple[str, str], tuple[int, str]] = {}
        for pos, header, body in raw:
            key = (self._chapter_for(pos, parts) if parts else "", header)
            if key not in best or len(body) > len(best[key][1]):
                best[key] = (pos, body)
        ordered = sorted(best.items(), key=lambda kv: kv[1][0])
        return [(h, body, self._chapter_for(pos, chapters)) for (_a, h), (pos, body) in ordered]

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
            # statute body: keep each sub-section whole when it fits the budget (its
            # chapeau "...only if—" and conditions travel together); break only an
            # over-budget sub-section, and then at clause/proviso boundaries.
            pieces = list(self._statute_subsplit(body, budget)) or [body]
        elif self._md_doc:
            # markdown case-law: deterministic paragraph packing (no chunk-time embed)
            pieces = list(self._paragraph_split(body, budget)) or [body]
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

    def _statute_subsplit(self, body: str, budget: int) -> Iterable[str]:
        """Split an over-budget statute body sub-section-first. A sub-section that
        fits the budget stays whole — chapeau and clauses together, which is what
        keeps the conditions readable. Only a sub-section that itself exceeds the
        budget is broken further, at clause/proviso boundaries."""
        subs = [m.start() for m in _SUBSEC.finditer(body)]
        bounds = subs if (subs and subs[0] == 0) else ([0] + subs if subs else [0])
        for i, start in enumerate(bounds):
            end = bounds[i + 1] if i + 1 < len(bounds) else len(body)
            seg = body[start:end].strip()
            if not seg:
                continue
            if count_tokens(seg) <= budget:
                yield seg
            else:
                yield from self._clause_level(seg, budget)

    def _clause_level(self, seg: str, budget: int) -> Iterable[str]:
        """Break one over-budget sub-section at clause '(a)/(b)' and proviso
        ('Provided that') boundaries, keeping the leading chapeau attached to each
        clause so a bare '(b) such tax has been paid' keeps its 'only if—' framing.
        Tiny stranded fragments merge into their predecessor."""
        cuts = sorted(
            [m.start() for m in _CLAUSE.finditer(seg)]
            + [m.start() for m in _PROVISO.finditer(seg)]
        )
        cuts = [c for c in cuts if c > 0]
        if not cuts:
            yield from self._window(seg, budget)
            return
        lead = seg[: cuts[0]].strip()
        # A SHORT lead is a framing chapeau, carried onto each clause so a bare
        # "(b) such tax has been paid" keeps its "only if—" framing. A LONG lead is
        # substantive text — e.g. the §17(5) opening "input tax credit shall not be
        # available in respect of the following ... (a) motor vehicles ..." whose
        # "(a)" the cut regex misses (it is bracketed "14[(a)") — and MUST be emitted
        # as its own piece(s), never dropped: dropping silently loses provisions.
        chapeau = lead if (0 < count_tokens(lead) <= max(self.min_piece_tokens, budget // 4)) else ""
        lead_pieces: list[str] = []
        if lead and not chapeau:
            lead_pieces = [lead] if count_tokens(lead) <= budget else list(self._window(lead, budget))
        raw: list[str] = []
        for i, start in enumerate(cuts):
            end = cuts[i + 1] if i + 1 < len(cuts) else len(seg)
            piece = seg[start:end].strip()
            if piece:
                raw.append(piece)
        # merge a too-small fragment into its neighbour so a single condition/proviso
        # is never stranded alone in its own chunk
        merged: list[str] = []
        for piece in raw:
            if merged and count_tokens(piece) < self.min_piece_tokens:
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        # emit the substantive lead first (kept in document order), then the clauses
        yield from lead_pieces
        for piece in merged:
            if chapeau and not piece.startswith(chapeau):
                unit = f"{chapeau} {piece}"
                # if the chapeau pushed it over budget, drop it (downstream windowing
                # would otherwise just split the chapeau back off)
                yield unit if count_tokens(unit) <= budget else piece
            else:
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
                # drop junk fragments (a stray "(a)", a page number, an OCR speck):
                # too small to be a real provision, they only dilute retrieval.
                if count_tokens(piece) < 3:
                    continue
                text_unit = piece
                if self.inject_parent and crumb and not piece.startswith(crumb):
                    text_unit = f"[{crumb}] {piece}"
                norm = _norm_for_hash(piece)
                chunks.append(
                    Chunk(
                        chunk_id=Chunk.make_id(meta.doc_id, idx),
                        doc_id=meta.doc_id,
                        text=text_unit,
                        parent_text=parent if parent != piece else None,
                        chunk_index=idx,
                        parent_section_path=full_path or None,
                        cross_refs=_find_cross_refs(piece),
                        content_hash=content_hash(norm) if norm else None,
                        meta=meta,
                    )
                )
                idx += 1
        return chunks


def split_document(text: str, meta: DocMeta) -> list[Chunk]:
    return LegalSplitter().split(text, meta)
