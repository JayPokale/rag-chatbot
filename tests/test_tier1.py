"""Tier-1 answer quality: context trim + citation faithfulness + answer-first prompt.

- _select_context_hits drops the low-relevance tail and caps block count (less
  "unnecessary information"), keeping definitions + the top hit.
- resolve_citations prunes a cited source that barely overlaps the answer and no longer
  dumps three uncited sources ("wrong things referred").
"""
from gst_rag.citations.resolver import _shared_terms, resolve_citations
from gst_rag.llm.prompts import ANSWER_TEMPLATE, SYSTEM_GROUNDED
from gst_rag.pipeline import _select_context_hits
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit


def _hit(score: float, i: int, source: str = "rerank", text: str = "x") -> RetrievalHit:
    meta = DocMeta(doc_id="d", document_type=DocType.act, title="t")
    chunk = Chunk(chunk_id=f"c{i}", doc_id="d", text=text, meta=meta)
    return RetrievalHit(chunk=chunk, score=score, source=source)


class _FakeS:
    def __init__(self, mb=3, mr=0.5):
        self.mb, self.mr = mb, mr

    def p(self, *keys, default=None):
        if keys == ("generation", "context_max_blocks"):
            return self.mb
        if keys == ("generation", "context_min_rel"):
            return self.mr
        return default


# --- context selection ---

def test_relevance_floor_drops_weak_tail(monkeypatch):
    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeS(mb=5, mr=0.5))
    hits = [_hit(1.0, 1), _hit(0.6, 2), _hit(0.4, 3), _hit(0.2, 4)]   # floor = 0.5
    out = _select_context_hits(hits)
    assert [h.chunk.chunk_id for h in out] == ["c1", "c2"]            # 0.4, 0.2 dropped


def test_max_blocks_cap(monkeypatch):
    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeS(mb=3, mr=0.0))
    hits = [_hit(1.0, i) for i in range(6)]
    assert len(_select_context_hits(hits)) == 3


def test_definitions_always_kept_and_top_always_kept(monkeypatch):
    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeS(mb=3, mr=0.5))
    # the §2 definition scores low but must survive; the single top hit is always kept
    hits = [_hit(0.9, 1), _hit(0.05, 2, source="definition")]
    out = _select_context_hits(hits)
    ids = [h.chunk.chunk_id for h in out]
    assert "c1" in ids and "c2" in ids


# --- whole-section guarantee (generation.full_named_sections) ---

class _QANamed:
    sections = ["43A"]
    rules: list = []


def test_full_named_sections_appended_after_trim(monkeypatch):
    """Named-provision chunks the trim dropped are appended in document order with
    an inherited score floor — the §43A(2) 3-month rule must ride along."""
    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeS(mb=3, mr=0.0))
    extras = [_hit(0.0, 10), _hit(0.0, 11)]
    monkeypatch.setattr("gst_rag.pipeline._full_named_hits", lambda qa, have: extras)
    hits = [_hit(1.0, 0), _hit(0.9, 1), _hit(0.8, 2), _hit(0.7, 3)]
    out = _select_context_hits(hits, qa=_QANamed())
    ids = [h.chunk.chunk_id for h in out]
    assert ids == ["c0", "c1", "c2", "c10", "c11"]      # trim to 3, then the section
    assert all(h.score == 0.8 for h in out[3:])          # zero scores inherit kept floor


def test_full_named_sections_respects_total_cap(monkeypatch):
    class _CapS(_FakeS):
        def p(self, *keys, default=None):
            if keys == ("generation", "full_section_max_blocks"):
                return 4
            return super().p(*keys, default=default)

    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _CapS(mb=3, mr=0.0))
    monkeypatch.setattr("gst_rag.pipeline._full_named_hits",
                        lambda qa, have: [_hit(0.0, i) for i in range(10, 20)])
    hits = [_hit(1.0, 0), _hit(0.9, 1), _hit(0.8, 2)]
    out = _select_context_hits(hits, qa=_QANamed())
    assert len(out) == 4                                  # 3 kept + room for exactly 1


def test_full_named_hits_orders_and_dedups(monkeypatch):
    from gst_rag.pipeline import _full_named_hits

    def _mk(i, idx):
        h = _hit(0.0, i)
        h.chunk.chunk_index = idx
        return h

    fetched = {"c2": _mk(2, 7), "c3": _mk(3, 1)}
    monkeypatch.setattr("gst_rag.retrieval.core._graph_ids_for",
                        lambda g, k, per_node=None: (["c1", "c2", "c3"], ""))
    monkeypatch.setattr("gst_rag.graph.get_graph", lambda: object())

    class _Store:
        def get_by_ids(self, ids):
            return [fetched[i] for i in ids if i in fetched]

    monkeypatch.setattr("gst_rag.vectorstore.get_store", lambda: _Store())
    out = _full_named_hits(_QANamed(), have_ids={"c1"})   # c1 already in context
    assert [h.chunk.chunk_id for h in out] == ["c3", "c2"]  # document order, c1 skipped


def test_full_named_sections_noop_without_qa(monkeypatch):
    monkeypatch.setattr("gst_rag.pipeline.get_settings", lambda: _FakeS(mb=3, mr=0.0))
    monkeypatch.setattr("gst_rag.pipeline._full_named_hits",
                        lambda qa, have: [_hit(0.0, 10)])
    hits = [_hit(1.0, 0)]
    assert len(_select_context_hits(hits, qa=None)) == 1  # guarantee gated on qa


# --- citation faithfulness ---

def test_shared_terms_counts_overlap():
    assert _shared_terms("input tax credit conditions", "input credit conditions zzzz") == 3
    assert _shared_terms("input tax credit", "zebra mango helicopter") == 0


def test_prune_drops_unrelated_citation(monkeypatch):
    monkeypatch.setattr("gst_rag.citations.resolver.get_settings",
                        lambda: _Cfg(prune=True, min_shared=3))
    ans = "Input tax credit is available under section [1] when conditions are met [2]."
    hits = [
        _hit(0.9, 1, text="Input tax credit available under section subject to conditions"),
        _hit(0.5, 2, text="qwerty asdfgh zxcvbn poiuyt"),   # shares nothing with the answer
    ]
    cites = resolve_citations(ans, hits)
    assert [c.marker for c in cites] == ["[1]"]              # [2] pruned as unsupported


def test_prune_never_empties(monkeypatch):
    monkeypatch.setattr("gst_rag.citations.resolver.get_settings",
                        lambda: _Cfg(prune=True, min_shared=3))
    ans = "This grounded answer mentions several relevant provisions and conditions clearly [1] and also [2]."
    hits = [_hit(0.9, 1, text="aaaa bbbb cccc"), _hit(0.5, 2, text="dddd eeee ffff")]
    cites = resolve_citations(ans, hits)
    assert len(cites) == 1                                   # both unsupported -> keep best, not zero


def test_no_marker_fallback_requires_overlap(monkeypatch):
    monkeypatch.setattr("gst_rag.citations.resolver.get_settings",
                        lambda: _Cfg(prune=True, min_shared=3))
    ans = "GST is a destination-based consumption tax."      # no [n] markers
    # unrelated top hit -> NO citation attached (was the "what is GST → DRC-03" bug)
    hits = [_hit(0.9, i, text="some text") for i in range(3)]
    assert resolve_citations(ans, hits) == []
    # related top hit (shares >= min_shared 4-letter content words) -> single source kept
    rel = [_hit(0.9, 0, text="the destination-based consumption tax on supply")]
    assert len(resolve_citations(ans, rel)) == 1


# --- prompt is answer-first + citation-disciplined ---

def test_prompt_answer_first_and_cite_only_used():
    s = " ".join(SYSTEM_GROUNDED.lower().split())            # collapse line wraps
    assert "lead with" in s                                  # answer-first
    assert "cite only the blocks you actually relied on" in s  # no dumping unused sources
    assert "do not pad" in s or "never write an essay" in s  # anti-verbosity
    assert "concise" in ANSWER_TEMPLATE.lower()


class _Cfg:
    """Settings stand-in for the citation-pruning knobs."""
    def __init__(self, prune: bool, min_shared: int):
        self._prune, self._min = prune, min_shared

    def p(self, *keys, default=None):
        if keys == ("generation", "prune_citations"):
            return self._prune
        if keys == ("generation", "citation_min_shared"):
            return self._min
        return default
