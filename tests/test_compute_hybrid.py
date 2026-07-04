"""Hybrid calculation + legal-context questions (2026-07-04).

A question like "can I claim ITC on a car AND how much interest on ₹2L paid 45 days
late" used to short-circuit at the computation route: the deterministic engine answered
the arithmetic and silently swallowed the legal half. Now:
- PURE calc questions still short-circuit (exact, LLM-free, unchanged);
- HYBRID questions (calc cue + provision/credit/multi-ask) keep the exact computed
  figures as an authoritative [COMPUTED] context block and continue into DEEP retrieval,
  so generation covers both the law (cited) and the arithmetic (never recomputed).
"""
import gst_rag.pipeline as pl
from gst_rag.query.understanding import understand
from gst_rag.schema import Chunk, DocMeta, DocType, RetrievalHit

PURE = "How much interest do I owe on Rs 1,00,000 GST paid 30 days late?"
HYBRID = ("Can I claim input tax credit on a car bought for my business, and how much "
          "interest do I owe on Rs 2,00,000 GST paid 45 days late?")


def _fake_hit(i=0, text="Section 17(5): input tax credit shall not be available for motor vehicles."):
    meta = DocMeta(doc_id="d1", document_type=DocType.act, title="CGST Act")
    ch = Chunk(chunk_id=f"d1::chunk::{i}", doc_id="d1", text=text, meta=meta,
               parent_section_path="CGST Act > Chapter V > Section 17")
    return RetrievalHit(chunk=ch, score=0.9)


def test_hybrid_detector():
    assert pl._hybrid_computation(understand(HYBRID)) is True      # calc + credit/car ask
    assert pl._hybrid_computation(understand(PURE)) is False       # calc only


def test_pure_computation_still_short_circuits():
    a = pl.answer_query(PURE)
    assert a.route == "computation"
    assert "1,479.45" in a.text and "Section 50" in a.text


def test_strip_calc_clause():
    from gst_rag.compute.route import strip_calc_clause
    out = strip_calc_clause(HYBRID)
    assert "45 days" not in out and "2,00,000" not in out     # calc clause gone
    assert "input tax credit on a car" in out                  # legal ask intact
    # nothing to strip -> untouched
    plain = "What are the conditions under Section 16?"
    assert strip_calc_clause(plain) == plain


def test_hybrid_reaches_retrieval_with_computed_note(monkeypatch):
    captured = {}

    def fake_gen(q, hits, computed=None):
        captured["computed"] = computed
        captured["gen_q"] = q
        return "ITC on cars is blocked under Section 17(5) [1]. Interest is 4,438.36.", "ctx"

    def fake_retrieve(qa, r):
        captured["ret_q"] = qa.normalized
        return [_fake_hit()], "provision"

    monkeypatch.setattr(pl, "generate_answer", fake_gen)
    monkeypatch.setattr(pl, "_retrieve_for_route", fake_retrieve)
    monkeypatch.setattr(pl, "_crag_loop", lambda hits, qa, r, rn: (hits, False))
    monkeypatch.setattr(pl, "score_confidence", lambda hits, reranked=None: 0.9)

    a = pl.answer_query(HYBRID)
    # the exact engine result reached generation as the computed note
    assert captured["computed"] is not None
    assert "4,438.36" in captured["computed"]          # 2,00,000 × 18% × 45/365
    assert "Section 50" in captured["computed"]
    # retrieval saw ONLY the legal ask (calc clause stripped — reranker dilution fix)…
    assert "45 days" not in captured["ret_q"]
    assert "car" in captured["ret_q"].lower()
    # …while generation kept the FULL question (so the answer covers both halves)
    assert "45 days" in captured["gen_q"]
    assert a.route == "provision"
    assert a.abstained is False


def test_computed_block_appended_to_generation_context(monkeypatch):
    from gst_rag.llm import generate as gen

    seen = {}

    class _FakeLLM:
        def complete(self, prompt, **kw):
            seen["prompt"] = prompt
            return "answer [1]"

    monkeypatch.setattr(gen, "get_llm", lambda: _FakeLLM())
    text, ctx = gen.generate_answer("q", [_fake_hit()], computed="interest = 4,438.36 (Section 50)")
    assert "[COMPUTED]" in ctx and "4,438.36" in ctx
    assert "[COMPUTED]" in seen["prompt"]              # the model actually sees it
    # without a computed note the context is untouched
    _, ctx2 = gen.generate_answer("q", [_fake_hit()])
    assert "[COMPUTED]" not in ctx2
