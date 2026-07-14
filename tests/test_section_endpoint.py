"""/section must return the ENTIRE cited provision: every passage sharing the
cited chunk's section_path, stitched in document order (tester 2026-07-14: the
viewer showed only the sub-clause the retriever cited). Long stitches skip the
LLM cleaner so its 1200-token budget can't truncate the statute."""
import pytest
from fastapi.testclient import TestClient

from gst_rag.api import main as api_main


def _doc(sections):
    return {
        "doc_id": "d1", "title": "CGST Act", "doc_type": "act",
        "source_url": None, "effective_date": None, "sections": sections,
    }


def _sec(cid, path, text, num="43A"):
    return {"section_id": cid, "section_number": num, "section_path": path,
            "heading": None, "text": text, "chunk_ids": [cid]}


@pytest.fixture()
def client(monkeypatch):
    # passthrough render (no LLM in tests) — the endpoint's stitching is what's under test
    monkeypatch.setattr("gst_rag.llm.section_render.render_section",
                        lambda raw, hint="": {"title": hint, "text": raw, "generated": False})
    monkeypatch.delenv("APP_PASSWORD", raising=False)   # auth gate off
    return TestClient(api_main.app)


def test_section_stitches_all_parts_of_the_path(client, monkeypatch):
    secs = [
        _sec("c1", "Section 43A", "(1) first clause"),
        _sec("c2", "Section 43A", "(2) three months rule"),
        _sec("c3", "Section 44", "unrelated", num="44"),
        _sec("c4", "Section 43A", "(9) ninth clause"),
    ]
    monkeypatch.setattr(api_main, "_get_document", lambda doc_id: _doc(secs))
    r = client.get("/section/d1/c4")                     # cite the LAST part…
    assert r.status_code == 200
    body = r.json()["text"]
    assert "(1) first clause" in body                    # …get the WHOLE section
    assert "(2) three months rule" in body
    assert "(9) ninth clause" in body
    assert "unrelated" not in body                       # §44 stays out
    assert body.index("(1)") < body.index("(2)") < body.index("(9)")  # document order


def test_section_without_path_stays_single_passage(client, monkeypatch):
    secs = [
        _sec("c1", None, "standalone passage"),
        _sec("c2", None, "another passage"),
    ]
    monkeypatch.setattr(api_main, "_get_document", lambda doc_id: _doc(secs))
    body = client.get("/section/d1/c1").json()["text"]
    assert "standalone passage" in body
    assert "another passage" not in body                 # no path -> no stitching


def test_section_long_stitch_skips_llm_cleaner(client, monkeypatch):
    called = []
    monkeypatch.setattr("gst_rag.llm.section_render.render_section",
                        lambda raw, hint="": called.append(1) or {"title": hint, "text": raw,
                                                                  "generated": True})
    secs = [_sec(f"c{i}", "Section 17", "x" * 900, num="17") for i in range(6)]
    monkeypatch.setattr(api_main, "_get_document", lambda doc_id: _doc(secs))
    r = client.get("/section/d1/c0")
    assert r.status_code == 200
    assert not called                                    # >4000 chars -> raw passthrough
    assert r.json()["generated"] is False


def test_section_unknown_chunk_is_404(client, monkeypatch):
    monkeypatch.setattr(api_main, "_get_document",
                        lambda doc_id: _doc([_sec("c1", "Section 1", "t")]))
    assert client.get("/section/d1/nope").status_code == 404
