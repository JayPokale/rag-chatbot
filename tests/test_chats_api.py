"""Offline tests for the shared server-side chat store (/chats endpoints)."""
import pytest


@pytest.fixture()
def main(tmp_path, monkeypatch):
    from gst_rag.api import main as m
    monkeypatch.setattr(m, "_CHATS_PATH", tmp_path / "chats.json")
    return m


def _chat(m, cid, turns, title="t", created=1):
    return m.ChatIn(id=cid, title=title, turns=turns, createdAt=created)


def test_put_stores_and_skips_empty_shells(main):
    main.chats_put([
        _chat(main, "a", [{"kind": "user", "text": "hi"}], created=2),
        _chat(main, "empty", [], title="New chat", created=3),
    ])
    out = main.chats_list()
    assert [c["id"] for c in out] == ["a"], "turn-less chats must not be stored"


def test_put_merges_by_id_no_duplicates(main):
    main.chats_put([_chat(main, "a", [{"kind": "user", "text": "hi"}])])
    main.chats_put([_chat(main, "a", [{"kind": "user", "text": "hi"},
                                      {"kind": "bot", "answer": {"text": "yo"}}],
                          title="renamed")])
    out = main.chats_list()
    assert len(out) == 1
    assert out[0]["title"] == "renamed"
    assert len(out[0]["turns"]) == 2


def test_put_never_deletes_other_chats(main):
    """Two browsers PUT disjoint sets concurrently -> both survive (merge, not replace)."""
    main.chats_put([_chat(main, "browser1", [{"kind": "user", "text": "q1"}])])
    main.chats_put([_chat(main, "browser2", [{"kind": "user", "text": "q2"}])])
    assert {c["id"] for c in main.chats_list()} == {"browser1", "browser2"}


def test_list_sorted_newest_first(main):
    main.chats_put([
        _chat(main, "old", [{"kind": "user", "text": "x"}], created=1),
        _chat(main, "new", [{"kind": "user", "text": "y"}], created=9),
    ])
    assert [c["id"] for c in main.chats_list()] == ["new", "old"]


def test_delete_removes_one(main):
    main.chats_put([
        _chat(main, "keep", [{"kind": "user", "text": "x"}]),
        _chat(main, "drop", [{"kind": "user", "text": "y"}]),
    ])
    assert main.chats_delete("drop") == {"removed": True}
    assert main.chats_delete("drop") == {"removed": False}
    assert [c["id"] for c in main.chats_list()] == ["keep"]


def test_corrupt_store_starts_empty(main, tmp_path):
    (tmp_path / "chats.json").write_text("{not json")
    assert main.chats_list() == []


def test_chats_behind_auth_gate(main):
    assert "/chats" in main._API_PREFIXES, "/chats must 401 when unauthenticated"
