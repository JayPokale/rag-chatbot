"""Offline tests for the shared server-side chat store (/chats endpoints).

Cross-device model: GET returns {chats, deleted}; PUT merges by id; DELETE leaves a
tombstone so other devices' stale copies can't resurrect a deleted chat — only a copy
touched AFTER the delete (updatedAt > tombstone, i.e. an Undo) comes back.
"""
import json
import time

import pytest


@pytest.fixture()
def main(tmp_path, monkeypatch):
    from gst_rag.api import main as m
    monkeypatch.setattr(m, "_CHATS_PATH", tmp_path / "chats.json")
    return m


def _chat(m, cid, turns, title="t", created=1, updated=0):
    return m.ChatIn(id=cid, title=title, turns=turns, createdAt=created, updatedAt=updated)


def _ids(main):
    return [c["id"] for c in main.chats_list()["chats"]]


def test_put_stores_and_skips_empty_shells(main):
    main.chats_put([
        _chat(main, "a", [{"kind": "user", "text": "hi"}], created=2),
        _chat(main, "empty", [], title="New chat", created=3),
    ])
    assert _ids(main) == ["a"], "turn-less chats must not be stored"


def test_put_merges_by_id_no_duplicates(main):
    main.chats_put([_chat(main, "a", [{"kind": "user", "text": "hi"}])])
    main.chats_put([_chat(main, "a", [{"kind": "user", "text": "hi"},
                                      {"kind": "bot", "answer": {"text": "yo"}}],
                          title="renamed")])
    out = main.chats_list()["chats"]
    assert len(out) == 1
    assert out[0]["title"] == "renamed"
    assert len(out[0]["turns"]) == 2


def test_put_never_deletes_other_chats(main):
    """Two devices PUT disjoint sets concurrently -> both survive (merge, not replace)."""
    main.chats_put([_chat(main, "device1", [{"kind": "user", "text": "q1"}])])
    main.chats_put([_chat(main, "device2", [{"kind": "user", "text": "q2"}])])
    assert set(_ids(main)) == {"device1", "device2"}


def test_list_sorted_newest_first(main):
    main.chats_put([
        _chat(main, "old", [{"kind": "user", "text": "x"}], created=1),
        _chat(main, "new", [{"kind": "user", "text": "y"}], created=9),
    ])
    assert _ids(main) == ["new", "old"]


def test_delete_removes_and_tombstones(main):
    main.chats_put([
        _chat(main, "keep", [{"kind": "user", "text": "x"}]),
        _chat(main, "drop", [{"kind": "user", "text": "y"}]),
    ])
    assert main.chats_delete("drop")["removed"] is True
    out = main.chats_list()
    assert [c["id"] for c in out["chats"]] == ["keep"]
    assert "drop" in out["deleted"], "clients need the tombstone to drop local copies"


def test_stale_copy_cannot_resurrect_deleted_chat(main):
    """Device B re-PUTs its stale copy after device A deleted the chat -> stays dead."""
    main.chats_put([_chat(main, "z", [{"kind": "user", "text": "x"}], updated=5)])
    main.chats_delete("z")
    main.chats_put([_chat(main, "z", [{"kind": "user", "text": "x"}], updated=5)])
    assert _ids(main) == []


def test_undo_after_delete_resurrects(main):
    """A copy touched AFTER the delete (Undo bumps updatedAt) beats the tombstone."""
    main.chats_put([_chat(main, "z", [{"kind": "user", "text": "x"}], updated=5)])
    main.chats_delete("z")
    fresh = int(time.time() * 1000) + 60_000
    main.chats_put([_chat(main, "z", [{"kind": "user", "text": "x"}], updated=fresh)])
    out = main.chats_list()
    assert _ids(main) == ["z"]
    assert "z" not in out["deleted"], "resurrection must clear the tombstone"


def test_legacy_list_file_still_loads(main, tmp_path):
    """First-deploy files were a bare chat list — must load, not wipe."""
    (tmp_path / "chats.json").write_text(json.dumps(
        [{"id": "old1", "title": "t", "turns": [{"kind": "user", "text": "x"}],
          "createdAt": 1}]))
    assert _ids(main) == ["old1"]


def test_corrupt_store_starts_empty(main, tmp_path):
    (tmp_path / "chats.json").write_text("{not json")
    assert main.chats_list() == {"chats": [], "deleted": {}}


def test_chats_behind_auth_gate(main):
    assert "/chats" in main._API_PREFIXES, "/chats must 401 when unauthenticated"
