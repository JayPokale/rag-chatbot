"""Distribution-integrity check (gst_rag.integrity) + version metadata (gst_rag.version).

The check is transparent and modular: verify LICENSE/NOTICE exist, warn by default, error
on opt-in, off to skip. It must NEVER disable the app, mutate state, or hide its reasoning.
"""
import pytest

from gst_rag import integrity, version


def _make(tmp_path, files):
    for f in files:
        (tmp_path / f).write_text("x")
    return tmp_path


def test_all_present(tmp_path):
    _make(tmp_path, integrity.REQUIRED_LEGAL_FILES)
    ok, missing = integrity.verify_legal_files(root=tmp_path, mode="warn")
    assert ok is True and missing == []


def test_missing_warn_keeps_running(tmp_path, caplog):
    _make(tmp_path, ["LICENSE"])                          # NOTICE absent
    ok, missing = integrity.verify_legal_files(root=tmp_path, mode="warn")
    assert ok is False and missing == ["NOTICE"]          # reported, not fatal


def test_missing_error_raises(tmp_path):
    _make(tmp_path, [])                                   # both absent
    with pytest.raises(RuntimeError, match="incomplete"):
        integrity.verify_legal_files(root=tmp_path, mode="error")


def test_off_skips(tmp_path):
    ok, missing = integrity.verify_legal_files(root=tmp_path, mode="off")
    assert ok is True and missing == []                   # off = no check even when absent


def test_env_overrides_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GST_LEGAL_CHECK", "error")
    with pytest.raises(RuntimeError):
        integrity.verify_legal_files(root=tmp_path)       # mode from env, both files absent


def test_repo_ships_legal_files():
    # the actual repo must be a complete distribution
    assert integrity.missing_legal_files() == []


def test_cli_check_ok(capsys):
    assert integrity._main(["--check"]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_check_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(integrity, "ROOT", tmp_path)
    # missing_legal_files uses integrity.ROOT default -> point it at an empty dir
    assert integrity._main(["--check"]) == 1


def test_build_info_has_author_and_version():
    info = version.build_info()
    assert info["author"] == "Jay Pokale"
    assert info["website"] == "https://jaypokale.me"
    assert info["copyright"] == "© Jay Pokale"
    assert info["version"]                                 # non-empty
    assert "build_date" in info and "git_commit" in info


def test_banner_mentions_project_and_author():
    b = version.banner()
    assert "GST RAG" in b and "Jay Pokale" in b
