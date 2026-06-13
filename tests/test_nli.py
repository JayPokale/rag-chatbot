"""Offline tests for TASK-4: NLI warm-load + _resolve_model_id + batched predict."""
import pytest
from unittest.mock import patch, MagicMock


def test_nli_verify_model_absent():
    from gst_rag.llm import nli
    with patch.object(nli, "_model", return_value=None):
        result = nli.nli_verify("Some answer text about GST.", "Some context.")
    assert result["method"] == "skipped-no-nli"
    assert result["ok"] is True
    assert result["unsupported"] == []


def test_warm_no_raise():
    from gst_rag.llm import nli
    with patch.object(nli, "_model", return_value=None):
        ok = nli.warm()
    assert ok is False  # model absent -> False, no raise


def test_resolve_model_id_precedence():
    from gst_rag.llm import nli
    custom = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

    # 1. verifier.nli_model set -> returned directly
    mock_cfg = MagicMock()
    mock_cfg.p.return_value = custom
    with patch("gst_rag.llm.nli.get_settings", return_value=mock_cfg):
        result = nli._resolve_model_id()
    assert result == custom

    # 2. verifier.nli_model empty -> falls through to default
    mock_cfg2 = MagicMock()
    mock_cfg2.p.return_value = ""
    with patch("gst_rag.llm.nli.get_settings", return_value=mock_cfg2), \
         patch("builtins.open", side_effect=FileNotFoundError):
        result2 = nli._resolve_model_id()
    assert "DeBERTa" in result2  # the hard-coded default


def test_batched_path_model_absent():
    from gst_rag.llm import nli
    with patch.object(nli, "_model", return_value=None):
        result = nli.nli_verify(
            "ITC is available under section 16 of CGST Act.",
            "Section 16 of the CGST Act provides for input tax credit."
        )
    assert result["method"] == "skipped-no-nli"
    assert result["ok"] is True
