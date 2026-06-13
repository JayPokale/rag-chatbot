"""Test that /trace is gated by trace.api_enabled config."""
import pytest
from unittest.mock import patch
from fastapi import HTTPException
from gst_rag.api.main import get_trace


def _patch_api_enabled(value: bool):
    """Return a context manager that overrides trace.api_enabled."""
    from gst_rag.config import get_settings
    original_p = get_settings().p

    def patched_p(section, key=None, default=None):
        if section == "trace" and key == "api_enabled":
            return value
        return original_p(section, key, default)

    return patch.object(get_settings(), "p", side_effect=patched_p)


def test_get_trace_disabled_raises_404():
    with _patch_api_enabled(False):
        with pytest.raises(HTTPException) as exc_info:
            get_trace("some-query-id")
        assert exc_info.value.status_code == 404


def test_get_trace_enabled_returns_dict():
    with _patch_api_enabled(True):
        # No trace file exists — returns an empty stages list, not an error.
        result = get_trace("nonexistent-query-id")
        assert isinstance(result, dict)
        assert "stages" in result
