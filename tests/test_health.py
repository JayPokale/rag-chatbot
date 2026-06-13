from gst_rag.health import model_status, enforce_real_models, require_real_models


def test_model_status_shape():
    st = model_status(deep=False)
    assert set(["embedder", "store_backend", "reranker", "nli"]).issubset(st)
    assert st["embedder"] in ("real", "hash")
    assert st["reranker"] == "unprobed"  # shallow probe must not load it


def test_enforce_noop_when_flag_off(monkeypatch):
    monkeypatch.delenv("REQUIRE_REAL_MODELS", raising=False)
    assert require_real_models() is False
    enforce_real_models()  # must not raise


def test_enforce_raises_when_flag_on_and_degraded(monkeypatch):
    # Only run when we know models are in fallback (offline CI / no ML deps).
    st = model_status(deep=True)
    if st.get("embedder") == "real" and st.get("reranker") == "ready" and st.get("nli") == "ready" and st.get("store_backend") != "memory":
        # All real models present — guard would not fire; skip test.
        return
    monkeypatch.setenv("REQUIRE_REAL_MODELS", "true")
    import pytest
    with pytest.raises(RuntimeError):
        enforce_real_models()
