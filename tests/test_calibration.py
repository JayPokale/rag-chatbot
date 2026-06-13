from gst_rag.retrieval import calibration


def test_identity_when_off(monkeypatch):
    monkeypatch.setattr(calibration, "enabled", lambda: False)
    assert calibration.calibrate(3.7) == 3.7


def test_monotonic_and_bounded(monkeypatch):
    monkeypatch.setattr(calibration, "enabled", lambda: True)
    lo = calibration.calibrate(-5.0)
    mid = calibration.calibrate(0.0)
    hi = calibration.calibrate(5.0)
    assert 0.0 <= lo < mid < hi <= 1.0
