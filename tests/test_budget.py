from gst_rag.query.budget import QueryBudget


def test_from_config_defaults():
    b = QueryBudget.from_config()
    assert b.steps_left >= 1 and b.retries_left >= 1


def test_steps_exhaust():
    b = QueryBudget(steps_left=2, retries_left=1)
    assert b.use_step() is True
    assert b.use_step() is True
    assert b.use_step() is False   # exhausted -> halt signal


def test_retries_exhaust():
    b = QueryBudget(steps_left=1, retries_left=1)
    assert b.use_retry() is True
    assert b.use_retry() is False
