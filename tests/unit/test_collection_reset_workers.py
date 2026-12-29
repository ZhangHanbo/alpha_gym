"""A reset must not inherit native resources from any earlier kitchen scene."""

import pytest

from alpha_gym.collection.execution import isolation
from alpha_gym.collection.tasks import qualification


@pytest.mark.parametrize("native", [True, False])
def test_first_probe_and_every_retry_have_an_independent_owner(tmp_path, monkeypatch, native):
    seen = []
    starts = []
    active = None
    env_id = "robocasa365" if native else "libero_classic"
    results = iter([{"error_type": "TimeoutError"}, {"status": "valid"}, {"status": "valid"}])

    def isolate(fn, *args):
        nonlocal active
        assert active is None
        starts.append(args[0]["id"])
        active = len(starts)
        try:
            return fn(*args)
        finally:
            active = None

    def probe(r, *_):
        seen.append((r["id"], active))
        return next(results)

    monkeypatch.setattr(qualification, "_probe_record", probe)
    monkeypatch.setattr(isolation, "isolated", isolate)
    for item in ["one", "two", "one"]:
        row = {"id": item, "case": {"env_id": env_id}}
        assert qualification._checkpointed(row, None, None, tmp_path) == {"status": "valid"}
    assert seen == [
        ("one", 1 if native else None),
        ("one", 2 if native else None),
        ("two", 3 if native else None),
    ]
    assert starts == (["one", "one", "two"] if native else [])
