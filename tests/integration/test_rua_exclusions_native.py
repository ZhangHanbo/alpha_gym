"""Verify the denied draw in the pinned simulator before using the disjoint training seed."""

import os

import pytest

from alpha_gym.data_engine.tasks import qualification
from alpha_gym.data_engine.tasks.manifest import _record

pytestmark = pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_LIBERO_PRO") != "1" or not os.getenv("ALPHA_GYM_LIBERO_CLASSIC_ROOT"),
    reason="Requires the Pro runtime and both pinned sets of layouts",
)


def test_exclusion_must_reproduce_and_replacement_must_pass_independently(monkeypatch):
    row = _record("libero_pro/libero_10_object/9@language", 4, "train")
    check = qualification._physical(row, None)
    assert check["safe"] and check["cross_edition_checked"] and check["noop_verified"]
    assert check["excluded_reset"] == row["excluded_reset"]
    assert check["fingerprint"] != check["excluded_reset"]["fingerprint"]

    original = qualification.audit_reset

    def no_hit(*a):
        return dict(original(*a), safe=True)

    monkeypatch.setattr(qualification, "audit_reset", no_hit)
    with pytest.raises(ValueError, match="did not reproduce"):
        qualification._physical(row, None)
