"""Pin the simulator version we test against.

Records the expected ``mani_skill.__version__``. If a future user upgrades
ManiSkill, this test fails loudly so they can re-run regression goldens.
"""

import pytest


EXPECTED_MANISKILL = "3.0.0b21"   # update alongside golden traces


def test_maniskill_version_pin():
    ms = pytest.importorskip("mani_skill")
    actual = getattr(ms, "__version__", "unknown")
    if actual != EXPECTED_MANISKILL:
        pytest.fail(
            f"mani_skill version {actual} != pinned {EXPECTED_MANISKILL}. "
            "If intentional, update the pin AND regenerate "
            "tests/regression/golden/*.json."
        )
