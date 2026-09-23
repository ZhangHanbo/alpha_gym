"""Only the task planner is retained as a source-tree dependency."""

from pathlib import Path

import pytest


def test_pddlstream_checkout_when_present():
    root = Path(__file__).resolve().parents[2] / "third_party" / "pddlstream"
    if not root.exists():
        pytest.skip("optional T08 planner checkout not installed")
    assert (root / "pddlstream").is_dir()
    assert (root / "downward").is_dir()
