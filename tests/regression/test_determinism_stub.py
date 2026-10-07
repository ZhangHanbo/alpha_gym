"""Determinism golden-trace check.

This is the canonical "sim version drift" guard called out in the plan
(survey: "physics engine update = potential benchmark invalidation"). For
M6 we exercise it on a synthetic deterministic generator so the test
infrastructure works without a sim install. M7 swaps in a real ManiSkill
PickCube trace; the test stays green if SAPIEN doesn't change.

The reference hash lives at
``tests/regression/golden/synthetic_v0.json`` — committed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

GOLDEN = Path(__file__).parent / "golden" / "synthetic_v0.json"


def _deterministic_trace(seed: int = 0, T: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, 7)).astype(np.float32)


def _hash_trace(trace: np.ndarray) -> str:
    return hashlib.sha256(trace.tobytes()).hexdigest()


def test_determinism_against_golden():
    if not GOLDEN.exists():
        # First run — write the golden file. (Authoring path.)
        trace = _deterministic_trace()
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(
            json.dumps(
                {
                    "sha256": _hash_trace(trace),
                    "shape": list(trace.shape),
                    "seed": 0,
                    "rng_kind": "numpy.default_rng",
                },
                indent=2,
            )
        )
    expected = json.loads(GOLDEN.read_text())
    actual = _hash_trace(_deterministic_trace())
    assert actual == expected["sha256"], (
        f"determinism regression: rng signature drifted "
        f"(expected {expected['sha256'][:12]}..., got {actual[:12]}...)"
    )
