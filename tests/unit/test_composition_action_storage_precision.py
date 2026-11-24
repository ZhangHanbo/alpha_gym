import numpy as np

from alpha_gym.benchmarks.causal_dual_franka_composition.validate import action_chunks_match_storage


def test_storage_audit_accepts_exact_declared_rounding_but_rejects_one_ulp_corruption():
    reference = np.asarray([[3.00056767222, -2.9542543333333, 40.0, 0.0799999999]], dtype=np.float64)
    stored = reference.astype(np.float32)
    assert action_chunks_match_storage(stored, reference)
    for index in range(stored.shape[1]):
        changed = stored.copy()
        changed[0, index] = np.nextafter(changed[0, index], np.float32(np.inf))
        assert not action_chunks_match_storage(changed, reference)
