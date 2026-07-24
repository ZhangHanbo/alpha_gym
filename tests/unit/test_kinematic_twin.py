"""KinematicTwinDriver (sim-to-sim mirroring) + TerminalKeyReader safety."""

import numpy as np
import pytest

from alpha_gym.baselines.teleop import TerminalKeyReader
from alpha_gym.baselines.teleop.kinematic_twin import KinematicTwinDriver


class _Leader:
    def __init__(self, qpos):
        self._qpos = np.asarray(qpos, dtype=np.float32)

    def get_joint_states(self):
        return [f"j{i}" for i in range(len(self._qpos))], self._qpos.tolist()


def test_mirrors_leader_qpos():
    drv = KinematicTwinDriver(leader_env=_Leader([0.1, 0.2, 0.3]))
    drv.start()
    action = drv.step({})
    drv.stop()
    np.testing.assert_allclose(action, [0.1, 0.2, 0.3], atol=1e-6)


def test_index_map_scale_and_pad():
    drv = KinematicTwinDriver(
        leader_env=_Leader([0.1, 0.2, 0.3, 0.4]),
        joint_indices=[3, 0],
        scale=2.0,
        action_dim=3,
    )
    action = drv.step({})
    np.testing.assert_allclose(action, [0.8, 0.2, 0.0], atol=1e-6)


def test_read_qpos_callable_source():
    drv = KinematicTwinDriver(read_qpos=lambda: np.array([1.0, -1.0]))
    np.testing.assert_allclose(drv.step({}), [1.0, -1.0], atol=1e-6)


def test_requires_exactly_one_source():
    with pytest.raises(ValueError, match="exactly one"):
        KinematicTwinDriver()
    with pytest.raises(ValueError, match="exactly one"):
        KinematicTwinDriver(leader_env=_Leader([0.0]), read_qpos=lambda: np.zeros(1))


def test_empty_leader_qpos_yields_none():
    drv = KinematicTwinDriver(read_qpos=lambda: np.zeros(0))
    assert drv.step({}) is None


def test_terminal_key_reader_safe_off_tty():
    # Under pytest stdin is not a TTY: enter/exit must be no-ops and
    # read_key must return None instead of touching termios.
    with TerminalKeyReader() as keys:
        assert keys.read_key(timeout=0.0) is None
