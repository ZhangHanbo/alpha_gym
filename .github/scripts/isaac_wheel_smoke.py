"""Import the installed integration from outside the checkout without an engine."""

import importlib.util
import sys
from importlib.resources import files

from alpha_gym.simulations.isaac.cartesian_controller import PandaKinematics
from alpha_gym.simulations.isaac.mobile_push.contract import ACTION_DIM
from alpha_gym.simulations.isaac.mobile_push.provider import MobilePushProvider
from alpha_gym.simulations.isaac.physx_scene import PhysxScene
from alpha_gym.simulations.isaac.replay_scene import ReplayRenderer
from alpha_gym.simulations.isaac.tabletop_scene import TabletopScene

assert PhysxScene.__bases__ == (TabletopScene,)
assert ReplayRenderer.__bases__ == (TabletopScene,)
assert not issubclass(PhysxScene, ReplayRenderer)
assert callable(PandaKinematics.delta_target)
assert ACTION_DIM == 72 and callable(MobilePushProvider.step)
assert files("alpha_gym.simulations.isaac.mobile_push").joinpath("data", "stable_goal_v1.yaml").is_file()
assert "alpha_gym.benchmarks" not in sys.modules
for name in ("pybullet", "isaacsim", "omni", "pxr", "torch"):
    assert importlib.util.find_spec(name) is None, name
    assert name not in sys.modules, name
print("PASS Isaac extra: runtime/scene separation; no engine imports")
