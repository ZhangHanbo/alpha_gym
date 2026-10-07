"""Import the installed integration from outside the checkout without an engine."""

import importlib.util
import sys

from alpha_gym_isaac.cartesian_controller import PandaKinematics
from alpha_gym_isaac.physx_scene import PhysxScene
from alpha_gym_isaac.replay_scene import ReplayRenderer
from alpha_gym_isaac.tabletop_scene import TabletopScene

assert PhysxScene.__bases__ == (TabletopScene,)
assert ReplayRenderer.__bases__ == (TabletopScene,)
assert not issubclass(PhysxScene, ReplayRenderer)
assert callable(PandaKinematics.delta_target)
for name in ("alpha_gym", "pybullet", "isaacsim", "omni", "pxr", "torch"):
    assert importlib.util.find_spec(name) is None, name
    assert name not in sys.modules, name
print("PASS isolated Isaac integration wheel: runtime/scene separation; no engine imports")
