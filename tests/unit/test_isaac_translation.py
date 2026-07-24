"""Isaac Lab translation layer (pure Python — runs WITHOUT Isaac).

The assembly layer is verify-on-Isaac-box; these tests pin the SceneSpec →
cfg-plan mapping so it can't silently drift before that verification.
"""

import pytest

from alpha_gym.scenes.interpreters.isaaclab import translate_scene
from alpha_gym.scenes.spec import SceneSpec


def _plan(scene_name):
    return translate_scene(SceneSpec.from_library(scene_name))


def test_pick_cube_plan_shape():
    plan = _plan("pick_cube")
    assets = plan["assets"]
    assert assets["ground"]["spawner"] == "GroundPlaneCfg"
    assert assets["table"]["spawner"] == "CuboidCfg" and assets["table"]["kinematic"]
    assert assets["cube"]["kind"] == "rigid_object"
    assert assets["cube"]["spawner"] == "CuboidCfg"
    assert assets["cube"]["spawner_kwargs"]["size"] == pytest.approx((0.04, 0.04, 0.04))
    assert assets["goal"]["kind"] == "visual_marker"
    assert assets["goal"]["collision"] is False
    assert assets["arm"]["kind"] == "articulation_robot"
    assert assets["arm"]["spawner"] == "UrdfFileCfg"  # URDF→USD converter path
    assert "base_camera" in plan["sensors"]


def test_partnet_scene_plan_uses_urdf_articulation():
    plan = _plan("cabinet_door")
    cab = plan["assets"]["cabinet"]
    assert cab["kind"] == "articulation"
    assert cab["spawner"] == "UrdfFileCfg"
    assert cab["spawner_kwargs"]["fix_base"] is True
    assert cab["spawner_kwargs"]["scale"] == pytest.approx(0.35)


def test_every_library_scene_translates():
    from alpha_gym.scenes.spec import list_library_scenes

    for name in list_library_scenes():
        plan = translate_scene(SceneSpec.from_library(name))
        assert plan["assets"], name
        # every entity + robot appears in the plan
        spec = SceneSpec.from_library(name)
        for e in spec.entities:
            assert e.name in plan["assets"], (name, e.name)
        for r in spec.robots:
            assert r.name in plan["assets"], (name, r.name)


def test_assembly_requires_isaac():
    pytest.importorskip("isaaclab", reason="assembly is verify-on-Isaac-box")
