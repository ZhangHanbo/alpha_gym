"""SceneSpec schema: round-trip, validation, quaternions, seeded sampling."""

import numpy as np
import pytest

from alpha_gym.scenes import spec as S


def _tiny_scene() -> S.SceneSpec:
    return S.SceneSpec(
        name="t",
        robots=[S.RobotSpec(name="arm", embodiment="franka")],
        entities=[
            S.EntitySpec(
                name="cube",
                type="box",
                half_size=0.02,
                color=[1, 0, 0],
                spawn=S.SpawnSpec(xy_uniform=[[0.3, -0.1], [0.5, 0.1]], z=0.02, yaw_uniform=True),
            ),
            S.EntitySpec(
                name="goal",
                type="site",
                radius=0.02,
                spawn=S.SpawnSpec(xy_uniform=[[0.3, -0.1], [0.5, 0.1]], z_uniform=[0.15, 0.35]),
            ),
        ],
        cameras=[S.SceneCameraSpec(name="cam")],
        task=S.TaskBinding(
            success=S.SuccessBinding(name="cube_lifted_to_target", extras={"lift_threshold_m": 0.1}),
            projection={
                "cube_pose": S.ProjectionBinding(entity="cube", attr="pos"),
                "target_xy": S.ProjectionBinding(entity="goal", attr="pos.xy"),
                "object_to_target_dist": S.ProjectionBinding(distance=["cube", "goal"]),
            },
        ),
    )


def test_yaml_round_trip(tmp_path):
    scene = _tiny_scene()
    p = scene.save(tmp_path / "t.yaml")
    loaded = S.SceneSpec.load(p)
    assert loaded.name == "t"
    assert [e.name for e in loaded.entities] == ["cube", "goal"]
    assert loaded.entity("cube").spawn.yaw_uniform is True
    assert loaded.task.success.extras["lift_threshold_m"] == 0.1
    assert loaded.task.projection["object_to_target_dist"].distance == ["cube", "goal"]


def test_library_scenes_load():
    for name in S.list_library_scenes():
        scene = S.SceneSpec.from_library(name)
        assert scene.name == name


def test_unknown_library_scene_lists_available():
    with pytest.raises(FileNotFoundError, match="available"):
        S.SceneSpec.from_library("no_such_scene")


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        S.SceneSpec(
            name="d", entities=[S.EntitySpec(name="x", type="box"), S.EntitySpec(name="x", type="sphere")]
        )


def test_projection_unknown_entity_rejected():
    with pytest.raises(ValueError, match="unknown"):
        S.SceneSpec(
            name="p",
            entities=[S.EntitySpec(name="a", type="box")],
            task=S.TaskBinding(projection={"k": S.ProjectionBinding(entity="ghost", attr="pos")}),
        )


def test_binding_form_exclusivity():
    with pytest.raises(ValueError, match="exactly one form"):
        S.ProjectionBinding(entity="a", attr="pos", distance=["a", "b"])
    with pytest.raises(ValueError, match="not in"):
        S.ProjectionBinding(entity="a", attr="velocity")


def test_quat_conversions():
    wxyz = np.array([0.5, 0.5, 0.5, 0.5])
    xyzw = S.quat_wxyz_to_xyzw(wxyz)
    np.testing.assert_allclose(xyzw, [0.5, 0.5, 0.5, 0.5][1:] + [0.5])
    np.testing.assert_allclose(S.quat_xyzw_to_wxyz(xyzw), wxyz)
    # yaw quat: 90° about z
    q = S.yaw_to_quat_wxyz(np.pi / 2)
    np.testing.assert_allclose(q, [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)], atol=1e-12)
    assert S.quat_geodesic_angle_wxyz([1, 0, 0, 0], q) == pytest.approx(np.pi / 2)
    assert S.quat_geodesic_angle_wxyz(q, q) == pytest.approx(0.0, abs=1e-9)


def test_sampling_seeded_and_in_bounds():
    scene = _tiny_scene()
    a = S.sample_spawns(scene, np.random.default_rng(7))
    b = S.sample_spawns(scene, np.random.default_rng(7))
    c = S.sample_spawns(scene, np.random.default_rng(8))
    np.testing.assert_allclose(a["cube"]["pose"], b["cube"]["pose"])  # same seed
    assert not np.allclose(a["cube"]["pose"], c["cube"]["pose"])  # different seed
    x, y, z = a["cube"]["pose"][:3]
    assert 0.3 <= x <= 0.5 and -0.1 <= y <= 0.1 and z == pytest.approx(0.02)
    assert 0.15 <= a["goal"]["pose"][2] <= 0.35
    # quat normalized
    assert np.linalg.norm(a["cube"]["pose"][3:]) == pytest.approx(1.0)


def test_min_separation_respected():
    scene = S.SceneSpec(
        name="sep",
        entities=[
            S.EntitySpec(
                name=f"o{i}",
                type="box",
                half_size=0.02,
                spawn=S.SpawnSpec(xy_uniform=[[0.0, 0.0], [0.3, 0.3]], z=0.02, min_separation=0.08),
            )
            for i in range(4)
        ],
    )
    placements = S.sample_spawns(scene, np.random.default_rng(0))
    xys = [placements[f"o{i}"]["pose"][:2] for i in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.linalg.norm(xys[i] - xys[j]) >= 0.08 - 1e-9


def test_urdf_qpos_defaults_to_zeros():
    scene = S.SceneSpec(
        name="u",
        entities=[
            S.EntitySpec(
                name="cab", type="urdf", uri="partnet://1000", spawn=S.SpawnSpec(pose=list(S.IDENTITY_POSE))
            )
        ],
    )
    placements = S.sample_spawns(scene, np.random.default_rng(0))
    assert placements["cab"]["qpos"] == "zeros"
