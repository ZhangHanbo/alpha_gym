from pathlib import Path

import numpy as np

from alpha_gym.simulations.embodiments import get
from alpha_gym.simulations.pybullet.flexiv import (
    EXPECTED_SOURCE_URDF_SHA256,
    EXPECTED_URDF_SHA256,
    load_model_manifest,
    resolve_r1_dual_flexiv_asset_root,
    verify_model_asset,
)


def test_hive_umi_asset_is_discovered_and_frozen_urdf_matches():
    root = resolve_r1_dual_flexiv_asset_root()
    assert root.name == "r1_dual_flexiv_umi3_lod_v1"
    assert verify_model_asset(root) == EXPECTED_URDF_SHA256
    manifest = load_model_manifest(root)
    assert manifest["asset_variant"] == "visual_lod_v1"
    assert manifest["source_urdf_sha256"] == EXPECTED_SOURCE_URDF_SHA256
    lod = manifest["visual_lod"]
    assert sum(entry["output_faces"] for entry in lod["meshes"]) <= 10_000
    assert sum(entry["source_faces"] for entry in lod["meshes"]) > 4_000_000
    assert all(entry["strategy"] == "quadric_edge_collapse" for entry in lod["meshes"])
    assert lod["geometry_lod_revision"] == 5
    assert lod["kinematics_identical_to_source"] is True
    assert lod["fingertip_adapters_embedded_in_urdf"] is True
    assert lod["fingertip_adapter_body_count"] == 0
    assert lod["fingertip_adapter_constraint_count"] == 0
    assert all(entry["watertight"] for entry in lod["fingertip_adapter_visuals"].values())
    collisions = lod["collisions"]
    assert len(collisions) == 5
    assert all(item["source_objects"] == item["output_objects"] for item in collisions)
    assert collisions[0]["strategy"] == "simplified_per_source_object_convex_hulls"
    assert all(
        item["strategy"] == "per_source_object_convex_hulls"
        for item in collisions[1:]
    )
    assert sum(item["output_faces"] for item in collisions) < 700_000
    assert sum(item["output_faces"] for item in collisions) < 0.18 * sum(
        item["source_faces"] for item in collisions
    )


def test_dual_flexiv_embodiment_declares_combined_body_and_policy_layout():
    embodiment = get("dual_flexiv_umi3")
    assert Path(embodiment.urdf_path).is_file()
    assert embodiment.base_link == "r1_rack"
    assert embodiment.controller_layout is not None
    assert embodiment.controller_layout.action_dim == 20
    assert embodiment.controller_layout.slices["right_gripper"] == (9, 10)
    assert embodiment.controller_layout.slices["left_gripper"] == (19, 20)
    assert embodiment.initial_qpos is not None
    assert embodiment.initial_qpos.shape == (16,)
    assert embodiment.qpos_limits is not None
    assert embodiment.qpos_limits.shape == (16, 2)
    assert np.all(embodiment.initial_qpos >= embodiment.qpos_limits[:, 0])
    assert np.all(embodiment.initial_qpos <= embodiment.qpos_limits[:, 1])
    assert embodiment.extras["combined_body"] is True
    assert embodiment.extras["policy_arm_order"] == ("right", "left")
    assert tuple((camera.width, camera.height) for camera in embodiment.cameras[:2]) == (
        (288, 384),
        (288, 384),
    )
    assert embodiment.extras["wrist_camera_pose_source"] == "cad_lens_geometry_v1"
    assert embodiment.extras["dynamics_validated"] is False
