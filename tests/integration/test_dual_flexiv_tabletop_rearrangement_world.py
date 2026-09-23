from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import (  # noqa: E402
    TabletopRearrangementWorld,
)


def test_scene_loads_textures_and_drawer_actuates() -> None:
    with TabletopRearrangementWorld(gui=False) as world:
        manifest = world.scene_manifest()
        assert set(world.container_bodies) == {"open_tray", "open_bin", "drawer"}
        assert set(world.task_object_body_ids) == {"plate_0", "bowl_0", "mug_0"}
        # A clean checkout intentionally remains runnable with audited
        # primitive fallbacks.  Availability describes the optional GSO cache
        # rather than being a construction precondition.
        assert all("available" in entry for entry in manifest["assets"]["objects"])
        assert not any(name.startswith("studio_") for name in world._body_name.values())
        assert world.config.render_ground is False
        assert manifest["robot_asset"]["variant"] == "visual_lod_v1"
        assert world.p.getNumConstraints(physicsClientId=world.client) == 0

        visual_data = world.p.getVisualShapeData(
            world.model.body_id,
            physicsClientId=world.client,
        )
        expected_shapes = {
            "left_gripper_base": (2, 2),
            "left_gripper_moving_finger": (2, 2),
            "right_gripper_base": (3, 4),
            "right_gripper_moving_finger": (3, 5),
        }
        for link_name, (visual_count, collision_count) in expected_shapes.items():
            link_id = world.model.link_index[link_name]
            assert sum(int(item[1]) == link_id for item in visual_data) == visual_count
            assert (
                len(
                    world.p.getCollisionShapeData(
                        world.model.body_id,
                        link_id,
                        physicsClientId=world.client,
                    )
                )
                == collision_count
            )

        before = world.drawer_state().open_fraction
        world.command_drawer(opened=True)
        world.step_physics(720)
        after = world.drawer_state().open_fraction
        assert before < 0.05
        # The default right gripper is inside the drawer's swept volume, so a
        # raw motor command must stop on real collision.  The benchmark OPEN
        # skill first moves both tools clear and then pulls the drawer beyond
        # its 0.115 m task threshold through handle contact.
        assert after > 0.25

        frame = world.render_topdown(width=320, height=240)
        assert frame.rgb.shape == (240, 320, 3)
        assert frame.depth_m.shape == (240, 320)
        assert np.isfinite(frame.depth_m).all()
        assert float(frame.rgb.std()) > 20.0


def test_reconfigure_scene_does_not_leak_bodies() -> None:
    with TabletopRearrangementWorld(gui=False) as world:
        body_count = world.p.getNumBodies(physicsClientId=world.client)
        world.configure_scene(world.scene)
        assert world.p.getNumBodies(physicsClientId=world.client) == body_count
