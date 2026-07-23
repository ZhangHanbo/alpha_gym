"""Verify the multi-sim abstraction imports cleanly without optional deps."""

from alpha_gym.sim_adapters import (
    CameraSpec,
    Controller,
    ControllerLayout,
    EmbodimentSpec,
    SimBackend,
)


def test_abc_classes_present():
    assert SimBackend.__abstractmethods__, "SimBackend must remain abstract"
    assert Controller.__abstractmethods__, "Controller must remain abstract"


def test_embodiment_spec_minimal():
    spec = EmbodimentSpec(
        name="franka",
        urdf_path="third_party/ManiSkill/mani_skill/assets/robots/panda/panda.urdf",
        base_link="panda_link0",
        ee_link="panda_hand",
    )
    assert spec.name == "franka"
    assert spec.fingertip_links == ()
    assert spec.cameras == ()


def test_controller_layout_slices():
    layout = ControllerLayout(
        name="pd_joint_pos+gripper",
        slices={"arm": (0, 7), "gripper": (7, 8)},
        action_dim=8,
    )
    assert layout.action_dim == 8
    assert layout.slices["arm"] == (0, 7)


def test_camera_spec_defaults():
    cam = CameraSpec(name="head", width=320, height=240, fov=1.0)
    assert cam.pose is None
    assert cam.parent_link is None
