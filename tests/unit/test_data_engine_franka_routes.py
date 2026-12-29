"""A composite grounded pick compares direct IK paths only with calibrated RGB-D."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.harness.adapters.franka import Franka


@pytest.mark.parametrize(
    "profile,planned,chosen",
    [
        ("robot_rgbd", ["edge", "middle"], "middle"),
        ("benchmark_rgb", ["edge"], "edge"),
    ],
)
def test_any_uses_public_geometry_and_preserves_the_frozen_rgb_choice(profile, planned, chosen):
    blocks = [
        dict(id=name, xy=[x, 0.40], color=color)
        for name, x, color in [
            ("edge", -0.43, "green"),
            ("middle", -0.01, "green"),
            ("other_arm", 0.36, "green"),
            ("incorrect", -0.37, "blue"),
        ]
    ]
    proposed = []
    moved = []

    def call(name, **args):
        if name == "locate":
            return dict(status="success", blocks=blocks, pads={"left": [-0.41, -0.33]})
        if name == "plan_motion":
            assert args["arm"] == "left"
            key = args["source"]["id"]
            proposed.append(key)
            # Same feasible grasp, but the edge route takes more joint travel.
            end = 0.7 if key == "edge" else 0.15
            return dict(
                status="success", plan_id=key, start=[[0.0] * 8] * 2, pick=[[0.0] * 7], place=[[end] * 7]
            )
        if name == "execute_trajectory":
            moved.append(args["plan_id"])
            return dict(status="success")
        assert name == "check_placement" and args["color"] == "green"
        return dict(status="success")

    ctx = SimpleNamespace(
        profile=profile, call=call, obs={"instruction": "Move any 1 green blocks to the left target zone."}
    )
    assert Franka(ctx).carry()["status"] == "success"
    assert proposed == planned
    assert moved == [chosen]
