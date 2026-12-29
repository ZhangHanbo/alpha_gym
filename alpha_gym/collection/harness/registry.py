"""A tool is only callable when a public implementation is bound for this profile."""

from __future__ import annotations

import re
from dataclasses import asdict

from ..util import digest
from .contracts import PROFILES, ToolSpec

NUMERIC = ("vector_math", "transform_pose", "compose_pose", "interpolate")
GOALS = {"carry": "placed", "open": "opened", "close": "closed", "press": "activated"}
CATALOG = {
    "observation": "observe get_robot_state get_history",
    "perception": "detect segment track estimate_depth",
    "geometry": "locate estimate_geometry back_project triangulate",
    "numerical": "vector_math transform_pose compose_pose interpolate",
    "grasp": "generate_grasps select_grasp",
    "planning": "solve_ik solve_fk plan_motion check_reachability",
    "control": "move_to_pose move_to_joints set_gripper execute_trajectory native_step",
    "mobile": "move_base navigate move_torso",
    "manipulation": "pick place carry push pull press",
    "articulation": "open close turn",
    "verification": "check_grasp check_placement check_relation",
    "recovery": "reobserve retreat regrasp nudge",
    "policy": "run_policy predict_chunk",
}
INPUTS = {
    "observe": ("camera?:name",),
    "reobserve": ("camera?:name",),
    "segment": ("camera:name", "prompt:text"),
    "back_project": ("camera:name", "pixel:xy"),
    "plan_motion": ("source:estimate", "target:xy_m", "arm:name"),
    "execute_trajectory": ("plan_id:ref",),
    "set_gripper": ("grip:open|closed", "max_steps?:int"),
    "native_step": ("action:ActionSpec",),
    "move_to_pose": (
        "position:xyz_m",
        "quaternion_wxyz:unit",
        "grip?:open|closed",
        "max_steps?:int",
        "step_m?:float",
    ),
    "move_base": ("dx:m", "dy:m", "dyaw:rad"),
    "check_placement": ("target:xy_m", "color:name"),
    "vector_math": ("op:text", "a:vector", "b:vector"),
    "interpolate": ("a:vector", "b:vector", "count:int"),
    "compose_pose": ("a:matrix4", "b:matrix4"),
    "transform_pose": ("a:matrix4", "b:xyz_m"),
    "run_policy": ("max_steps:int",),
    "open": ("object?:text",),
}


def adapter_for(env_id):
    if env_id == "dual_franka":
        from .adapters.franka import TOOLS, Franka

        return Franka, TOOLS
    if env_id in ("libero_classic", "libero_pro"):
        from .adapters.libero import TOOLS, Libero

        return Libero, TOOLS
    if env_id in ("robocasa365", "behavior_1k"):
        from .adapters.mobile import KITCHEN_TOOLS, R1PRO_TOOLS, Mobile

        return Mobile, KITCHEN_TOOLS if env_id == "robocasa365" else R1PRO_TOOLS
    raise ValueError("No normal adapter")


R1PRO_PROFILES = {"r1pro_toggle": "robot_rgbd", "r1pro_stereo": "benchmark_rgb"}
TOOLSETS = ("minimal", "atomic", "skills", *R1PRO_PROFILES)


def layer(spec):
    if spec.implementation == "learned":
        return "L3"
    if spec.category in {"observation", "numerical"} or spec.name in {
        "native_step",
        "set_gripper",
        "reobserve",
    }:
        return "L1"
    return "L2"


def registry(env_id, profile, models=None, *, qualification=False, toolset="skills"):
    if toolset not in TOOLSETS:
        raise ValueError("Unknown toolset")
    if profile not in PROFILES:
        raise ValueError("Unknown sensor contract")
    if toolset in R1PRO_PROFILES and (
        env_id != "behavior_1k" or profile != R1PRO_PROFILES[toolset] or models or qualification
    ):
        raise ValueError(f"The R1Pro switch toolset requires onboard {R1PRO_PROFILES[toolset]} only")
    models = models or {}
    for model, config in models.items():
        if model not in {"segment", "policy"} or not re.fullmatch("[0-9a-f]{64}", config["sha256"]):
            raise ValueError("Expected a pinned model")
    _, adapter = adapter_for(env_id)
    names = {"observe", "get_history", "get_robot_state", "reobserve", "native_step", *NUMERIC}
    if env_id == "dual_franka" or env_id.startswith("libero"):
        names.update(adapter)
    if env_id == "robocasa365":
        names.update(adapter)
    if toolset in R1PRO_PROFILES or (
        env_id == "behavior_1k" and qualification and "segment" in models and profile == "robot_rgbd"
    ):
        names.update(adapter)
    if "segment" in models:
        names.add("segment")
    if profile == "robot_rgbd":
        names.add("back_project")
    if "policy" in models and env_id == "libero_classic":
        names.update(("run_policy", "predict_chunk"))
    inputs = dict(INPUTS)
    if env_id == "dual_franka":
        inputs.update(carry=("clauses?:instruction_clauses",))
    if env_id == "behavior_1k":
        inputs.update(move_to_pose=("position:xyz_m", "arm:left|right", "max_steps?:int"))
        if toolset in R1PRO_PROFILES:
            inputs["move_to_pose"] += ("direction?:unit_xyz",)
        if toolset == "r1pro_stereo":
            inputs["locate"] = ("reference?:bearing", "odometry?:local_xy_yaw")
    if env_id.startswith("libero"):
        if env_id == "libero_classic" and profile == "robot_rgbd":
            inputs["open"] = ("object?:text", "pull_m?:m")
        inputs.update(
            locate=("query:text", "use_segment?:bool", "surface_m?:m"),
            carry=("object?:text", "target?:text", "use_segment?:bool"),
        )
    if env_id == "libero_classic" and profile == "robot_rgbd":
        inputs["carry"] += ("rim_yaw?:rad", "wrist_pitch?:rad", "rim_radius_m?:m")
    elif env_id == "libero_classic" and profile == "benchmark_rgb":
        # The serving routine retries a missed rim using a wider pinch.
        inputs["carry"] += ("rim_radius_m?:m",)
    if env_id == "robocasa365":
        inputs.update(
            locate=("utensil?:bool", "query?:text"),
            carry=("object?:text", "target?:text"),
            move_to_pose=(
                "position:xyz_m",
                "yaw:rad",
                "pitch:rad",
                "roll?:rad",
                "closed:bool",
                "steps:int",
                "settle?:bool",
                "tolerance?:m",
                "gentle_push?:bool",
            ),
        )
    specs = {}
    for category, tools in CATALOG.items():
        for name in tools.split():
            if name not in names:
                continue
            composite = name in GOALS
            learned = name in ("predict_chunk", "segment", "run_policy") or (
                name == "locate" and env_id.startswith("libero") and profile == "benchmark_rgb"
            )
            effects = (GOALS[name],) if composite else (("task",) if name == "run_policy" else ())
            outputs = {
                "locate": "estimate",
                "plan_motion": "trajectory",
                "segment": "masks",
                "predict_chunk": "actions",
                "back_project": "xyz",
                "observe": "image",
                "get_robot_state": "proprioception",
            }
            requires = {
                "plan_motion": ("estimate",),
                "execute_trajectory": ("trajectory",),
                "run_policy": ("image", "proprioception"),
                "segment": ("image",),
                "locate": ("image",),
            }
            steps = {
                "native_step": 1,
                "execute_trajectory": 20000,
                "move_to_pose": 400,
                "move_base": 600,
                "set_gripper": 60,
                "run_policy": 300,
            }
            specs[name] = ToolSpec(
                name,
                category,
                "learned" if learned else "composite" if composite else "primitive",
                inputs.get(name, ()),
                requires.get(name, ("instruction", "image") if composite else ()),
                (outputs.get(name, "receipt"),),
                effects,
                ("public_feedback",) if effects else (),
                ("reobserve",) if effects else (),
                (env_id, profile),
                steps.get(name, 20000 if composite else 0),
            )
    if toolset == "minimal":
        # Only expose controls backed by this robot's adapter. Use the native
        # joint command when the platform lacks a public Cartesian adapter.
        allowed = {"observe", "get_robot_state", "move_to_pose", "set_gripper", "move_base", "move_torso"}
        if "move_to_pose" not in specs:
            allowed.add("native_step")
        return {k: v for k, v in specs.items() if k in allowed}
    if toolset == "atomic":
        return {k: v for k, v in specs.items() if v.implementation != "composite"}
    return specs


def registry_id(specs, models):
    return digest(
        dict(tools=[asdict(v) for v in specs.values()], providers={k: m["sha256"] for k, m in models.items()})
    )
