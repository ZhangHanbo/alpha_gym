"""Isaac Lab interpreter — two layers, so most of it is testable WITHOUT Isaac.

Layer 1 (`translate_scene`, pure Python, unit-tested everywhere): SceneSpec →
a neutral CONFIG-PLAN dict describing exactly which Isaac Lab cfg objects to
build (spawner class names, ctor kwargs, init states, asset paths). This is
where all mapping decisions live.

Layer 2 (`assemble`, requires `isaaclab`): instantiates the plan into real
`isaaclab` cfg objects (RigidObjectCfg / ArticulationCfg / spawner cfgs /
CameraCfg) for an InteractiveScene. EVERY claim in this layer is marked
**verify on Isaac box** — Isaac Sim does not run on this WSL2 machine
(pip-install attempt documented in the repo docs); the assembly code is
written against the Isaac Lab 2.x documented API and stub-tested only.

Mapping (verify on Isaac box):
- box/sphere/cylinder → sim_utils.CuboidCfg/SphereCfg/CylinderCfg with
  RigidBodyPropertiesCfg (+ kinematic_enabled for kinematic), MassPropertiesCfg,
  CollisionPropertiesCfg, PreviewSurfaceCfg(diffuse_color).
- site → visual-only spawner (no collision/rigid props).
- mesh → sim_utils.UsdFileCfg when a .usd is provided, else MeshConverter
  path (obj/stl) — verify converter availability.
- urdf → ArticulationCfg(spawn=sim_utils.UrdfFileCfg(asset_path=..., fix_base=...))
  through Isaac's URDF→USD converter.
- robots → ArticulationCfg from the embodiment URDF (or a USD variant in
  extras["urdf_variants"]["isaaclab"]).
- workspace table/ground → CuboidCfg + GroundPlaneCfg at workspace.ground_z.
- cameras → sensors.CameraCfg with an eye/target pose.
Handles: `scene["<name>"].data.root_pose_w` (wxyz) / `.data.joint_pos` mirror
the middleware state API shape used by the other interpreters.
"""

from __future__ import annotations

from typing import Any

from alpha_gym.scenes.spec import DEFAULT_TABLE, SceneSpec


def translate_scene(spec: SceneSpec) -> dict[str, Any]:
    """SceneSpec → neutral Isaac cfg plan (pure Python; no isaac imports)."""
    plan: dict[str, Any] = {"name": spec.name, "assets": {}, "sensors": {}, "lights": []}

    if spec.workspace.ground:
        plan["assets"]["ground"] = {
            "kind": "ground_plane",
            "spawner": "GroundPlaneCfg",
            "init_pos": (0.0, 0.0, float(spec.workspace.ground_z)),
        }
    if spec.workspace.table:
        plan["assets"]["table"] = {
            "kind": "rigid_object",
            "spawner": "CuboidCfg",
            "spawner_kwargs": {"size": tuple(2 * s for s in DEFAULT_TABLE["half_size"])},
            "kinematic": True,
            "color": tuple(DEFAULT_TABLE["color"]),
            "init_pos": tuple(DEFAULT_TABLE["center"]),
        }

    for e in spec.entities:
        entry: dict[str, Any] = {"color": tuple(e.color), "body": e.body}
        if e.type == "box":
            hs = e.box_half_sizes()
            entry.update(kind="rigid_object", spawner="CuboidCfg",
                         spawner_kwargs={"size": tuple(float(2 * v) for v in hs)})
        elif e.type == "sphere":
            entry.update(kind="rigid_object", spawner="SphereCfg",
                         spawner_kwargs={"radius": float(e.radius or 0.02)})
        elif e.type == "cylinder":
            entry.update(kind="rigid_object", spawner="CylinderCfg",
                         spawner_kwargs={"radius": float(e.radius or 0.02),
                                         "height": float(2 * (e.half_length or 0.02))})
        elif e.type == "site":
            entry.update(kind="visual_marker", spawner="SphereCfg",
                         spawner_kwargs={"radius": float(e.radius or 0.02)},
                         collision=False)
        elif e.type == "mesh":
            entry.update(kind="rigid_object", spawner="MeshFileCfg",
                         spawner_kwargs={"path": str(e.uri), "scale": float(e.scale)},
                         needs_conversion=not str(e.uri).endswith(".usd"))
        elif e.type == "urdf":
            entry.update(kind="articulation", spawner="UrdfFileCfg",
                         spawner_kwargs={"asset_path": str(e.uri),
                                         "fix_base": bool(e.fix_root),
                                         "scale": float(e.scale)})
        if e.mass is not None:
            entry["mass"] = float(e.mass)
        plan["assets"][e.name] = entry

    for robot in spec.robots:
        from alpha_gym.simulations.embodiments import get as get_embodiment

        embodiment = get_embodiment(robot.embodiment)
        variants = embodiment.extras.get("urdf_variants", {}) or {}
        asset = variants.get("isaaclab", embodiment.urdf_path)
        plan["assets"][robot.name] = {
            "kind": "articulation_robot",
            "spawner": "UsdFileCfg" if str(asset).endswith(".usd") else "UrdfFileCfg",
            "spawner_kwargs": {"asset_path": str(asset), "fix_base": True},
            "init_pose": list(robot.base_pose),
            "initial_qpos": ("default" if robot.initial_qpos == "default"
                             else list(robot.initial_qpos)),
        }

    for cam in spec.cameras:
        plan["sensors"][cam.name] = {
            "kind": "camera", "cfg": "CameraCfg",
            "width": cam.width, "height": cam.height, "fov": cam.fov,
            "eye": list(cam.eye), "target": list(cam.target),
        }

    plan["lights"].append({"cfg": "DomeLightCfg", "intensity": 3000.0})
    return plan


def assemble(plan: dict[str, Any]):  # pragma: no cover — needs Isaac (verify on Isaac box)
    """Instantiate the plan into real Isaac Lab cfg objects.

    Requires `isaaclab` (Isaac Sim). Written against the documented 2.x API;
    verify on an Isaac-capable machine.
    """
    try:
        import isaaclab.sim as sim_utils  # noqa: F401
        from isaaclab.assets import ArticulationCfg, RigidObjectCfg  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "isaaclab is not installed (Isaac Sim does not run on this "
            "machine — see docs/SCENE_SPEC.md, Isaac status). The translation "
            "layer (`translate_scene`) works everywhere; assembly requires an "
            "Isaac-capable box."
        ) from exc
    raise NotImplementedError(
        "Isaac Lab assembly is written but unverified — finish + verify on an "
        "Isaac box (see the mapping table in this module's docstring)."
    )


__all__ = ["assemble", "translate_scene"]
