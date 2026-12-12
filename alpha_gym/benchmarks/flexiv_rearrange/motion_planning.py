"""MPlib/OMPL setup for the dual-Flexiv tabletop benchmark."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alpha_gym.simulations.pybullet.flexiv import ARM_JOINT_NAMES


@dataclass(frozen=True)
class MotionPlan:
    arm: str
    planner: str
    qpos: np.ndarray
    status: str


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=np.float64,
    )


def prepare_mplib_urdf(source_urdf: Path, destination: Path) -> Path:
    """Create a deterministic collision-only URDF accepted by MPlib 0.1.1.

    MPlib 0.1.1 assumes that every mesh collision has a sibling
    ``.convex.stl`` file.  The frozen R1 asset does not ship those derived
    files.  For planning only, each link collision mesh is conservatively
    replaced by its local-frame axis-aligned bounding box.  PyBullet execution
    continues to use the original mesh collisions.
    """

    import trimesh

    source_urdf = source_urdf.resolve()
    root = ET.parse(source_urdf).getroot()
    for link in root.findall("link"):
        for visual in tuple(link.findall("visual")):
            link.remove(visual)
        if link.attrib.get("name") == "r1_rack":
            for collision in tuple(link.findall("collision")):
                link.remove(collision)
            continue
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            mesh_tag = geometry.find("mesh") if geometry is not None else None
            if geometry is None or mesh_tag is None:
                continue
            mesh_path = (source_urdf.parent / mesh_tag.attrib["filename"]).resolve()
            loaded = trimesh.load(mesh_path, force="mesh", process=False)
            bounds = np.asarray(loaded.bounds, dtype=np.float64)
            scale = np.asarray(
                [float(value) for value in mesh_tag.attrib.get("scale", "1 1 1").split()],
                dtype=np.float64,
            )
            if scale.size == 1:
                scale = np.repeat(scale, 3)
            center = ((bounds[0] + bounds[1]) / 2.0) * scale
            size = (bounds[1] - bounds[0]) * np.abs(scale)
            origin = collision.find("origin")
            if origin is None:
                origin = ET.SubElement(collision, "origin")
            xyz = np.asarray(
                [float(value) for value in origin.attrib.get("xyz", "0 0 0").split()],
                dtype=np.float64,
            )
            rpy = np.asarray(
                [float(value) for value in origin.attrib.get("rpy", "0 0 0").split()],
                dtype=np.float64,
            )
            xyz = xyz + _rpy_matrix(rpy) @ center
            origin.attrib["xyz"] = " ".join(f"{value:.10g}" for value in xyz)
            origin.attrib["rpy"] = " ".join(f"{value:.10g}" for value in rpy)
            geometry.clear()
            ET.SubElement(
                geometry,
                "box",
                size=" ".join(f"{value:.10g}" for value in size),
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return destination


class SerialArmMotionPlanner:
    """One 7-DOF RRT-Connect planner; the other arm remains fixed."""

    def __init__(self, *, arm: str, urdf: Path, srdf: Path, control_dt: float = 0.05) -> None:
        if arm not in ARM_JOINT_NAMES:
            raise KeyError(arm)
        import mplib

        self.arm = arm
        self.control_dt = float(control_dt)
        self.planner = mplib.Planner(
            urdf=str(urdf),
            srdf=str(srdf),
            move_group=f"{arm}_flange",
        )

    def plan_to_qpos(
        self,
        start_full: np.ndarray,
        goal_arm: np.ndarray,
        *,
        planning_time_s: float = 4.0,
        environment_points: np.ndarray | None = None,
    ) -> MotionPlan:
        start_full = np.asarray(start_full, dtype=np.float64).reshape(-1)
        goal_full = start_full.copy()
        goal_full[np.asarray(self.planner.move_group_joint_indices, dtype=np.int64)] = np.asarray(
            goal_arm,
            dtype=np.float64,
        ).reshape(7)
        use_point_cloud = environment_points is not None
        if use_point_cloud:
            points = np.asarray(environment_points, dtype=np.float64).reshape(-1, 3)
            self.planner.update_point_cloud(points, radius=0.004)
        result = self.planner.plan_qpos_to_qpos(
            [goal_full],
            start_full.copy(),
            time_step=self.control_dt,
            rrt_range=0.08,
            planning_time=float(planning_time_s),
            planner_name="RRTConnect",
            use_point_cloud=use_point_cloud,
        )
        status = str(result.get("status", "Unknown"))
        qpos = np.asarray(result.get("position", ()), dtype=np.float64)
        return MotionPlan(self.arm, "OMPL RRTConnect", qpos, status)


__all__ = ["MotionPlan", "SerialArmMotionPlanner", "prepare_mplib_urdf"]
