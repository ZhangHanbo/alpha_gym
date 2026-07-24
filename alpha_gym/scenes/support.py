"""Capability gate: verify a scene/robot is loadable on a backend BEFORE
constructing it, and fail with actionable suggestions when it isn't.

The user-facing contract (architecture requirement 4): the framework
ASSUMES the robot is already supported by the target simulator; when it is
not, raise `UnsupportedRobotError` naming (a) exactly what is missing,
(b) which OTHER backends do support it, and (c) what to install/convert.
"""

from __future__ import annotations

import difflib
from pathlib import Path

from alpha_gym.scenes.spec import SceneSpec
from alpha_gym.simulations.embodiments import get as get_embodiment
from alpha_gym.simulations.embodiments import resolve_urdf

BACKENDS = ("maniskill", "pybullet", "isaaclab")

_PYBULLET_MESH_EXTS = {".obj", ".stl", ".dae"}


class UnsupportedRobotError(RuntimeError):
    """Robot / scene not loadable on the requested backend."""


class UnsupportedSceneError(RuntimeError):
    """A non-robot scene requirement is unsatisfiable on the backend."""


def _maniskill_robot_ok(embodiment) -> tuple[bool, str]:
    uid = embodiment.extras.get("maniskill_robot_uids", embodiment.name)
    if uid is None:
        return False, "no ManiSkill uid (extras['maniskill_robot_uids'] is None)"
    try:
        from mani_skill.agents.registration import REGISTERED_AGENTS
    except ImportError:
        return False, "mani_skill not installed"
    if uid in REGISTERED_AGENTS:
        return True, ""
    close = difflib.get_close_matches(uid, REGISTERED_AGENTS.keys(), n=3)
    hint = f"; did you mean {close}?" if close else ""
    return False, f"uid {uid!r} not in ManiSkill's agent registry{hint}"


def _pybullet_robot_ok(embodiment) -> tuple[bool, str]:
    try:
        urdf = resolve_urdf(embodiment, "pybullet")
    except FileNotFoundError as exc:
        return False, str(exc)
    path = Path(urdf)
    if not path.exists():
        return False, f"URDF not found: {path}"
    bad = _unloadable_mesh_refs(path)
    if bad:
        return False, (
            f"URDF references mesh formats PyBullet cannot load: {sorted(bad)} "
            "(supported: obj/stl/dae). Provide extras['urdf_variants']['pybullet'] "
            "with converted meshes."
        )
    return True, ""


def _isaaclab_robot_ok(embodiment) -> tuple[bool, str]:
    # verify on Isaac box: full check needs the URDF->USD converter. Here we
    # only require a resolvable URDF (or USD variant) for the converter.
    variants = embodiment.extras.get("urdf_variants", {}) or {}
    target = variants.get("isaaclab", embodiment.urdf_path)
    if str(target).startswith("<missing"):
        return False, f"no URDF/USD for Isaac conversion (urdf_path={target!r})"
    return True, ""


_ROBOT_CHECKS = {
    "maniskill": _maniskill_robot_ok,
    "pybullet": _pybullet_robot_ok,
    "isaaclab": _isaaclab_robot_ok,
}


def _unloadable_mesh_refs(urdf_path: Path) -> set[str]:
    """Mesh file extensions referenced by a URDF that PyBullet rejects."""
    import re

    try:
        text = urdf_path.read_text(errors="ignore")
    except OSError:
        return set()
    exts = {Path(m).suffix.lower() for m in re.findall(r'filename="([^"]+)"', text)}
    return {e for e in exts if e and e not in _PYBULLET_MESH_EXTS}


def supported_backends(embodiment_name: str) -> list[str]:
    """Backends whose robot check passes for this embodiment."""
    embodiment = get_embodiment(embodiment_name)
    out = []
    for backend in BACKENDS:
        ok, _ = _ROBOT_CHECKS[backend](embodiment)
        if ok:
            out.append(backend)
    return out


def assert_supported(scene: SceneSpec, backend: str) -> None:
    """Raise UnsupportedRobotError / UnsupportedSceneError with suggestions
    if `scene` cannot be loaded on `backend`."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")

    for robot in scene.robots:
        embodiment = get_embodiment(robot.embodiment)
        ok, why = _ROBOT_CHECKS[backend](embodiment)
        if not ok:
            others = [b for b in supported_backends(robot.embodiment) if b != backend]
            suggestion = (
                f" Supported backends for {robot.embodiment!r}: {others}."
                if others else
                f" No backend currently supports {robot.embodiment!r} — add a URDF "
                "variant or register the robot with the simulator."
            )
            raise UnsupportedRobotError(
                f"robot {robot.embodiment!r} is not supported on backend "
                f"{backend!r}: {why}.{suggestion}"
            )

    # Scene-entity requirements (URDF/mesh assets must resolve; PyBullet mesh formats)
    for entity in scene.entities:
        if entity.type not in ("mesh", "urdf"):
            continue
        from alpha_gym.assets import registry as asset_registry

        try:
            path = (Path(asset_registry.resolve(entity.uri))
                    if "://" in str(entity.uri) else Path(entity.uri))
        except (FileNotFoundError, ValueError) as exc:
            raise UnsupportedSceneError(
                f"entity {entity.name!r}: asset {entity.uri!r} unresolvable: {exc}"
            ) from exc
        if not path.exists():
            raise UnsupportedSceneError(
                f"entity {entity.name!r}: asset path does not exist: {path}"
            )
        if backend == "pybullet":
            bad: set[str] = set()
            if entity.type == "mesh":
                for cand in (entity.uri, entity.collision_uri):
                    if cand and Path(str(cand)).suffix.lower() not in _PYBULLET_MESH_EXTS:
                        bad.add(Path(str(cand)).suffix.lower())
            if entity.type == "urdf":
                bad = _unloadable_mesh_refs(path)
            if bad:
                raise UnsupportedSceneError(
                    f"entity {entity.name!r}: mesh formats {sorted(bad)} are not "
                    "loadable by PyBullet (obj/stl/dae only); convert the asset "
                    "or restrict this scene to other backends."
                )


__all__ = [
    "BACKENDS",
    "UnsupportedRobotError",
    "UnsupportedSceneError",
    "assert_supported",
    "supported_backends",
]
