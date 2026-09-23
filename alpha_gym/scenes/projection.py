"""Sim-agnostic evaluation of a SceneSpec's task projection bindings.

`evaluate(bindings, backend)` turns declarative bindings (see
`spec.ProjectionBinding`) into the flat dict of scalars/vectors that
`alpha_gym.benchmarks.success_registry` predicates read — using ONLY the
middleware state API (`get_entity_pose` / `get_joint_qpos` /
`get_joint_open_frac`), so the SAME bindings work on every backend.

Bindings are strict by default. A missing sensor/entity is state
unavailability; an unexpected exception remains a code error. Exploratory
callers may opt into partial projection explicitly.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import ProjectionBinding, quat_geodesic_angle_wxyz

log = logging.getLogger(__name__)


class StateUnavailableError(RuntimeError):
    """A declared projection could not read required backend state."""


def _entity_value(binding: ProjectionBinding, backend: Any):
    name = binding.entity
    attr = binding.attr
    if attr in ("pos", "pos.xy", "pos.z", "pose"):
        pose = np.asarray(backend.get_entity_pose(name), dtype=np.float64).reshape(7)
        if attr == "pose":
            return pose
        if attr == "pos":
            return pose[:3]
        if attr == "pos.xy":
            return pose[:2]
        return float(pose[2])
    if attr == "joint_qpos":
        return float(np.asarray(backend.get_joint_qpos(name, joint=binding.joint)).reshape(-1)[0])
    if attr == "joint_open_frac":
        return float(backend.get_joint_open_frac(name, joint=binding.joint))
    raise ValueError(f"unknown projection attr {attr!r}")


def evaluate(
    bindings: dict[str, ProjectionBinding],
    backend: Any,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Evaluate every binding through the backend state API."""
    out: dict[str, Any] = {}
    for key, binding in (bindings or {}).items():
        try:
            if binding.distance is not None:
                a, b = binding.distance
                pa = np.asarray(backend.get_entity_pose(a), dtype=np.float64).reshape(7)[:3]
                pb = np.asarray(backend.get_entity_pose(b), dtype=np.float64).reshape(7)[:3]
                out[key] = float(np.linalg.norm(pa - pb))
            elif binding.rot_error is not None:
                a, b = binding.rot_error
                qa = np.asarray(backend.get_entity_pose(a), dtype=np.float64).reshape(7)[3:]
                qb = np.asarray(backend.get_entity_pose(b), dtype=np.float64).reshape(7)[3:]
                out[key] = quat_geodesic_angle_wxyz(qa, qb)
            else:
                out[key] = _entity_value(binding, backend)
        except (KeyError, NotImplementedError) as exc:
            if not allow_partial:
                raise StateUnavailableError(
                    f"projection binding {key!r} cannot read required state: {exc}"
                ) from exc
            log.debug("projection binding %r unavailable", key, exc_info=True)
    return out


__all__ = ["StateUnavailableError", "evaluate"]
