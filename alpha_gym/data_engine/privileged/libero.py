"""Host-only LIBERO reset audit and rasterized visibility checks."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from importlib import import_module

import numpy as np

from alpha_gym.benchmarks.libero_assets import check_files
from alpha_gym.catalog import rows


@lru_cache(maxsize=1)
def _archives(edition):
    """Read all pinned archives in the active interpreter without starting simulators."""
    classic = edition == "libero_classic"
    if classic:
        from alpha_gym.benchmarks.libero_classic import adapter as original

        catalog, package, _ = original._runtime()
    else:
        from alpha_gym.benchmarks.libero_pro import adapter as pro

        catalog = pro._catalog()
    suites = {}
    tables = []
    for row in rows(edition):
        suite, index = row["id"].split("/")
        if suite not in suites:
            suites[suite] = catalog[suite]()
        entry, number = suites[suite], int(index)
        task = entry.get_task(number)
        if classic:
            bddl = package / "bddl_files" / task.problem_folder / task.bddl_file
            archive = package / "init_files" / task.problem_folder / task.init_states_file
        else:
            from pathlib import Path

            bddl = Path(entry.get_task_bddl_file_path(number))
            archive = pro._state_path(entry, number)
        check_files(edition, row["id"], bddl, archive)
        raw = original._init_table(entry, number) if classic else pro._load_init_table(archive)
        values = np.asarray(raw, dtype=np.float64)
        if values.ndim != 2 or len(values) != row["instances"] or not np.isfinite(values).all():
            raise ValueError(f"Invalid saved initial states for {row['id']}")
        tables.append(values)
    return tuple(tables)


def _matches(layout, table):
    """Conservative planar layout test, independent of object ordering and task ID.

    Every free body's x,y pair occurs consecutively in a MuJoCo state. Search
    for all such pairs in a single saved row, even across different joint orders.
    Extra bodies, orientations and heights cannot turn a match into a pass.
    """
    remaining = table
    for x, y in layout:
        pair = (abs(remaining[:, :-1] - x) <= 0.001) & (abs(remaining[:, 1:] - y) <= 0.001)
        remaining = remaining[pair.any(axis=1)]
        if not len(remaining):
            return False
    return True


def _sim(env):
    backend = env._backend
    return (backend.native if env.case.env_id == "libero_classic" else backend._native).sim


def settling_failure(sim, sampled):
    """Detect ejected or still flying objects after the native ten-tick wait.

    Free objects start above the support and can drop several centimetres.
    The bounds are deliberately broad for a tabletop reset without commanded
    motion. Use qpos, not renderer transforms which can lag the solver.
    """
    model = sim.model
    free = np.flatnonzero(np.asarray(model.jnt_type) == 0)
    if not len(free):
        return None
    ids = np.asarray(model.jnt_qposadr)[free, None] + np.arange(3)
    dofs = np.asarray(model.jnt_dofadr)[free, None] + np.arange(6)
    displacement = np.asarray(sim.data.qpos)[ids] - np.asarray(sampled)[ids]
    velocity = np.asarray(sim.data.qvel)[dofs]
    if not np.isfinite(displacement).all() or not np.isfinite(velocity).all():
        raise ValueError("Non-finite LIBERO reset")
    distance = float(np.linalg.norm(displacement, axis=1).max())
    speed = float(np.linalg.norm(velocity[:, :3], axis=1).max())
    angular = float(np.linalg.norm(velocity[:, 3:], axis=1).max())
    if distance > 0.20 or speed > 0.25 or angular > 8.0:
        return dict(max_travel_m=distance, max_speed_m_s=speed, max_angular_rad_s=angular)
    return None


def audit(env):
    case = env.case
    if (
        case is None
        or case.env_id not in ("libero_classic", "libero_pro")
        or case.options.get("init_mode") != "seeded"
        or case.instance is not None
        or case.protocol_id is not None
    ):
        return dict(safe=False, fingerprint="", reason="not_seeded")
    backend = env._backend
    sim = _sim(env)
    qpos = backend.sampled_initial_qpos
    addresses = np.asarray(sim.model.jnt_qposadr)[np.asarray(sim.model.jnt_type) == 0]
    if (
        getattr(backend, "tick", getattr(backend, "_control_step", None)) != 0
        or not len(addresses)
        or len(qpos) != sim.model.nq
        or not np.isfinite(qpos).all()
    ):
        return dict(safe=False, fingerprint="", reason="missing_initial_layout")
    xy = np.asarray([qpos[index : index + 2] for index in addresses])
    # Ignore object order, task identity, robot settling and floating point jitter.
    planar = np.asarray(sorted(map(tuple, np.rint(xy * 1e6))), dtype="<i8")
    fingerprint = sha256(planar.tobytes()).hexdigest()
    tables = _archives(case.env_id)
    hit = any(_matches(xy, table) for table in tables)
    unstable = settling_failure(sim, qpos)
    passive = None
    if not hit:
        from .passive import first_interval_failure, probe

        if unstable:
            passive = probe(sim, qpos, case, unstable)
        else:
            unstable = first_interval_failure(sim)
    return dict(
        safe=not hit,
        **({"passive_drop": passive} if passive else {"unstable_reset": unstable} if unstable else {}),
        fingerprint=fingerprint,
        object_xy_m=xy.tolist(),
        frozen_states_checked=sum(map(len, tables)),
        scope=case.env_id,
        tolerance_m=0.001,
        reason="protected_layout" if hit else "",
    )


_BODIES = {
    "bowl": "akita_black_bowl_1_main",
    "plate": "plate_1_main",
    "middle drawer": "wooden_cabinet_1_cabinet_middle",
}


def mask(env, camera: str, query: str) -> np.ndarray:
    """Visible pixels only, using the same camera, render groups and image flip as RGB."""
    mujoco = import_module("mujoco")

    if query not in _BODIES:
        raise ValueError("Unqualified LIBERO instance query")
    h, w = env.render(camera)["rgb"].shape[:2]
    sim = _sim(env)
    body = sim.model.body_name2id(_BODIES[query])
    if body < 0:
        raise ValueError("Target body not available")
    ids = np.flatnonzero(np.asarray(sim.model.geom_bodyid) == body)
    raster = sim.render(camera_name=camera, width=w, height=h, segmentation=True)[::-1]
    geoms = raster[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return geoms & np.isin(raster[..., 1], ids)
