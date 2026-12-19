"""Freeze development RGB inputs separately from evaluator-only identities and labels."""

from __future__ import annotations

import hashlib
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..cases.franka_shift import clearance
from ..cases.route_cohort import TASK, assignments, geometry, history, instantiate
from ..harness.adapters.franka_route import INSTRUCTION
from ..recording import sha
from ..util import digest, read, write


def code_pins():
    engine = Path(__file__).resolve().parents[1]
    paths = (
        "cases/franka_families.py",
        "cases/franka_intervention.py",
        "cases/franka_shift.py",
        "cases/route_cohort.py",
        "datasets/geometry.py",
        "evaluation/route_learning.py",
        "evaluation/route_acquisition.py",
        "harness/adapters/franka.py",
        "harness/adapters/franka_vision.py",
        "harness/adapters/franka_route.py",
    )
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pybullet=version("pybullet"),
        scipy=version("scipy"),
        files={name: sha(engine / name) for name in paths},
    )


def pinned(path, expected):
    data = read(path)
    if digest(data) != expected:
        raise ValueError(f"Unexpected artifact digest for {path.name}")
    return data


def image_pin(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (288, 384, 3):
        raise ValueError("Unexpected overhead camera format")
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def image(path, pin):
    rgb = np.load(path, allow_pickle=False)
    if image_pin(rgb) != pin:
        raise ValueError("Public RGB image differs from acquisition")
    return rgb


def runtime_for(row):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    definition = next(t for t in build_task_definitions() if t.task_id == TASK and t.split == "train")
    return CompositionProgramEnv(scene=instantiate(row), program=definition.program)


def check_reset(runtime, row, policy):
    if policy["language"] != INSTRUCTION or runtime.progress.report()["success"]:
        raise ValueError("Wrong goal or initially solved")
    support, robot = runtime.object_contact_forces()
    if not (np.all(support > 0) and np.all(robot == 0)):
        raise ValueError("Unsupported object or robot contact")
    xyz = np.array([runtime.entity_state(f"block_{i}").pose_wxyz[:3] for i in range(9)])
    bounds = clearance(instantiate(row), xyz)
    if runtime.world.control_step != 0 or np.argmax(xyz[:, 2]) != row["target"]:
        raise ValueError("Changed clock or target")
    return dict(xy=xyz[:, :2].tolist(), state=digest([xyz, policy["proprio"]]), **bounds)


def _capture(job):
    row, path = job
    try:
        with runtime_for(row) as runtime:
            policy = runtime.reset()["policy"]
            audit = check_reset(runtime, row, policy)
            rgb = runtime.render("base_0_rgb").rgb
            pin = image_pin(rgb)
            np.save(path, rgb, allow_pickle=False)
            return dict(key=row["key"], status="observed", rgb=pin, **audit)
    except Exception as exc:
        return dict(key=row["key"], status="error", error=type(exc).__name__, reason=str(exc))


def map_jobs(fn, jobs, workers):
    if not 1 <= workers <= 32:
        raise ValueError("Choose between one and 32 local workers")
    if workers == 1:
        return list(map(fn, jobs))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(fn, jobs))


def acquire(root, census, pin, workers):
    plan = pinned(root / "assignment.json", pin)
    refs = history(census)
    if plan["schedule"] != assignments() or not plan["geometry"]["passed"] or plan["history"] != digest(refs):
        raise ValueError("Invalid assignment or prior exposure inventory")
    out = root / "acquisition"
    out.mkdir()
    for split in ("train", "development"):
        (out / split).mkdir()
    jobs = [(r, out / r["split"] / f"{i:03d}.npy") for i, r in enumerate(plan["schedule"])]
    context = code_pins()
    write(out / "runtime.json", context)
    rows = map_jobs(_capture, jobs, workers)
    invalid = [r["key"] for r in rows if r["status"] != "observed"]
    audit = {} if invalid else geometry(plan["schedule"], {r["key"]: r["xy"] for r in rows}, refs)
    report = dict(assignment=pin, environment=context, rows=rows, errors=invalid, geometry=audit)
    write(out / "private.json", report)
    if invalid or not audit["passed"] or code_pins() != context:
        raise ValueError("Acquisition failed. See the preserved private inventory")
    return digest(report)


def load_acquisition(root, pin):
    data = pinned(root / "acquisition/private.json", pin)
    plan = pinned(root / "assignment.json", data["assignment"])
    rows = data["rows"]
    if (
        data["errors"]
        or not data["geometry"]["passed"]
        or not plan["geometry"]["passed"]
        or data["environment"] != code_pins()
        or plan["schedule"] != assignments()
        or [r["key"] for r in rows] != [r["key"] for r in plan["schedule"]]
        or any(r["status"] != "observed" for r in rows)
    ):
        raise ValueError("Incomplete or changed native inventory")
    return plan, rows
