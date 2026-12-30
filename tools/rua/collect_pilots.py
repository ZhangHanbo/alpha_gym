"""Offline supervised perception data. Never place these labels in public rollouts or SFT shards."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np

from alpha_gym import make_env
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.harness.adapters.groceries import HOLD_STEPS
from alpha_gym.data_engine.privileged.groceries import binding
from alpha_gym.data_engine.privileged.libero import _sim
from alpha_gym.data_engine.privileged.passive import confirmed
from alpha_gym.data_engine.privileged.state import sensors, state
from alpha_gym.data_engine.recording.space import check_space
from alpha_gym.data_engine.rua.dataset import file_hash
from alpha_gym.data_engine.tasks import audit_reset
from alpha_gym.data_engine.tasks.manifest import _record
from alpha_gym.data_engine.tasks.upstream import references
from alpha_gym.data_engine.util import digest, encode, read, write

VERSION = "alpha_gym.private.pilot/v1"
SETTLED = "alpha_gym.private.basket_pilot/v1"


def _basket(ref):
    goal = binding(ref)
    return goal is not None and goal[1] != "wooden_tray_1_main"


def _settled_view(env, audit):
    """Match the observation clock of the camera-only basket controller."""
    if audit.get("unstable_reset"):
        raise ValueError("Unstable training reset")
    for tick in range(1, HOLD_STEPS + 1):
        raw, _, terminated, truncated, info = env.step(np.r_[np.zeros(6), -1.0])
        if terminated or truncated or info["control_step"] != tick or info["success"]:
            raise ValueError("Unexpected outcome before detection")
        if tick >= HOLD_STEPS - 1 and "passive_drop" in audit:
            if not confirmed(audit["passive_drop"], state(env, info)):
                raise ValueError("Unconfirmed passive drop")
    return raw, info


def capture(env, row, destination, *, settled=False):
    mujoco = import_module("mujoco")

    if row["track"] != "train" or row["role"] != "pilot" or env.case.record() != row["case"]:
        raise ValueError("Use dedicated training pilots only")
    raw, info = env.reset()
    obs, _ = sensors(env, raw, "robot_rgbd")
    physical = state(env, info)
    audit = audit_reset(env, obs, physical)
    if info["success"] or not audit["safe"] or not audit.get("cross_edition_checked"):
        raise ValueError("Invalid or protected reset")
    if settled:
        if not _basket(row["task_ref"]):
            raise ValueError("Expected a basket pilot")
        raw, info = _settled_view(env, audit)
        obs, _ = sensors(env, raw, "robot_rgbd")
        physical = state(env, info)
    camera = obs["cameras"]["agentview"]
    h, w = camera["rgb"].shape[:2]
    sim = _sim(env)
    m, d = sim.model._model, sim.data._data
    # The rasterizer has its origin at bottom left. Both adapters publish
    # upright images in the same coordinate convention.
    seg = sim.render(camera_name="agentview", height=h, width=w, segmentation=True)[::-1]
    valid = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    ids = np.where(valid, seg[..., 1], 0)
    if ids.min() < 0 or ids.max() >= m.ngeom:
        raise ValueError("Invalid rasterized geometry id")
    labels = np.where(valid, m.geom_bodyid[ids], -1)
    if digest(state(env, info)) != digest(physical):
        raise ValueError("Rendering changed the physical state")
    bodies = {}
    for i in range(m.nbody):
        name = m.body(i).name
        if not name or name.startswith(("robot", "gripper")):
            continue
        collision = (m.geom_bodyid == i) & (m.geom_contype != 0)
        geoms = np.flatnonzero(collision)
        bodies[name] = dict(
            id=i,
            position=d.xpos[i],
            rotation=d.xmat[i],
            pixels=int((labels == i).sum()),
            geoms={
                str(g): dict(
                    name=m.geom(g).name,
                    position=d.geom_xpos[g],
                    rotation=d.geom_xmat[g],
                    bounds=m.geom_aabb[g],
                )
                for g in geoms
            },
        )
    sites = {
        m.site(i).name: dict(
            body=int(m.site_bodyid[i]), position=d.site_xpos[i], rotation=d.site_xmat[i], size=m.site_size[i]
        )
        for i in range(m.nsite)
        if m.site(i).name and not m.site(i).name.startswith(("robot", "gripper"))
    }
    path = destination / "observation.npz"
    np.savez_compressed(path, **camera, labels=labels.astype(np.int32))
    record = dict(
        schema=SETTLED if settled else VERSION,
        **({"observation_step": HOLD_STEPS} if settled else {}),
        row=row,
        audit=audit,
        instruction=obs["instruction"],
        bodies=bodies,
        sites=sites,
        observation=file_hash(path),
    )
    write(destination / "private.json", dict(**record, sha256=digest(record)))


def collect(ref, ordinal, root, *, settled=False):
    row = _record(ref, ordinal, "train")
    if row["role"] != "pilot":
        raise ValueError("Only a disjoint pilot is eligible for fitting")
    dest = root / ref / str(ordinal)
    if dest.exists():
        item = read(dest / "private.json")
        seal = item.pop("sha256")
        if (
            seal != digest(item)
            or item["schema"] != (SETTLED if settled else VERSION)
            or item.get("observation_step", 0) != (HOLD_STEPS if settled else 0)
            or item["row"] != row
            or item["observation"] != file_hash(dest / "observation.npz")
        ):
            raise ValueError("Pilot changed")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    check_space(dest.parent, 2 * 1024**2)
    work = Path(tempfile.mkdtemp(prefix=".building-", dir=dest.parent))
    try:
        with make_env(validate(row)) as env:
            capture(env, row, work, settled=settled)
        os.rename(work, dest)
    finally:
        if work.exists():
            shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=["libero_classic", "libero_pro"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--suite", action="append")
    parser.add_argument(
        "--settled-baskets", action="store_true", help="Record basket pilots after the open hold"
    )
    parser.add_argument("--pilots", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    refs = references(args.edition)
    suites = list(dict.fromkeys(t.split("/")[1] for t in refs))
    if args.suite and not set(args.suite) <= set(suites):
        parser.error("unknown suite")
    failures = 0
    for suite in args.suite or suites:
        for ref in refs:
            if ref.split("/")[1] != suite:
                continue
            if args.settled_baskets and not _basket(ref):
                continue
            for i in range(args.pilots):
                try:
                    collect(ref, i, args.root, settled=args.settled_baskets)
                    print(encode(dict(task=ref, pilot=i, status="sealed")), flush=True)
                except ValueError as error:
                    failures += 1
                    print(encode(dict(task=ref, pilot=i, status="rejected", reason=str(error))), flush=True)
                    if failures >= 6:
                        raise
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
