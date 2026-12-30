"""Private, prospective Franka scene proposals. Never construct benchmark cases or execute actions."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.scene import (
    SOURCE_HALF_HEIGHT,
    SOURCE_HALF_WIDTH,
    SOURCE_X,
    SOURCE_Y,
)
from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
from alpha_gym.simulations.pybullet.config import DualFrankaConfig

from ..datasets.geometry import bottleneck, xy_points
from ..util import digest, encode, read
from . import PILOTS

VERSION = "research_only_franka_shift_v1"
SHOULDER_VERSION = "research_only_franka_shift_v2"
RADIUS_M = 0.05


def reference(census):
    """Load all 3 x 50 reset audits without opening outcomes or policies."""
    census = Path(census)
    paths = {census / str(i) / f"{i:02d}-{j:03d}" / "audit.json" for i in range(3) for j in range(50)}
    if set(census.rglob("audit.json")) != paths:
        raise ValueError("Expected the complete 150-reset census")
    points = {}
    for path in sorted(paths):
        audit = read(path)
        xy = xy_points("dual_franka", audit)
        if audit["safe"] is not True or xy.shape != (9, 2) or audit["scope"] != "historical_train":
            raise ValueError("Invalid reference reset")
        points[path.parent.name] = xy
    return points


def proposal(seed, *, shoulder_clearance=False):
    """Change only XY. Mirror the packing independently on each source pad."""
    scene = make_composition_scene(seed)
    rng = np.random.default_rng([seed, 20261220])
    xyz = np.array(scene.initial_positions)
    for zone, x in enumerate(SOURCE_X):
        members = rng.permutation(np.flatnonzero(np.array(scene.initial_sources) == zone))
        sign = 1 if seed & (1 << zone) else -1
        for i, obj in enumerate(members):
            dx = sign * (1 if i != 1 else -1) * rng.uniform(0.071, 0.086)
            dy = (i - 1) * rng.uniform(0.088, 0.106) + rng.uniform(-0.002, 0.002)
            xyz[obj, :2] = x + dx, SOURCE_Y + dy
    if shoulder_clearance:
        config = DualFrankaConfig()
        for mount in (config.left_base_position, config.right_base_position):
            delta_y = xyz[:, 1] - mount[1]
            delta_x = xyz[:, 0] - mount[0]
            min_dx = np.sqrt(np.maximum(0.29**2 - delta_y**2, 0.0))
            close = np.abs(delta_x) < min_dx
            xyz[close, 0] = mount[0] + np.copysign(min_dx[close], delta_x[close])
    version = SHOULDER_VERSION if shoulder_clearance else VERSION
    return replace(scene, initial_positions=tuple(map(tuple, xyz.tolist())), geometry_version=version)


def clearance(scene, positions):
    """Sufficient footprint bounds for arbitrary yaw. Require at least 1 cm between blocks."""
    xy = np.asarray(positions)[:, :2]
    radii = np.sqrt(2) * np.array(scene.half_extents_m)
    pads = np.column_stack((SOURCE_X[list(scene.initial_sources)], np.full(len(xy), SOURCE_Y)))
    table = scene.runtime_scene.to_scene_spec().workspace
    margins = (
        np.minimum(
            [SOURCE_HALF_WIDTH, SOURCE_HALF_HEIGHT] - np.abs(xy - pads),
            np.asarray(table.table_half_extents[:2]) - np.abs(xy - table.table_center[:2]),
        )
        - radii[:, None]
    )
    if not np.isfinite(margins).all() or margins.min() <= 0:
        raise ValueError("Footprint outside pad or table")
    gap = np.linalg.norm(xy[:, None] - xy, axis=2) - radii[:, None] - radii
    np.fill_diagonal(gap, np.inf)
    if gap.min() < 0.01:
        raise ValueError("Insufficient block clearance")
    return dict(edge_margin_m=float(margins.min()), block_gap_m=float(gap.min()))


def separation(xy, reference_points):
    distance, key = min((bottleneck(xy, other), key) for key, other in reference_points.items())
    if distance <= RADIUS_M:
        raise ValueError(f"Within 5 cm of {key}")
    return dict(nearest=key, min_distance_m=distance)


def inspect_scene(task, seed, references, *, shoulder_clearance=False):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    from ..privileged.franka import candidates

    if task not in range(3):
        raise ValueError("Only Franka research programs are allowed")
    task_id = PILOTS[task][1].split("/")[-1]
    definition = next(t for t in build_task_definitions() if t.task_id == task_id and t.split == "train")
    scene = proposal(seed, shoulder_clearance=shoulder_clearance)
    xyz = np.asarray(scene.initial_positions)
    clearance(scene, xyz)
    separation(xyz[:, :2], references)
    with CompositionProgramEnv(scene=scene, program=definition.program) as runtime:
        runtime.reset()
        settled = np.array([runtime.entity_state(f"block_{i}").pose_wxyz[:3] for i in range(9)])
        support, robot = runtime.object_contact_forces()
        if not (np.all(support > 0) and np.all(robot == 0)) or runtime.progress.report()["success"]:
            raise ValueError("Unsupported, touching a robot or initially solved")
        bounds = clearance(scene, settled)
        distances = separation(settled[:, :2], references)
        # Existing grounding accepts the data engine host interface, which only supplies the runtime.
        plans = candidates(SimpleNamespace(_backend=SimpleNamespace(_runtime=runtime)))
        if runtime.world.control_step != 0:
            raise RuntimeError("Unexpected control step during geometric screening")
        return dict(
            task=task_id,
            seed=seed,
            scene_digest=scene.sha256,
            object_xy_m=settled[:, :2].tolist(),
            **bounds,
            **distances,
            geometric_witnesses=len(plans),
            witness_digest=digest(plans),
            status="static_witness" if plans else "no_witness",
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census", type=Path)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--shoulder-clearance", action="store_true", help="Use the v2 reachability screen")
    parser.add_argument("--cross", action="store_true", help="Evaluate all three programs on every seed")
    args = parser.parse_args(argv)
    refs = reference(args.census)
    baseline = digest(refs)
    records = []
    version = SHOULDER_VERSION if args.shoulder_clearance else VERSION
    for offset in range(3):
        seed = args.seed + offset
        current = None
        for task in range(3) if args.cross else (offset,):
            try:
                row = inspect_scene(task, seed, refs, shoulder_clearance=args.shoulder_clearance)
                points = row["object_xy_m"]
                if current is not None and current != points:
                    raise RuntimeError("Programs do not share the same settled scene")
                current = points
            except ValueError as exc:
                row = dict(task=PILOTS[task][1].split("/")[-1], seed=seed, status="rejected", reason=str(exc))
            records.append(row)
        if current is not None:
            refs[f"proposal-{seed}"] = current
    print(
        encode(dict(version=version, reference_digest=baseline, dynamics_verified=False, proposals=records))
    )
    return int(any(row["status"] != "static_witness" for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
