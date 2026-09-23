#!/usr/bin/env python3
"""Benchmark canonical R1/UMI3 LOD loading and TinyRenderer throughput."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import (
    TabletopRearrangementWorld,
)
from alpha_gym.simulations.pybullet.flexiv import resolve_r1_dual_flexiv_asset_root
from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig


def _measure(asset_root: Path, *, warmup_frames: int, measured_frames: int) -> dict[str, object]:
    started = time.perf_counter()
    world = TabletopRearrangementWorld(
        gui=False,
        config=DualFlexivConfig(asset_root=str(asset_root)),
    )
    load_s = time.perf_counter() - started
    try:
        for _ in range(warmup_frames):
            world.render("base_0_rgb")
        frame_s = []
        for _ in range(measured_frames):
            started = time.perf_counter()
            world.render("base_0_rgb")
            frame_s.append(time.perf_counter() - started)
    finally:
        world.close()
    return {
        "load_s": load_s,
        "frame_s": frame_s,
        "mean_frame_s": statistics.fmean(frame_s),
        "median_frame_s": statistics.median(frame_s),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/dual_flexiv_tabletop_rearrangement_lod_v1/render_benchmark.json"
        ),
    )
    parser.add_argument("--warmup-frames", type=int, default=1)
    parser.add_argument("--measured-frames", type=int, default=8)
    args = parser.parse_args()

    previous = json.loads(args.output.read_text(encoding="utf-8"))
    source = previous["source_cad"]
    asset_root = resolve_r1_dual_flexiv_asset_root()
    manifest = json.loads((asset_root / "manifest.json").read_text(encoding="utf-8"))
    lod = manifest["visual_lod"]
    measured = _measure(
        asset_root,
        warmup_frames=args.warmup_frames,
        measured_frames=args.measured_frames,
    )
    visual_source = sum(int(entry["source_faces"]) for entry in lod["meshes"])
    visual_output = sum(int(entry["output_faces"]) for entry in lod["meshes"])
    collision_source = sum(int(entry["source_faces"]) for entry in lod["collisions"])
    collision_output = sum(int(entry["output_faces"]) for entry in lod["collisions"])
    result = {
        "schema": "alpha_gym.dual_flexiv.visual_collision_lod.render_benchmark.v3",
        "date": "2026-09-14",
        "renderer": "PyBullet ER_TINY_RENDERER",
        "resolution": [960, 720],
        "shadows": True,
        "warmup_frames": args.warmup_frames,
        "measured_frames": args.measured_frames,
        "source_cad": source,
        "surface_preserving_lod_v3": measured,
        "speedup": {
            "load": float(source["load_s"]) / float(measured["load_s"]),
            "frame": float(source["mean_frame_s"]) / float(measured["mean_frame_s"]),
        },
        "visual_faces": {
            "source_selected_meshes": visual_source,
            "lod_selected_meshes": visual_output,
            "reduction_fraction": 1.0 - visual_output / visual_source,
        },
        "collision_faces": {
            "source_selected_meshes": collision_source,
            "lod_selected_meshes": collision_output,
            "reduction_fraction": 1.0 - collision_output / collision_source,
        },
        "fingertip_adapters": {
            "embedded_in_urdf": lod["fingertip_adapters_embedded_in_urdf"],
            "extra_body_count": lod["fingertip_adapter_body_count"],
            "extra_constraint_count": lod["fingertip_adapter_constraint_count"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
