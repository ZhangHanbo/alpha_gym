#!/usr/bin/env python3
"""Render deterministic review views of the compact tabletop scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import (
    TabletopRearrangementWorld,
)


def _label(image: Image.Image, text: str) -> Image.Image:
    result = image.convert("RGB")
    draw = ImageDraw.Draw(result, "RGBA")
    font = ImageFont.load_default(size=22)
    bounds = draw.textbbox((0, 0), text, font=font)
    width = bounds[2] - bounds[0]
    draw.rounded_rectangle((18, 18, 38 + width, 57), radius=8, fill=(18, 24, 31, 215))
    draw.text((28, 25), text, font=font, fill=(255, 255, 255, 255))
    return result


def _save_contact_sheet(images: list[Image.Image], path: Path) -> None:
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    sheet = Image.new("RGB", (width * len(images), height), (238, 240, 242))
    for index, image in enumerate(images):
        sheet.paste(image, (index * width, 0))
    sheet.save(path, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/dual_flexiv_tabletop_rearrangement_scene_v1"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    world = TabletopRearrangementWorld(gui=False)
    try:
        closed = Image.fromarray(world.render("base_0_rgb").rgb)
        topdown = Image.fromarray(world.render("topdown_rgb").rgb)
        world.command_drawer(opened=True)
        world.step_physics(360)
        opened = Image.fromarray(world.render("base_0_rgb").rgb)
        topdown_open = Image.fromarray(world.render("topdown_rgb").rgb)

        closed.save(args.output_dir / "oblique_closed.png")
        topdown.save(args.output_dir / "topdown.png")
        opened.save(args.output_dir / "oblique_drawer_open.png")
        topdown_open.save(args.output_dir / "topdown_drawer_open.png")
        _save_contact_sheet(
            [
                _label(closed, "Default scene"),
                _label(topdown, "Top view"),
                _label(topdown_open, "Top view / drawer open"),
            ],
            args.output_dir / "scene_review_contact_sheet.png",
        )

        manifest = world.scene_manifest()
        manifest["review"] = {
            "drawer_open_fraction": world.drawer_state().open_fraction,
            "image_shape": list(np.asarray(closed).shape),
        }
        (args.output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        world.close()


if __name__ == "__main__":
    main()
