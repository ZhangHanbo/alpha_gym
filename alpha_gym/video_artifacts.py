"""Shared helpers for validating and visually reviewing encoded videos."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def probe_video(path: Path) -> dict[str, object]:
    """Return stable ffprobe metadata for one encoded video stream."""

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    numerator, denominator = (int(value) for value in stream["r_frame_rate"].split("/"))
    return {
        "frames": int(stream["nb_frames"]),
        "fps": numerator / denominator,
        "resolution": [int(stream["width"]), int(stream["height"])],
        "duration_s": float(payload["format"]["duration"]),
    }


def write_review_sheet(
    video_path: Path,
    output_path: Path,
    *,
    count: int = 12,
    columns: int = 4,
    cell_size: tuple[int, int] = (320, 240),
) -> Path:
    """Sample an encoded video uniformly into an aspect-preserving montage."""

    if count <= 0 or columns <= 0:
        raise ValueError("count and columns must be positive")
    import imageio.v2 as imageio

    reader = imageio.get_reader(video_path)
    try:
        frame_count = int(getattr(reader, "count_frames")())
        if frame_count <= 0:
            raise ValueError(f"video contains no frames: {video_path}")
        indices = np.linspace(0, frame_count - 1, count, dtype=np.int64)
        frames = [Image.fromarray(reader.get_data(int(index))).convert("RGB") for index in indices]
    finally:
        reader.close()
    cell_width, cell_height = cell_size
    rows = (count + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), (238, 240, 242))
    for index, frame in enumerate(frames):
        frame.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
        x = (index % columns) * cell_width + (cell_width - frame.width) // 2
        y = (index // columns) * cell_height + (cell_height - frame.height) // 2
        sheet.paste(frame, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)
    return output_path


__all__ = ["probe_video", "write_review_sheet"]
