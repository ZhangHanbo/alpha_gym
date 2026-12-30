"""Decode the Data Engine's referenced assets without a simulator or model runtime."""

from __future__ import annotations

import hashlib
import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

_MAX_BYTES = 128 * 1024 * 1024


def checked(path: Path) -> Path:
    """Only accept direct files. The catalog supplies absolute paths below its root."""
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Indirect paths are not allowed.")
    if not path.is_file():
        raise FileNotFoundError(path.name)
    return path


@contextmanager
def artifact(folder: Path, ref: dict):
    name = ref.get("file")
    if name == "cameras.zarr":
        from alpha_gym.data_engine.recording.frames import load_frame

        if folder.resolve() != folder:
            raise ValueError("Indirect paths are not allowed.")
        yield load_frame(folder, ref)
        return
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or "\\" in name
        or not name.endswith((".npz", ".dz"))
    ):
        raise ValueError("Invalid artifact reference.")
    path = checked(folder / name)
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("Artifact too large.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise ValueError(f"Checksum mismatch for {name}.")
    if name.endswith(".dz"):
        from alpha_gym.data_engine.recording.depth import decode_observation

        yield decode_observation(raw)
        return
    try:
        buf = io.BytesIO(raw)
        with zipfile.ZipFile(buf) as archive:
            if sum(z.file_size for z in archive.infolist()) > _MAX_BYTES:
                raise ValueError("Decoded artifact too large.")
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as arrays:
            yield arrays
    except (zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise ValueError(f"Invalid array data in {name}.") from exc


def _projection(camera):
    if camera in ("left_wrist_0_rgb", "right_wrist_0_rgb"):
        return "equidistant_fisheye"
    return "pinhole"


def cameras(folder, frame):
    items = []
    with artifact(folder, frame) as arrays:
        for name in arrays.files:
            rgb = arrays[name]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("Expected uint8 RGB frames.")
            h, w = rgb.shape[:2]
            items.append(dict(name=name, width=w, height=h, projection=_projection(name)))
    return items


def masks(folder, calls, receipts):
    """A prediction chunk also has model_io, but only segment produces mask_N."""
    results = {r["call_id"]: r["result"] for r in receipts}
    items = []
    for call in calls:
        if call["tool"] != "segment":
            continue
        ref = call["call_id"]
        result = results.get(ref, {})
        if "model_io" not in result:
            continue
        with artifact(folder, result["model_io"]) as arrays:
            scores = result.get("scores", [])
            boxes = result.get("boxes", [])
            args = call["arguments"]
            items.append(
                dict(
                    step=call["observation_step"],
                    camera=args["camera"],
                    callId=ref,
                    prompt=args.get("prompt", ""),
                    selected=results.get(call.get("parent_call_id"), {}).get("selected_mask"),
                    candidates=[
                        dict(index=i, score=score, box=boxes[i] if i < len(boxes) else None)
                        for i, score in enumerate(scores)
                        if f"mask_{i}" in arrays.files
                    ],
                )
            )
    return items


def _depth(arrays, camera):
    key = camera + "/"
    z = np.asarray(arrays[key + "depth"], dtype="<f4")
    if z.ndim != 2:
        raise ValueError("Expected a depth image.")
    valid = np.isfinite(z) & (z > 0)
    if key + "depth_valid" in arrays.files:
        mask = arrays[key + "depth_valid"]
        if mask.shape != z.shape:
            raise ValueError("Unaligned depth validity mask.")
        valid &= mask.astype(bool)
    z[~valid] = 0
    return z


def _calibration(arrays, camera):
    k = arrays[camera + "/intrinsics"]
    pose = arrays[camera + "/extrinsics"]
    if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(pose).all():
        raise ValueError("Invalid camera calibration.")
    return k, pose


def calibration(folder, ref):
    data = {}
    with artifact(folder, ref) as arrays:
        for key in arrays.files:
            if not key.endswith("/depth"):
                continue
            name = key.removesuffix("/depth")
            z = _depth(arrays, name)
            valid = z[z > 0]
            k, pose = _calibration(arrays, name)
            data[name] = dict(
                projection=_projection(name),
                frame=str(arrays[name + "/frame"]) if name + "/frame" in arrays.files else "unknown",
                intrinsics=k.tolist(),
                extrinsics=pose.tolist(),
                validPixels=valid.size,
                min=float(valid.min()) if valid.size else None,
                max=float(valid.max()) if valid.size else None,
            )
    return data


def _cloud(camera, rgb, z, k, pose):
    """Back-project optical Z into the frame named by this step's extrinsics."""
    if z.shape != rgb.shape[:2]:
        raise ValueError("Unaligned RGB and depth.")
    y, x = np.nonzero(z)
    if len(x) > 70_000:
        indices = np.linspace(0, len(x) - 1, 70_000, dtype=int)
        x, y = x[indices], y[indices]
    if not len(x):
        return b""
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera focal length.")
    uv = np.column_stack((x, y))
    if _projection(camera) == "equidistant_fisheye":
        # PyBullet remaps a pinhole Z buffer with theta=r/f (world._wrist_remap).
        # The retained depth is optical Z, not radial distance from the camera.
        xy = (uv - k[:2, 2]) / k.diagonal()[:2]
        theta = np.linalg.norm(xy, axis=1)
        if np.any(theta >= np.pi / 2):
            raise ValueError("Invalid fisheye ray.")
        scale = np.divide(np.tan(theta), theta, out=np.ones_like(theta), where=theta > 0)
        rays = np.column_stack((xy * scale[:, None], np.ones(len(x))))
    elif camera == "base_0_rgb":
        # TinyRenderer's integer raster centers match franka_vision.locate.
        xy = (uv - k[:2, 2] - [0.5, -0.5]) / k.diagonal()[:2]
        rays = np.column_stack((xy, np.ones(len(x))))
    else:
        try:
            rays = np.column_stack((uv + 0.5, np.ones(len(x)))) @ np.linalg.inv(k).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular camera intrinsics.") from exc
    xyz = (rays * z[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
    points = np.column_stack((xyz, rgb[y, x] / 255.0)).astype("<f4")
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite point cloud.")
    return points.tobytes()


def image(folder, frame, camera, kind, depth=None, mask=None):
    with artifact(folder, frame) as arrays:
        if camera not in arrays.files:
            raise ValueError("Unknown camera.")
        rgb = arrays[camera]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB frames.")
    stream = io.BytesIO()
    if kind == "rgb":
        Image.fromarray(rgb).save(stream, "JPEG", quality=92)
        return "image/jpeg", stream.getvalue()
    if kind == "mask" and mask is not None:
        if mask.shape != rgb.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("Unaligned segmentation mask.")
        rgba = Image.new("RGBA", (rgb.shape[1], rgb.shape[0]), "white")
        rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
        rgba.save(stream, "PNG")
        return "image/png", stream.getvalue()
    if kind not in ("depth", "cloud"):
        raise ValueError("Unknown frame type.")
    if depth is None:
        raise FileNotFoundError("No depth at this step.")
    with artifact(*depth) as arrays:
        z = _depth(arrays, camera)
        if z.shape != rgb.shape[:2]:
            raise ValueError("Unaligned RGB and depth.")
        binary = z.tobytes() if kind == "depth" else _cloud(camera, rgb, z, *_calibration(arrays, camera))
        return "application/octet-stream", binary
