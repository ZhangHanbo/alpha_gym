"""An optional read-only Isaac RGB view for the MobilePush provider."""

from __future__ import annotations

from itertools import chain, repeat
from typing import Any

import numpy as np

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


class MobilePushFrameUnavailable(RuntimeError):
    """The RGB sensor produced no valid frame for the requested simulation time."""


class MobilePushCamera:
    def __init__(self, driver: Any, robot_origin: list[float], *, topdown: bool = False) -> None:
        from isaacsim.sensors.camera import Camera
        from pxr import Gf

        class SynchronizedCamera(Camera):
            generation = 0

            def _data_acquisition_callback(self, event: Any) -> None:
                product, *_ = self._sdg_interface.parse_rendered_simulation_event(
                    event.payload["product_path_handle"], event.payload["results"]
                )
                if product != self._render_product_path:
                    return
                super()._data_acquisition_callback(event)
                if self.get_current_frame().get("rgb") is not None:
                    self.generation += 1

        self.sim = driver.og.sim
        eye = Gf.Vec3d(*(np.asarray(robot_origin) + [0.8, 2.2, 1.6]))
        target = Gf.Vec3d(*(np.asarray(robot_origin) + [0.0, 0.0, 0.65]))
        up = Gf.Vec3d(0, 0, 1)
        if topdown:
            target = Gf.Vec3d(*(np.asarray(robot_origin) + [0.0, 0.3, 0.0]))
            eye = target + Gf.Vec3d(0, 0, 6.0)
            up = Gf.Vec3d(0, 1, 0)
        rotation = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse().ExtractRotationQuat()
        with self.sim.editing_usd():
            self.camera = SynchronizedCamera(
                prim_path="/World/MobilePushCamera",
                name="mobile_push_rgb",
                resolution=(CAMERA_WIDTH, CAMERA_HEIGHT),
                frequency=-1,
            )
            self.camera.set_world_pose(
                position=np.asarray(eye),
                orientation=np.r_[rotation.GetReal(), np.asarray(rotation.GetImaginary())],
                camera_axes="usd",
            )
            self.camera.set_horizontal_aperture(0.036)
            self.camera.set_focal_length(0.018)
            if topdown:
                self.camera.set_clipping_range(4.0, 30.0)
            self.camera.initialize()

    def _render_replicator_frame(self) -> None:
        from omni.replicator.core import orchestrator

        # Replicator writes scheduling attributes on the render product's USD graph.
        with self.sim.editing_usd():
            orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)

    def capture(self, native_time: float) -> dict[str, Any]:
        generation = self.camera.generation
        ordinary_frames = repeat(self.sim.render, 16)
        # A camera callback can have fresh timing while its RGB readback is empty.
        # Explicitly request Replicator capture with the timeline held in place.
        synchronized_frames = repeat(self._render_replicator_frame, 4)
        for render in chain(ordinary_frames, synchronized_frames):
            render()
            if self.camera.generation - generation < 3:
                continue
            frame = self.camera.get_current_frame(clone=True)
            stamp = frame.get("rendering_time")
            if stamp is None or not np.isclose(stamp, native_time, rtol=0, atol=1e-6):
                continue
            rgb = np.asarray(frame.get("rgb"))
            if rgb.shape not in {(CAMERA_HEIGHT, CAMERA_WIDTH, 3), (CAMERA_HEIGHT, CAMERA_WIDTH, 4)}:
                continue
            if rgb.dtype != np.uint8:
                raise RuntimeError("MobilePush camera RGB must be uint8")
            return {
                "rgb": rgb[:, :, :3].copy(),
                "depth_m": None,
                "intrinsics": np.asarray(self.camera.get_intrinsics_matrix()).copy(),
                "extrinsics_world_from_camera": np.linalg.inv(self.camera.get_view_matrix_ros()),
            }
        raise MobilePushFrameUnavailable("No fresh MobilePush RGB frame matched the native physics time")

    def close(self) -> None:
        with self.sim.editing_usd():
            self.camera.pause()
            self.camera.destroy()
