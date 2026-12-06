"""Load layouts and control a dedicated OmniGibson stage."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any


def plain(value: Any) -> Any:
    """Copy native tensors and containers into ordinary Python values."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return value


class OmniGibsonScene:
    """Own the stage and consume native OmniGibson layout and state dictionaries."""

    def __init__(
        self, behavior_deps_root: Path, *, behavior_data: Path | None = None, og: Any = None, gpu_id: int = 0
    ) -> None:
        self.behavior_deps_root, self.og, self.gpu_id = behavior_deps_root, og, gpu_id
        self.behavior_data = behavior_data or behavior_deps_root / "behavior_data"
        self.env: Any = None
        self._owns_stage = False
        self._closed = False

    def _start(self) -> None:
        if self.og is not None:
            return
        if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
            raise ValueError("Activate the licensed Isaac environment with OMNI_KIT_ACCEPT_EULA=YES")
        os.environ.update(
            OMNIGIBSON_DATA_PATH=str(self.behavior_data),
            OMNIGIBSON_APPDATA_PATH=str(self.behavior_deps_root / "omnigibson_appdata"),
            OMNIGIBSON_HEADLESS="1",
            OMNIGIBSON_GPU_ID=str(self.gpu_id),
        )
        import omnigibson as og

        self.og = og

    @property
    def sim(self) -> Any:
        return self.og.sim

    def load_scene(self, scene_config: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("OmniGibson scene is closed")
        self._start()
        self._clear_stage()
        if self.sim is not None and self.sim.scenes:
            raise ValueError("OmniGibson scene requires a dedicated empty simulator stage")
        self._owns_stage = True
        try:
            self.env = self.og.Environment(configs=deepcopy(scene_config))
            self.sim.stop()
        except Exception:
            self._clear_stage()
            raise

    def restore_scene(self, state: dict[str, Any]) -> None:
        from omnigibson.utils.python_utils import recursively_convert_to_torch

        self.env.scene.load_state(recursively_convert_to_torch(deepcopy(state)), serialized=False)

    def restore_sleep_state(self, state: dict[str, Any]) -> None:
        # EntityPrim.load_state wakes objects. Call after scene and robot pose edits.
        for name, saved in state["registry"]["object_registry"].items():
            obj = self.env.scene.object_registry("name", name)
            if saved.get("is_asleep", False):
                obj.sleep()
            else:
                obj.wake()

    def snapshot(self) -> dict[str, Any]:
        return plain(self.env.scene.dump_state(serialized=False))

    def clock(self) -> tuple[int, float]:
        return int(self.sim.current_time_step_index), float(self.sim.current_time)

    def timing(self) -> tuple[float, float, int]:
        physics_dt = float(self.sim.get_physics_dt())
        control_dt = float(self.sim.get_sim_step_dt())
        if not all(math.isfinite(value) and value > 0 for value in (physics_dt, control_dt)):
            raise ValueError("OmniGibson requires positive finite native timesteps")
        substeps = round(control_dt / physics_dt)
        if substeps < 1 or not math.isclose(physics_dt * substeps, control_dt, abs_tol=1e-7):
            raise ValueError("The OmniGibson control timestep must be a multiple of the physics timestep")
        return physics_dt, control_dt, substeps

    @contextmanager
    def playing(self) -> Iterator[None]:
        self.sim.play()
        try:
            yield
        finally:
            self.sim.pause()

    def step(self, apply_targets: Callable[[], None]) -> None:
        _, control_dt, substeps = self.timing()
        before_step, before_time = self.clock()
        with self.playing():
            apply_targets()
            self.sim.step()
            self.sim.sync_physx_to_fabric()
        after_step, after_time = self.clock()
        if after_step - before_step != substeps or not math.isclose(
            after_time - before_time, control_dt, rel_tol=0.0, abs_tol=1e-6
        ):
            raise RuntimeError("OmniGibson did not execute exactly one native control tick")

    def close(self) -> None:
        if not self._closed:
            try:
                self._clear_stage()
            finally:
                self._closed = True

    def _clear_stage(self) -> None:
        # Environment.close() is a no-op in this SDK version.
        if self._owns_stage and self.sim is not None:
            self.og.clear()
        self._owns_stage = False
        self.env = None
