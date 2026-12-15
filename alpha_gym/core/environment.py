"""One policy session and its native episode lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from numbers import Real
from typing import Any

from alpha_gym.core.contracts import (
    ActionSpec,
    EnvBackend,
    EnvCapabilities,
    Frame,
    Info,
    Observation,
    StepRejectedError,
    StepUncertainError,
    Transition,
)

Goal = Callable[[EnvBackend, Observation, Info], bool]


class Env:
    """One active episode with native actions and a common observation envelope."""

    def __init__(self, backend: EnvBackend, env_id: str, task_id: str, goal: Goal | None = None) -> None:
        self._backend = backend
        self.case: Any = None
        self._latest: Observation = {}
        self._goal = goal
        self.env_id, self.task_id = env_id, task_id
        self._closed = self._reset = self._finished = False

    @property
    def action_spec(self) -> ActionSpec:
        return self._backend.action_spec

    @property
    def camera_names(self) -> tuple[str, ...]:
        return self._backend.camera_names

    @property
    def default_camera(self) -> str | None:
        return self._backend.default_camera

    @property
    def capabilities(self) -> EnvCapabilities:
        """Optional operations advertised after a successful reset."""
        if not self._reset or self._closed:
            return EnvCapabilities()
        declared = getattr(self._backend, "capabilities", None)
        if isinstance(declared, EnvCapabilities):
            return declared
        return EnvCapabilities(viewer_camera=bool(getattr(self._backend, "viewer_camera", False)))

    def describe(self) -> dict[str, Any]:
        """Inspect the attached configuration without starting or stepping it."""
        from alpha_gym.envs import describe

        spec = self.action_spec
        return {
            **describe(self.env_id),
            "task_id": self.task_id,
            "camera_names": self.camera_names,
            "action_spec": {
                "contract": spec.contract,
                "shape": spec.shape,
                "frame": spec.frame,
                "components": spec.components,
                "units": spec.units,
                "dtype": spec.dtype,
                "low": None if spec.low is None else spec.low.tolist(),
                "high": None if spec.high is None else spec.high.tolist(),
            },
            "capabilities": asdict(self.capabilities),
            "active": self._reset and not self._closed and not self._finished,
        }

    def observe(self) -> Observation:
        """Read the last confirmed public sensor snapshot without a control tick."""
        self._require_reset()
        return deepcopy(self._latest)

    def _require_reset(self) -> None:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if not self._reset:
            raise RuntimeError("Reset the environment before interacting with the episode")

    def _info(self, info: Info) -> Info:
        result = {"success": None, **info, "env_id": self.env_id, "task_id": self.task_id}
        if self.case is not None:
            result.update(protocol_id=self.case.protocol_id, manifest_sha256=self.case.manifest_sha256)
        return result

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed must be a nonnegative integer or None")
        selected = self.case
        if self.case is not None and self.case.seed is not None:
            if (
                seed is not None
                and seed != self.case.seed
                and (self.case.protocol_id or self.task_id.startswith("composition/"))
            ):
                raise ValueError("Cannot override the selected case's frozen seed")
            if seed is None:
                seed = self.case.seed
            elif seed != self.case.seed:
                # A new exploratory reset needs its own portable identity.
                from alpha_gym.core.cases import resolve_case

                selected = resolve_case(
                    self.env_id,
                    task=self.task_id,
                    split=self.case.split,
                    instance=self.case.instance,
                    seed=seed,
                    **self.case.options,
                ).bind(**self.case._runtime)
        self._reset = False
        observation, info = self._backend.reset(seed=seed)
        self.case = selected
        self._latest = observation
        self._reset = True
        self._finished = False
        return observation, self._info(info)

    def step(self, action: Any) -> Transition:
        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has ended. Reset before stepping again")
        try:
            prepared = self.action_spec.prepare(action)
        except (TypeError, ValueError) as error:
            raise StepRejectedError(str(error)) from error
        return self._apply_step(lambda: self._backend.step(prepared))

    def _apply_step(self, apply: Callable[[], Transition]) -> Transition:
        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has ended. Reset before stepping again")
        self._reset = False
        try:
            transition = apply()
        except StepRejectedError as error:
            self._reset = not error.reset_required
            raise
        except StepUncertainError:
            raise
        except Exception as error:
            raise StepUncertainError(
                f"Simulator step outcome is unknown. Reset to continue. {error}"
            ) from error

        try:
            result = self._finish_transition(transition)
        except Exception as error:
            raise StepUncertainError(
                f"Simulator step result could not be confirmed. Reset to continue. {error}"
            ) from error
        self._reset = True
        return result

    def _finish_transition(self, transition: Transition) -> Transition:
        observation, reward, terminated, truncated, info = transition
        if self._goal is not None:
            # Use a free-play backend for authored goals. Native termination
            # can signal a safety failure and always takes precedence.
            success = not terminated and bool(self._goal(self._backend, observation, info))
            info = {**info, "success": success}
            terminated = terminated or success
        self._latest = observation
        self._finished = bool(terminated or truncated)
        return observation, float(reward), bool(terminated), bool(truncated), self._info(info)

    def render(self, camera: str | None = None) -> Frame:
        self._require_reset()
        selected = self.default_camera if camera is None else camera
        if selected is None:
            raise NotImplementedError("This environment has no renderable camera")
        if selected not in self.camera_names:
            raise ValueError(f"Unknown camera {selected!r}. Available cameras: {self.camera_names}")
        return self._backend.render(selected)

    @property
    def viewer_camera(self) -> bool:
        """Whether the reset environment exposes a movable overhead view."""
        return self.capabilities.viewer_camera

    def render_view(self, pan_x: float = 0.0, pan_y: float = 0.0, zoom: float = 1.0) -> Frame:
        """Render a separate overhead view without stepping or choosing a policy camera.

        Pan is measured in half-widths and half-heights of the initial view
        and positive coordinates move the camera right and up.
        """
        self._require_reset()
        if not self.viewer_camera:
            raise NotImplementedError(f"{self.env_id} has no movable overhead view")
        parameters = (pan_x, pan_y, zoom)
        if not all(isinstance(value, Real) and not isinstance(value, bool) for value in parameters) or not (
            -1 <= pan_x <= 1 and -1 <= pan_y <= 1 and 0.65 <= zoom <= 4
        ):
            raise ValueError("Viewer pan must be in [-1, 1] and zoom in [0.65, 4]")
        render = getattr(self._backend, "render_view")
        return render(*map(float, parameters))

    def robot_state(self, name: str) -> dict[str, Any]:
        """Read measured robot state without advancing the episode, where supported."""

        self._require_reset()
        read = getattr(self._backend, "robot_state", None)
        if read is None:
            raise NotImplementedError(f"{self.env_id} does not expose named robot measurements")
        return read(name)

    def simulation_geometry(self) -> dict[str, Any]:
        """Read optional privileged task and object geometry without stepping."""
        self._require_reset()
        read = getattr(self._backend, "simulation_geometry", None)
        return {} if read is None else read()

    @property
    def mobile_control_spec(self) -> dict[str, Any]:
        """Describe calibrated controls and measured arms for a mobile robot."""

        self._require_reset()
        spec = getattr(self._backend, "mobile_control_spec", None)
        if spec is None:
            raise NotImplementedError(f"{self.env_id} does not expose metric mobile controls")
        return spec

    def encode_mobile_action(
        self,
        *,
        arm=None,
        translation_m=None,
        rotation_rad=None,
        base_delta=None,
        gripper_widths=None,
        torso_delta_m=None,
    ):
        """Encode one native action with world-frame arm and body-frame base deltas."""

        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has ended. Reset before encoding another action")
        encode = getattr(self._backend, "encode_mobile_action", None)
        if encode is None:
            raise NotImplementedError(f"{self.env_id} does not expose metric mobile controls")
        torso = {} if torso_delta_m is None else {"torso_delta_m": torso_delta_m}
        return self.action_spec.prepare(
            encode(
                arm=arm,
                translation_m=translation_m,
                rotation_rad=rotation_rad,
                base_delta=base_delta,
                gripper_widths=gripper_widths,
                **torso,
            )
        )

    def navigation_frames(self) -> dict[str, Frame]:
        """Read additional calibrated range frames without stepping, where available."""

        self._require_reset()
        measure = getattr(self._backend, "navigation_frames", None)
        return {} if measure is None else measure()

    def check_pose_path(
        self,
        arm: str,
        position: Any,
        orientation_wxyz: Any = None,
        *,
        start_pose_wxyz: Any = None,
        other_pose_wxyz: Any = None,
    ) -> dict[str, Any]:
        """Check a native pose path without stepping, optionally placing the idle arm at a planned pose."""

        self._require_reset()
        check = getattr(self._backend, "check_pose_path", None)
        if check is None:
            raise NotImplementedError(f"{self.env_id} does not expose a native pose-path check")
        options = {} if other_pose_wxyz is None else {"other_pose_wxyz": other_pose_wxyz}
        return check(arm, position, orientation_wxyz, start_pose_wxyz=start_pose_wxyz, **options)

    def reset_task_geometry(self) -> dict[str, Any]:
        """Return trusted reset geometry for external planning and evaluation."""

        self._require_reset()
        read = getattr(self._backend, "reset_task_geometry", None)
        if read is None:
            raise NotImplementedError(f"{self.env_id} does not expose reset task geometry")
        return read()

    def replay_transfer_tick(self, command: Any, *, rate_scale: float) -> Transition:
        """Replay one historical force-aware expert tick via the configured task supervisor."""
        self._require_reset()
        apply = getattr(self._backend, "replay_transfer_tick", None)
        if not self.capabilities.configured_transfer or apply is None:
            raise NotImplementedError("This environment cannot replay configured transfer commands.")
        return self._apply_step(lambda: apply(command, rate_scale=rate_scale))

    def run_configured_transfer(self, execute_tick: Callable, report_phase: Callable) -> Any:
        """Run the existing Franka skill on this episode, instrumenting every native tick."""
        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has already ended")
        run = getattr(self._backend, "run_configured_transfer", None)
        if not self.capabilities.configured_transfer or run is None:
            raise NotImplementedError("The environment has no configured block-transfer skill.")

        def step(command, parameters, apply):
            return execute_tick(command, parameters, lambda: self._apply_step(apply))

        return run(step, report_phase)

    def evaluate_terminal(self, **options: Any) -> dict[str, Any]:
        """Run a backend's explicit terminal procedure, where supported."""

        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has already ended")
        evaluate = getattr(self._backend, "evaluate_terminal", None)
        if evaluate is None:
            raise NotImplementedError("This task has no explicit terminal procedure")
        report = evaluate(**options)
        self._finished = True
        return report

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._latest = {}
            self._backend.close()

    def __enter__(self) -> Env:
        if self._closed:
            raise RuntimeError("Environment is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
