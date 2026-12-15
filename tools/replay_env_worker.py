"""Run a single shared Alpha Gym environment for the local replay dashboard."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import subprocess
from contextlib import suppress
from multiprocessing.connection import Connection
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from alpha_gym import __version__, make_env
from alpha_gym.control.native import AUTOLIFE, FRANKA, CommandError, NativeControls
from alpha_gym.control.native import prepare_native_action as _action_input
from alpha_gym.control.trajectory import (
    available_skills,
    trajectory_controls,
)
from alpha_gym.envs import StepRejectedError, StepUncertainError, reset_identity
from alpha_gym.envs.cases import Case
from alpha_gym.recording.receipts import applied_action, task_state
from alpha_gym.recording.receipts import json_value as _json_value
from tools.replay_execution import run_skill, send_update
from tools.replay_take import TakeJournal, append_take_event

log = logging.getLogger(__name__)

TASK_VIEW_CAMERA = "task_topdown"
HOME_VIEW = {"panX": 0.0, "panY": 0.0, "zoom": 1.0}


def _load_archive(archive_config, options):
    from alpha_gym.simulations.isaac.mobile_push.config import load_paths
    from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import load_selected_archived_task

    case = load_selected_archived_task(load_paths(archive_config), options["instance_id"])
    digest = case.file_hashes[str(case.archive_root / "manifest.json")]
    if digest != options["archive_sha256"]:
        raise ValueError("The MobilePush archive changed after case selection.")
    return case


def _source_provenance():
    source_root = Path(__file__).resolve().parents[1]
    result = {"alphaGymVersion": __version__}
    if not (source_root / ".git").exists():
        return result
    try:
        git = ["git", "-C", str(source_root)]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2)
        workspace = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=normal"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        result.update(alphaGymRevision=revision.decode("ascii").strip(), alphaGymDirty=bool(workspace))
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def _open_environment(env_id, task_id, options):
    if env_id != "playground.autolife":
        return make_env(env_id, task=task_id, **options)
    from alpha_gym.remote.client import RemoteError

    try:
        return make_env(env_id, task=task_id, **{"reset_timeout": 300.0, **options})
    except RemoteError as error:
        if error.code in {"UNAVAILABLE", "DEADLINE_EXCEEDED"}:
            raise RuntimeError(
                f"Couldn’t reach the Autolife worker at {options['endpoint']}. "
                "Check the SSH tunnel and start the matching MobilePush worker with --keep-alive."
            ) from error
        raise


def _remote_reset_error(error):
    code = getattr(error, "code", None)
    if code == "CLIENT_UNUSABLE":
        return "Reconnect using a fresh dashboard session. Restart the remote worker if it reports a fault."
    if code == "FAILED_PRECONDITION" and "EPISODE_MISMATCH" in str(error):
        if "holds the worker lease" in str(error):
            return str(error)
        return (
            "The remote worker rejected this episode identity. Stop the owning session or restart the worker."
        )
    return None


class EnvSession:
    def __init__(self, env_id, task_id, config):
        self.env_id = env_id
        self.task_id = task_id
        self.seed = config.get("seed")
        self.recording_root = config.get("recording_root")
        self.recording_identity = config.get("recording_identity", {})
        self.source_provenance = None
        self.viewer_enabled = config.get("preview", False)
        self.require_binding = config.get("require_binding", False)
        self.recording_workspace = self.viewer_enabled or bool(config.get("initial_take_id"))
        self.take = None
        options = config.get("options", {})
        archive_config = config.get("archive_config")
        is_mobile_push = (env_id, task_id) == ("playground.autolife", "mobile_push")
        self.archive_case = (
            _load_archive(archive_config, options) if archive_config and is_mobile_push else None
        )
        self.env = _open_environment(env_id, task_id, options)
        try:
            self.camera = self.env.default_camera
            self.controls = NativeControls(self.env.action_spec.contract)
            self.agent_skills = available_skills(env_id, task_id, self.controls.contract)
            self.reset()
            if take_id := config.get("initial_take_id"):
                self.start_recording(take_id, reset=False)
        except BaseException:
            self.close()
            raise

    @property
    def state(self):
        return "ended" if self.terminated or self.truncated or self.reset_required else "ready"

    @property
    def recording(self):
        return self.take is not None and self.take.status()["state"] == "recording"

    @property
    def cameras(self):
        if self.viewer_enabled and getattr(self.env, "viewer_camera", False):
            return (TASK_VIEW_CAMERA, *self.env.camera_names)
        return self.env.camera_names

    @property
    def preview_ready(self):
        return (
            self.preview
            and self.state == "ready"
            and self.step_index == 0
            and self.camera in self.frames
            and self.camera_error is None
        )

    @property
    def viewer_mode(self):
        if self.camera == TASK_VIEW_CAMERA:
            return "native"
        if self.camera == "topdown_rgb":
            return "fixed"
        return "onboard"

    def reset(self):
        try:
            self.observation, self.info = self.env.reset(seed=self.seed)
        except RuntimeError as error:
            if message := _remote_reset_error(error):
                raise CommandError(message) from error
            raise
        self.episode_id = uuid4().hex
        self.verified_reset = _json_value(reset_identity(self.info))
        self.remote_reusable = self.info.get("remote_reusable") is True
        self.remote_lease = self.info.get("remote_lease_seconds")
        self.remote = bool(self.info.get("boot_id"))
        self.control_dt = self.info.get("control_dt")
        self.recovery = None
        self.tick_start = None
        self.diagnostics = {"stateMs": None, "frameMs": None}
        self.suspended = None
        self.controls.reset(self.observation["proprioception"], self.info)
        self.preview = self.viewer_enabled
        self.view = HOME_VIEW.copy()
        if self.viewer_enabled and getattr(self.env, "viewer_camera", False):
            self.camera = TASK_VIEW_CAMERA
        elif self.viewer_enabled and "topdown_rgb" in self.env.camera_names:
            self.camera = "topdown_rgb"
        elif self.viewer_enabled or self.camera is None:
            self.camera = self.env.default_camera
        self.camera_error = None
        self.reward = None
        self.terminated = self.truncated = self.final_hold = False
        self.reset_required = False
        self.step_index = 0
        self.frame_cache = None
        self.frames = {}
        self.notice = None

    def start_recording(self, take_id, *, reset=True):
        if self.recording_root is None:
            raise CommandError("Recording is unavailable for this session.")
        if reset:
            self.save_recording("reset")
            self.reset()
        initial = self.measured_state()
        fingerprint = json.dumps(initial, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if self.source_provenance is None:
            self.source_provenance = _source_provenance()
        identity = {
            **self.recording_identity,
            "envId": self.env_id,
            "taskId": self.task_id,
            "provenance": self.source_provenance,
            "initialMeasuredStateSha256": hashlib.sha256(fingerprint.encode("utf-8")).hexdigest(),
            "verifiedReset": self.verified_reset,
        }
        if "boot_id" in self.info:
            identity["remoteRuntime"] = {
                "bootId": self.info["boot_id"],
                "leaseSeconds": self.info.get("remote_lease_seconds"),
            }
        identity["case"] = Case.recording_request(identity)
        self.recording_workspace = True
        self.take = TakeJournal(
            self.recording_root,
            take_id,
            identity=_json_value(identity),
            initial=initial,
            action_spec=self.action_spec(),
        )

    def begin_recording(self, take_id):
        if not self.preview_ready:
            raise CommandError("Wait for the initial task preview before starting a take.")
        self.start_recording(take_id, reset=False)
        self.take.frame(self.frames[self.camera], camera=self.camera, step=0)
        self.preview = False

    def save_recording(self, reason, *, partial=False):
        if self.recording:
            if not partial and reason in ("reset", "stopped") and self.camera not in self.frames:
                self.try_render_jpeg()
            self.suspended = None
            self.take.finish(reason, partial=partial)

    def finish_episode_recording(self):
        if self.terminated or self.truncated:
            self.save_recording("terminated" if self.terminated else "truncated")

    def command(self, command):
        if not isinstance(command, dict):
            raise CommandError("Expected a live command object.")
        self.notice = None
        action = command.get("action")
        if action == "reset":
            if self.recovery == "reconnect":
                raise CommandError("Stop and reconnect to a fresh remote episode.")
            self.save_recording("reset")
            self.reset()
        elif action == "record_start":
            if self.viewer_enabled:
                raise CommandError("Use the task preview to start a take.")
            self.start_recording(command.get("takeId"))
        elif action == "record_begin":
            self.begin_recording(command.get("takeId"))
        elif action == "record_save":
            if not self.recording:
                raise CommandError("Start a take before saving it.")
            frame = self.try_render_jpeg()
            self.save_recording(command.get("reason") or "saved")
            return frame
        elif action == "camera":
            camera = command.get("camera")
            if camera not in self.cameras:
                raise CommandError("Choose a camera available in this environment.")
            self.camera = camera
            self.camera_error = None
        elif action == "camera_view":
            self.change_view(command)
        elif action == "camera_retry":
            if not self.viewer_enabled:
                raise CommandError("Camera retry is available in the task viewer.")
            self.frames.pop(self.camera, None)
            self.camera_error = None
        elif self.preview:
            raise CommandError("Start recording before moving the robot or checking the goal.")
        elif self.state == "ended":
            raise CommandError("The episode has ended. Reset it to send another action.")
        elif action == "evaluate":
            if self.recording:
                raise CommandError("Save the take before checking the MobilePush goal.")
            self.evaluate()
        elif action == "move" or action == "native":
            self.verify_motion(command)
            self.step(command)
        else:
            raise CommandError("Choose a live action, camera, reset, or terminal evaluation.")

    def change_view(self, command):
        if self.viewer_mode != "native":
            raise CommandError("This camera has a fixed viewpoint.")
        view = {key: command.get(key) for key in HOME_VIEW}
        for key, minimum, maximum in (("panX", -1, 1), ("panY", -1, 1), ("zoom", 0.65, 4)):
            value = view[key]
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                raise CommandError("The requested camera view is outside its supported range.")
        if self.view != view:
            self.view = view
            self.frames.pop(TASK_VIEW_CAMERA, None)
            self.camera_error = None

    def verify_motion(self, command):
        if self.recording_workspace and not self.recording:
            raise CommandError("Start a take before moving the robot.")
        if self.require_binding or "binding" in command:
            binding = {
                "episodeId": self.episode_id,
                "takeId": self.take.id if self.take is not None else None,
                "expectedStep": self.step_index,
            }
            if command.get("binding") != binding:
                raise CommandError("This motion belongs to an earlier episode, take or step.")

    def step(self, command, *, source=None, run_id=None):
        spec = self.env.action_spec
        native = command["action"] == "native"
        posture = self.observation["proprioception"]
        if native:
            values = _action_input(command.get("values"), spec)
        else:
            values = spec.prepare(self.controls.move(command, posture, spec, env=self.env))
        if spec.contract == AUTOLIFE:
            if (spec.low is not None and np.any(values < spec.low)) or (
                spec.high is not None and np.any(values > spec.high)
            ):
                raise CommandError(
                    "Autolife targets must stay within the native position and velocity limits."
                )
        return self.execute_tick(
            values,
            spec.contract,
            spec.frame,
            lambda: self.env.step(values),
            source=source or ("native" if native else "keyboard"),
            run_id=run_id,
            explicit_hold=native and (source != "agent" or command.get("explicitHold") is True),
        )

    def execute_tick(self, values, contract, frame, apply, *, source, run_id=None, explicit_hold=False):
        index = None
        if self.recording:
            action = {
                "values": values,
                "contract": contract,
                "frame": frame,
                "dtype": str(values.dtype),
                "shape": values.shape,
            }
            index = self.take.before_step(action, source=source, before=self.measured_state(), run_id=run_id)
        self.tick_start = monotonic()
        try:
            self.observation, reward, self.terminated, self.truncated, self.info = apply()
        except StepRejectedError as error:
            if index is not None:
                self.take.reject_step(index, str(error))
            self.reset_required = error.reset_required
            self.notice = str(error)
            if self.reset_required:
                if self.remote and "EPISODE_FINISHED" not in self.notice:
                    self.recovery = "reconnect"
                    self.notice = f"{self.notice} Stop and reconnect to a fresh remote episode."
                else:
                    self.notice = f"{self.notice} Reset to continue."
                self.save_recording("reset_required", partial=True)
            raise CommandError(self.notice) from error
        except Exception as error:
            self.reset_required = True
            self.notice = (
                str(error)
                if isinstance(error, StepUncertainError)
                else f"The outcome of the last simulator step is unknown. Reset to continue. {error}"
            )
            if self.remote:
                self.recovery = "reconnect"
                self.notice = "The remote step outcome is unknown. Stop and reconnect to a fresh episode."
            self.save_recording("uncertain_step", partial=True)
            raise CommandError(self.notice) from error
        self.diagnostics["stateMs"] = round((monotonic() - self.tick_start) * 1000, 2)
        self.step_index += 1
        self.frames.clear()
        self.notice = None
        self.final_hold = False
        self.reward = reward if self.info.get("reward_available", True) else None
        supervisor = self.info.get("supervisor", {})
        accepted = self.info.get("accepted", supervisor.get("accepted"))
        accepted = None if accepted is None else bool(accepted)
        if self.info.get("safety_violation"):
            self.notice = "The controller ended the episode after a safety violation. Reset to continue."
        elif accepted is False:
            self.notice = "The controller blocked the requested action."
        elif self.env.action_spec.contract == contract:
            self.controls.accept(values)
            self.final_hold = (
                contract == AUTOLIFE and explicit_hold and not np.any(values[values.size // 2 :])
            )
        else:
            self.controls.reset(self.observation["proprioception"], self.info)
        if index is not None:
            applied = applied_action(self.info, contract, frame)
            outcome = {
                **self.episode(),
                "accepted": accepted,
                "notice": self.notice,
                "safetyViolation": self.info.get("safety_violation"),
            }
            self.take.after_step(
                index, after=self.measured_state(), outcome=_json_value(outcome), applied=applied
            )
        return accepted is not False and not self.info.get("safety_violation", False)

    def evaluate(self):
        if self.archive_case is None:
            raise CommandError("This session has no configured MobilePush archive to evaluate.")
        if not self.final_hold:
            raise CommandError("Send a final native hold with zero velocity feedforward before evaluating.")
        from alpha_gym.benchmarks.mobile_push.evaluation import TerminalCheckPreconditionError

        try:
            report = self.env.evaluate_terminal(
                archived_task=self.archive_case, require_evaluation_ready=False
            )
        except TerminalCheckPreconditionError as error:
            raise CommandError(str(error)) from error
        success = bool(report["task_success"])
        checked_step = self.info.get("control_step", self.step_index)
        self.info = {**self.info, "success": success, "native_metrics": report}
        steps = report["terminal_check"]["simulation_steps"]
        if "control_step" in self.info:
            self.info["control_step"] += steps
        self.frames.clear()
        self.step_index += steps
        self.terminated = True
        if (
            self.take is not None
            and self.take.status()["reason"] == "saved"
            and self.take.status()["steps"] == checked_step
        ):
            try:
                append_take_event(
                    self.recording_root,
                    self.take.id,
                    {
                        "type": "post_take_diagnostic",
                        "step": checked_step,
                        "message": "MobilePush goal reached." if success else "MobilePush goal not reached.",
                        "nativeMetrics": _json_value(report),
                    },
                )
            except (OSError, ValueError):
                log.exception("Could not associate the MobilePush diagnostic with its take")

    def task(self):
        return _json_value(
            {
                "taskId": self.task_id,
                "seed": self.info.get("seed", self.seed),
                "instruction": self.observation.get("instruction"),
                "objectives": [],
                "success": self.info.get("success"),
                "notice": self.notice,
            }
        )

    def action_spec(self):
        spec = self.env.action_spec
        return _json_value(
            {
                "contract": spec.contract,
                "shape": spec.shape,
                "dtype": spec.dtype,
                "frame": spec.frame,
                "components": spec.components,
                "units": spec.units,
                "low": spec.low,
                "high": spec.high,
            }
        )

    def episode(self):
        episode = {
            "reward": self.reward,
            "success": self.info.get("success"),
            "terminated": self.terminated,
            "truncated": self.truncated,
        }
        if "control_step" in self.info:
            episode["controlStep"] = self.info["control_step"]
        if "native_metrics" in self.info:
            episode["nativeMetrics"] = self.info["native_metrics"]
        if self.reset_required:
            episode["resetRequired"] = True
        return episode

    def measured_state(self):
        state = {
            "proprioception": self.observation["proprioception"],
            "instruction": self.observation.get("instruction"),
        }
        if (
            self.controls.contract == FRANKA
            and not self.reset_required
            and callable(getattr(self.env, "robot_state", None))
        ):
            state["robotStates"] = {arm: self.env.robot_state(arm) for arm in ("left", "right")}
        state.update(task_state(self.info))
        for clock in ("control_step", "physics_step", "sim_time"):
            if clock in self.info:
                state[clock] = self.info[clock]
        return _json_value(state)

    def agent_observation(self, *, planning=False, camera=None):
        result = self.metadata()
        result["camera"] = camera if camera is not None else self.camera
        result["observation"] = self.measured_state()
        if "robotStates" in result["observation"]:
            result["robotStates"] = result["observation"]["robotStates"]
        if planning:
            result["trajectoryControls"] = _json_value(trajectory_controls(self))
            geometry = self.simulation_geometry()
            if geometry:
                result["privilegedSimulation"] = _json_value(geometry)
        return result

    def simulation_geometry(self):
        read = getattr(self.env, "simulation_geometry", None)
        if read is None or self.reset_required:
            return {}
        try:
            geometry = read()
            if self.archive_case is not None:
                objects = self.archive_case.goal_scene["state"]["registry"]["object_registry"]
                targets = self.archive_case.metadata["goal_checked_objects"]
                geometry["goalObjectPositionsM"] = {
                    name: objects[name]["root_link"]["pos"] for name in targets
                }
            return geometry
        except (RuntimeError, KeyError, ValueError) as error:
            log.warning("Privileged simulator geometry unavailable: %s", error)
            return {}

    def metadata(self):
        hold = self.controls.hold(self.observation["proprioception"], self.env.action_spec)
        return _json_value(
            {
                "controls": self.controls.describe(),
                "actionSpec": self.action_spec(),
                **({"holdAction": hold} if hold is not None else {}),
                "cameras": self.cameras,
                "camera": self.camera,
                **({"cameraError": self.camera_error} if self.camera_error is not None else {}),
                "remoteReusable": self.remote_reusable,
                "remoteLeaseSeconds": self.remote_lease,
                "episodeId": self.episode_id,
                "step": self.step_index,
                "diagnostics": self.diagnostics,
                "recovery": self.recovery,
                "episode": self.episode(),
                "recording": self.take.status() if self.take is not None else None,
                "agentSkills": self.agent_skills,
                **(
                    {
                        "preview": self.preview,
                        **(
                            {"verifiedReset": self.verified_reset, "alphaGymVersion": __version__}
                            if self.preview
                            else {}
                        ),
                        "previewReady": self.preview_ready,
                        "viewer": {"mode": self.viewer_mode, "view": self.view},
                    }
                    if self.viewer_enabled
                    else {}
                ),
                "canEvaluate": (
                    self.archive_case is not None
                    and self.final_hold
                    and self.state == "ready"
                    and not self.recording
                    and not self.preview
                ),
            }
        )

    def render_jpeg(self, camera=None):
        selected = self.camera if camera is None else camera
        if self.reset_required:
            return None
        if selected is None:
            if self.viewer_enabled:
                self.camera_error = (
                    "Start the Autolife worker with --topdown-camera to view the task."
                    if self.controls.contract == AUTOLIFE
                    else "This environment did not provide a camera for the task preview."
                )
            return None
        if selected not in self.cameras:
            raise CommandError("Choose a camera available in this environment.")
        if selected in self.frames:
            frame = self.frames[selected]
            self.frame_cache = selected, self.step_index, frame
            return frame
        from PIL import Image

        try:
            view = self.view
            observation = (
                self.env.render_view(view["panX"], view["panY"], view["zoom"])
                if selected == TASK_VIEW_CAMERA
                else self.env.render(selected)
            )
            image = Image.fromarray(observation["rgb"]).convert("RGB")
            image.thumbnail((960, 960))
            with io.BytesIO() as output:
                image.save(output, format="JPEG", quality=85)
                frame = output.getvalue()
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as error:
            if self.viewer_enabled:
                if camera is not None:
                    raise CommandError("The requested camera frame is unavailable.") from error
                log.warning("Task viewer camera unavailable: %s", error)
                self.camera_error = "The task camera frame is unavailable. Use Retry camera."
                return None
            if self.controls.contract != AUTOLIFE:
                raise
            from alpha_gym.remote.client import RemoteError

            if (
                not isinstance(error, RemoteError)
                or error.code != "UNAVAILABLE"
                or not str(error).startswith("UNAVAILABLE: CAMERA_FRAME_UNAVAILABLE:")
            ):
                raise
            if selected == self.camera:
                self.camera = None
                self.camera_error = "Isaac did not return a fresh RGB image."
            return None
        self.frame_cache = selected, self.step_index, frame
        self.frames[selected] = frame
        if selected == self.camera:
            if self.tick_start is not None:
                self.diagnostics["frameMs"] = round((monotonic() - self.tick_start) * 1000, 2)
                self.tick_start = None
            self.camera_error = None
        if self.recording:
            self.take.frame(frame, camera=selected)
        return frame

    def try_render_jpeg(self):
        try:
            return self.render_jpeg()
        except (OSError, RuntimeError, ValueError) as error:
            log.warning("Could not capture the dashboard camera frame: %s", error)
            self.camera_error = "The latest camera frame was unavailable. Confirmed steps are available."
            return None

    def close(self, reason="stopped", *, partial=False):
        try:
            self.save_recording(reason, partial=partial)
        finally:
            self.env.close()


def _run_worker(connection, env_id, task_id, config):
    session = None
    close_reason, partial = "stopped", False
    try:
        session = EnvSession(env_id, task_id, config)
        initial_frame = session.try_render_jpeg() if session.viewer_enabled else session.render_jpeg()
        send_update(connection, session, initial_frame)
        while (command := connection.recv()) is not None:
            action = command.get("action") if isinstance(command, dict) else None
            if action == "cancel_agent":
                continue
            if action == "agent_skill":
                if run_skill(connection, session, command, clock=monotonic):
                    break
                continue
            request_id = command.get("requestId") if isinstance(command, dict) else None
            event = {"kind": "complete", "requestId": request_id} if request_id is not None else None
            try:
                if action == "agent_observe":
                    requested_camera = command.get("camera")
                    camera = session.camera if requested_camera is None else requested_camera
                    if camera is not None and camera not in session.cameras:
                        raise CommandError("Choose a camera available in this environment.")
                    frame = None
                    if camera is not None:
                        try:
                            frame = session.render_jpeg(camera)
                        except (CommandError, RuntimeError):
                            if requested_camera is not None:
                                raise CommandError("The requested camera frame is unavailable.") from None
                    if event is not None:
                        event["result"] = session.agent_observation(planning=True, camera=camera)
                else:
                    frame = session.command(command)
                    if action not in ("record_save", "record_begin"):
                        frame = (
                            session.try_render_jpeg()
                            if session.viewer_enabled or session.state == "ended"
                            else session.render_jpeg()
                        )
            except CommandError as error:
                session.notice = str(error)
                frame = None
                if event is not None:
                    event["error"] = str(error)
            session.finish_episode_recording()
            send_update(connection, session, frame, event=event)
    except (EOFError, BrokenPipeError):
        close_reason, partial = "worker_disconnected", True
    except Exception as error:
        close_reason, partial = "worker_error", True
        log.exception("Live environment %s/%s failed", env_id, task_id)
        with suppress(OSError):
            connection.send(("error", None, str(error) or "Could not run this environment.", None, {}))
    finally:
        try:
            if session is not None:
                session.close(close_reason, partial=partial)
        finally:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor", type=int)
    parser.add_argument("env_id")
    parser.add_argument("task_id")
    parser.add_argument("config", type=json.loads)
    args = parser.parse_args()
    _run_worker(Connection(args.descriptor), args.env_id, args.task_id, args.config)


if __name__ == "__main__":
    main()
