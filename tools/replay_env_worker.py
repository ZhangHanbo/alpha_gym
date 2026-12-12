"""Run a single shared Alpha Gym environment for the local replay dashboard."""

from __future__ import annotations

import argparse
import io
import json
import logging
from contextlib import suppress
from math import isfinite, prod
from multiprocessing.connection import Connection

import numpy as np

from alpha_gym import make_env
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY, decode_joint_command
from alpha_gym.simulations.pybullet.action import decode_action
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.pybullet.flexiv_umi_action import decode_umi_action
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError
from tools.replay_env_controls import AUTOLIFE, FLEXIV, FRANKA, CommandError, NativeControls

log = logging.getLogger(__name__)


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return None if isinstance(value, float) and not isfinite(value) else value


def _load_archive(archive_config, options):
    from alpha_gym.simulations.isaac.mobile_push.config import load_paths
    from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import load_selected_archived_task

    case = load_selected_archived_task(load_paths(archive_config), options["instance_id"])
    digest = case.file_hashes[str(case.archive_root / "manifest.json")]
    if digest != options["archive_sha256"]:
        raise ValueError("The MobilePush archive changed after case selection.")
    return case


def _action_input(values, spec):
    try:
        items = np.asarray(values, dtype=object)
        if not all(type(item) in (float, int) for item in items.flat):
            raise ValueError
        array = np.asarray(values)
        if array.shape == (prod(spec.shape),):
            array = array.reshape(spec.shape)
        action = spec.prepare(array)
    except (ValueError, TypeError, OverflowError) as error:
        raise CommandError(f"Provide finite numeric values with shape {spec.shape}.") from error
    try:
        if spec.contract == FRANKA:
            decode_action(action)
        elif spec.contract == FLEXIV:
            decode_umi_action(action)
        elif spec.contract in (JOINT_POSITION, JOINT_VELOCITY):
            decode_joint_command(
                ActionCommand(action, spec.contract, "joint"),
                maximum_force_n=DualFrankaConfig().max_gripper_force_n,
            )
    except RuntimeContractError as error:
        raise CommandError(str(error)) from error
    return action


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


class EnvSession:
    def __init__(self, env_id, task_id, config):
        self.task_id = task_id
        self.seed = config.get("seed")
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
            self.reset()
        except BaseException:
            self.close()
            raise

    @property
    def state(self):
        return "ended" if self.terminated or self.truncated else "ready"

    def reset(self):
        self.observation, self.info = self.env.reset(seed=self.seed)
        self.remote_reusable = self.info.get("remote_reusable") is True
        self.controls.reset(self.observation["proprioception"], self.info)
        if self.camera is None:
            self.camera = self.env.default_camera
        self.camera_error = None
        self.reward = None
        self.terminated = self.truncated = self.final_hold = False
        self.notice = None

    def command(self, command):
        if not isinstance(command, dict):
            raise CommandError("Expected a live command object.")
        self.notice = None
        action = command.get("action")
        if action == "reset":
            self.reset()
        elif action == "camera":
            camera = command.get("camera")
            if camera not in self.env.camera_names:
                raise CommandError("Choose a camera available in this environment.")
            self.camera = camera
            self.camera_error = None
        elif self.state == "ended":
            raise CommandError("The episode has ended. Reset it to send another action.")
        elif action == "evaluate":
            self.evaluate()
        elif action == "move" or action == "native":
            self.step(command)
        else:
            raise CommandError("Choose a live action, camera, reset, or terminal evaluation.")

    def step(self, command):
        spec = self.env.action_spec
        native = command["action"] == "native"
        posture = self.observation["proprioception"]
        if native:
            values = _action_input(command.get("values"), spec)
        else:
            values = self.controls.move(command, posture, spec)
        if spec.contract == AUTOLIFE:
            if (spec.low is not None and np.any(values < spec.low)) or (
                spec.high is not None and np.any(values > spec.high)
            ):
                raise CommandError(
                    "Autolife targets must stay within the native position and velocity limits."
                )
        self.observation, reward, self.terminated, self.truncated, self.info = self.env.step(values)
        self.final_hold = False
        self.reward = reward if self.info.get("reward_available", True) else None
        supervisor = self.info.get("supervisor", {})
        if self.info.get("safety_violation"):
            self.notice = "The controller ended the episode after a safety violation. Reset to continue."
        elif not self.info.get("accepted", supervisor.get("accepted", True)):
            self.notice = "The controller blocked the requested action."
        else:
            self.controls.accept(values)
            self.final_hold = spec.contract == AUTOLIFE and native and not np.any(values[values.size // 2 :])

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
        self.info = {**self.info, "success": success, "native_metrics": report}
        if "control_step" in self.info:
            self.info["control_step"] += report["terminal_check"]["simulation_steps"]
        self.terminated = True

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

    def metadata(self):
        spec = self.env.action_spec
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
        hold = self.controls.hold(self.observation["proprioception"], spec)
        return _json_value(
            {
                "controls": self.controls.describe(),
                "actionSpec": {
                    "contract": spec.contract,
                    "shape": spec.shape,
                    "dtype": spec.dtype,
                    "frame": spec.frame,
                    "components": spec.components,
                    "units": spec.units,
                    "low": spec.low,
                    "high": spec.high,
                },
                **({"holdAction": hold} if hold is not None else {}),
                "cameras": self.env.camera_names,
                "camera": self.camera,
                **({"cameraError": self.camera_error} if self.camera_error is not None else {}),
                "remoteReusable": self.remote_reusable,
                "episode": episode,
                "canEvaluate": self.archive_case is not None and self.final_hold and self.state == "ready",
            }
        )

    def render_jpeg(self):
        if self.camera is None:
            return None
        from PIL import Image

        try:
            rgb = self.env.render(self.camera)["rgb"]
        except RuntimeError as error:
            if self.controls.contract != AUTOLIFE:
                raise
            from alpha_gym.remote.client import RemoteError

            if (
                not isinstance(error, RemoteError)
                or error.code != "UNAVAILABLE"
                or not str(error).startswith("UNAVAILABLE: CAMERA_FRAME_UNAVAILABLE:")
            ):
                raise
            self.camera = None
            self.camera_error = "Isaac did not return a fresh RGB image."
            return None
        image = Image.fromarray(rgb).convert("RGB")
        image.thumbnail((960, 960))
        with io.BytesIO() as output:
            image.save(output, format="JPEG", quality=85)
            return output.getvalue()

    def close(self):
        self.env.close()


def _run_worker(connection, env_id, task_id, config):
    session = None
    try:
        session = EnvSession(env_id, task_id, config)
        connection.send((session.state, session.render_jpeg(), None, session.task(), session.metadata()))
        while (command := connection.recv()) is not None:
            try:
                session.command(command)
            except CommandError as error:
                session.notice = str(error)
                frame = None
            else:
                frame = session.render_jpeg()
            connection.send((session.state, frame, None, session.task(), session.metadata()))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        log.exception("Live environment %s/%s failed", env_id, task_id)
        with suppress(OSError):
            connection.send(("error", None, str(error) or "Could not run this environment.", None, {}))
    finally:
        try:
            if session is not None:
                session.close()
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
