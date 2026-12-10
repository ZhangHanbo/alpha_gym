"""Interactive PyBullet benchmark worker for the local replay dashboard."""

from __future__ import annotations

import argparse
import io
import json
import logging
from contextlib import suppress
from functools import lru_cache
from multiprocessing.connection import Connection

ARMS = ("left", "right")
_EE_STEP_M = 0.0125
_COMPOSITION = "dual-franka-composition"
_FLEXIV = "dual-flexiv-t08"
_SPLIT_LABELS = {
    "train": "Training",
    "validation": "Validation",
    "test_id": "In-distribution",
    "test_composition": "Held-out compositions",
    "test_paraphrase": "Paraphrases",
    "test_semantic": "Semantic macros",
    "test_visual": "Visual shift",
}
_T08_OBJECTIVES = {
    "in(plate_0,open_tray)": "Place the plate in the open tray",
    "in(bowl_0,open_bin)": "Place the bowl in the open bin",
    "in(mug_0,drawer)": "Place the mug in the drawer",
    "closed(drawer)": "Close the drawer after placing the mug",
    "objects_above_table": "Keep all three objects above the table",
}
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _composition_plans():
    from alpha_gym.benchmarks.causal_dual_franka_composition.plans import build_episode_plans

    return {plan.task_id: plan for plan in build_episode_plans(train_replicas=1, eval_replicas=1)}


def profiles() -> list[dict]:
    """Discover live task choices from the installed benchmark catalog."""
    from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.spec import (
        TASK_ID as FLEXIV_TASK,
    )
    from alpha_gym.benchmarks.causal_dual_franka.spec import TASK_ID as FRANKA_TASK

    franka = {"id": "dual-franka", "label": "Dual Franka Panda"}
    flexiv = {"id": "dual-flexiv", "label": "Dual Flexiv R1 + UMI3"}
    catalog = (
        (
            "dual-franka",
            "Franka tabletop",
            franka,
            [
                {"id": FRANKA_TASK, "label": "Cross-table block placement"},
            ],
        ),
        (
            _COMPOSITION,
            "Franka composition",
            franka,
            [
                {"id": plan.task_id, "label": plan.task_name_en, "group": _SPLIT_LABELS[plan.split]}
                for plan in _composition_plans().values()
            ],
        ),
        (
            _FLEXIV,
            "Flexiv tabletop rearrangement",
            flexiv,
            [
                {"id": FLEXIV_TASK, "label": "T08: Plate, bowl, and mug rearrangement"},
            ],
        ),
    )
    return [
        {
            "id": key,
            "label": label,
            "robot": robot,
            "base": False,
            "ee": True,
            "joint": False,
            "arms": list(ARMS),
            "tasks": tasks,
        }
        for key, label, robot, tasks in catalog
    ]


def _make_composition(task_id: str, seed: int):
    from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
    from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
    from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
        make_composition_scene,
        move_task,
        select_objects,
    )

    plan = _composition_plans()[task_id]
    scene_seed = seed or plan.scene_seed
    scene = make_composition_scene(scene_seed, domain=plan.scene_domain)
    selections = select_objects(scene, plan.program, expert_seed=plan.expert_seed)
    next_slot = [0, 0, 0]
    objectives = []
    for clause, selected in zip(plan.program.clauses, selections, strict=True):
        for object_id in selected:
            task = move_task(scene, object_id, clause.target, target_slot=next_slot[clause.target])
            next_slot[clause.target] += 1
            label = task.instruction.capitalize()
            if clause.family == "any_color":
                label = f"For this seeded plan, {task.instruction}"
            objectives.append((task, label))
    runtime = CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config())
    return runtime, scene_seed, plan.task_name_en, objectives


class BenchmarkSession:
    """Expose one live Runtime V2 task through Cartesian dashboard commands."""

    def __init__(self, profile: str, task_id: str, seed: int):
        import numpy as np

        from alpha_gym.benchmarks import make_runtime
        from alpha_gym.benchmarks.causal_dual_franka.scene import COLOR_NAMES

        profile_config = next((entry for entry in profiles() if entry["id"] == profile), None)
        if profile_config is None or not any(task_id == item["id"] for item in profile_config["tasks"]):
            raise ValueError("Unknown task for the selected benchmark.")

        self.np = np
        self.task_id = task_id
        self.seed = seed
        self.is_flexiv = profile == _FLEXIV
        self.is_composition = profile == _COMPOSITION
        self._goals = []
        if self.is_composition:
            self.runtime, self.seed, self.instruction, self._goals = _make_composition(task_id, seed)
        else:
            _, self.runtime = make_runtime(task_id, seed=seed)
            if self.is_flexiv:
                self.instruction = self.runtime.scene.instruction_en + " Close the drawer afterwards."
            else:
                task = self.runtime.task
                color, rank = divmod(task.semantic_object_id, 3)
                size = ("largest", "medium", "smallest")[rank]
                regions = ("left", "center", "right")
                source, target = regions[task.source_id], regions[task.target_id]
                self.instruction = (
                    f"Move the {size} {COLOR_NAMES[color]} block from the {source} source "
                    f"to the {target} target zone."
                )
                self._goals = [(task, self.instruction)]
        try:
            self.reset()
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        self.runtime.reset(seed=self.seed)
        self._max_width_m = self.runtime.config.gripper_max_width_m if self.is_flexiv else 0.08
        self.grippers = {
            arm: float(self.np.clip(self.runtime.robot_state(arm).gripper_width_m / self._max_width_m, 0, 1))
            for arm in ARMS
        }
        self._active_goal = -1
        self.notice = None
        self.ended = False
        self._update_goals()

    def _update_goals(self, *, native_success: bool = False) -> None:
        if self.is_flexiv:
            predicates = {key: bool(value) for key, value in self.runtime.goal_predicates().items()}
            predicates["closed(drawer)"] &= predicates["in(mug_0,drawer)"]
            self.objectives = [
                {"label": label, "done": predicates[key]} for key, label in _T08_OBJECTIVES.items()
            ]
        else:
            # Inspect the goals without resetting the active task's placement tracker.
            completed = 0
            for task, _ in self._goals:
                done = self.runtime.task_succeeded(task) if self.is_composition else native_success
                if not done:
                    break
                completed += 1
            active = min(completed, len(self._goals) - 1)
            if active != self._active_goal:
                self.runtime.begin_segment(self._goals[active][0])
                for arm in ARMS:
                    self.runtime.set_allowed_contact(arm, True)
                self._active_goal = active
            self.objectives = [
                {"label": label, "done": index < completed} for index, (_, label) in enumerate(self._goals)
            ]
        self.success = all(objective["done"] for objective in self.objectives)

    def _action(self, arm: str, delta):
        from alpha_gym.simulations.runtime_v2 import ActionCommand

        if self.is_flexiv:
            from alpha_gym.simulations.pybullet.flexiv_umi_action import (
                ARM_DIM,
                ARM_ORDER,
                hold_umi_action,
                quat_wxyz_to_matrix,
            )

            hold = hold_umi_action(
                right_gripper_normalized=self.grippers["right"],
                left_gripper_normalized=self.grippers["left"],
            )
            offset = ARM_DIM * ARM_ORDER.index(arm)
            orientation = self.runtime.robot_state(arm).ee_pose_wxyz[3:]
            delta = quat_wxyz_to_matrix(orientation).T @ delta
        else:
            from alpha_gym.simulations.pybullet.action import hold_action

            hold = hold_action(
                self.grippers["left"] * self._max_width_m,
                self.grippers["right"] * self._max_width_m,
            )
            offset = 7 * ARMS.index(arm)
        values = hold.values.copy()
        values[offset : offset + 3] = delta
        return ActionCommand(values, hold.contract, hold.frame)

    def command(self, command: dict) -> None:
        action = command["action"]
        if action == "reset":
            self.reset()
            return
        arm = command.get("arm", "left")
        if arm not in ARMS or action not in {"move", "ee", "gripper"}:
            raise ValueError("Use end-effector and gripper controls for the left or right arm.")
        delta = self.np.asarray(command.get("ee", (0, 0, 0)), dtype=float)
        if action == "ee":
            delta["xyz".index(command["axis"])] = command["direction"]
        delta *= _EE_STEP_M / max(1.0, float(self.np.linalg.norm(delta)))
        grip = command.get("open") if action == "gripper" else command.get("gripper")
        previous_grip = self.grippers[arm]
        self.notice = None
        if grip is not None:
            self.grippers[arm] = float(grip)

        for index in range(4 if grip is not None else 1):
            result = self.runtime.step(self._action(arm, delta))
            info = result.info
            if self.is_flexiv:
                accepted = info["accepted"]
                if not accepted:
                    self.notice = "Move blocked. A Flexiv arm could not reach the requested pose."
            else:
                supervisor = info["supervisor"]
                accepted = supervisor["accepted"]
                if not accepted:
                    event = next(iter(supervisor["safety_events"]), {})
                    reason = event.get("code", "SAFETY_REJECT")
                    self.notice = f"Move blocked by the Franka safety controller ({reason})."
            if info.get("safety_violation", False):
                self.notice = "The Franka episode ended after a safety violation. Reset to continue."
            else:
                self._update_goals(native_success=bool(info["success"]))
            self.ended = self.success or result.terminated or result.truncated
            if not accepted and index == 0:
                self.grippers[arm] = previous_grip
            if self.ended or not accepted:
                break
            delta.fill(0)

    def metadata(self) -> dict:
        return {
            "taskId": self.task_id,
            "seed": self.seed,
            "instruction": self.instruction,
            "objectives": self.objectives,
            "success": self.success,
            "notice": self.notice,
        }

    def render_jpeg(self) -> bytes:
        from PIL import Image, ImageDraw

        frame = self.runtime.render("base_0_rgb")
        image = Image.fromarray(frame.rgb)
        if self._goals and not self.success:
            task, _ = self._goals[self._active_goal]
            view = self.np.linalg.inv(frame.extrinsics_world_from_camera)
            draw = ImageDraw.Draw(image)
            for position, color in (
                (self.runtime.entity_state(task.object_name).pose_wxyz[:3], "#9cfbff"),
                (task.target_position, "#ffd673"),
            ):
                x, y, z, _ = view @ self.np.append(position, 1.0)
                if z >= 0:
                    continue
                u, v, _ = frame.intrinsics @ self.np.array((-x / z, y / z, 1.0))
                radius = max(7, image.width // 48)
                bounds = (u - radius, v - radius, u + radius, v + radius)
                draw.ellipse(bounds, outline="#161e27", width=4)
                draw.ellipse(bounds, outline=color, width=2)
        image.thumbnail((640, 640))
        with io.BytesIO() as output:
            image.save(output, format="JPEG", quality=85)
            return output.getvalue()

    def close(self) -> None:
        self.runtime.close()


def _run_worker(connection: Connection, profile: str, seed: int, control_mode: str, task_id: str) -> None:
    session = None
    try:
        if control_mode != "ee":
            raise ValueError("Select end-effector control for this benchmark.")
        session = BenchmarkSession(profile, task_id, seed)
        while True:
            state = "ended" if session.ended else "ready"
            connection.send((state, session.render_jpeg(), None, session.metadata()))
            command = connection.recv()
            if command is None:
                break
            session.command(command)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        log.exception("Live benchmark %s failed", profile)
        with suppress(OSError):
            connection.send(("error", None, str(error) or "The benchmark did not produce a frame."))
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", action="store_true", help="list available benchmark profiles")
    parser.add_argument("descriptor", type=int, nargs="?")
    parser.add_argument("profile", nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("control_mode", nargs="?")
    parser.add_argument("task_id", nargs="?")
    args = parser.parse_args()
    if args.profiles:
        print(json.dumps(profiles(), separators=(",", ":")))
    elif None in (args.descriptor, args.profile, args.seed, args.control_mode, args.task_id):
        parser.error("provide descriptor, profile, seed, control_mode, and task_id")
    else:
        _run_worker(Connection(args.descriptor), args.profile, args.seed, args.control_mode, args.task_id)


if __name__ == "__main__":
    main()
