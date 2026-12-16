"""Public-only LIBERO OSC skills. No simulator handles or task identities."""

from __future__ import annotations

import math

import numpy as np

from .libero_vision import locate

TOOLS = ("open", "carry", "locate", "move_to_pose", "set_gripper")
_DOWN = [0.0, 1.0, 0.0, 0.0]
_SIDE = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]


class Libero:
    """Single-arm motions in the public world frame, metres and wxyz quaternions."""

    def __init__(self, ctx):
        self.ctx = ctx

    def execute(self, tool, **args):
        if tool not in TOOLS:
            return dict(status="unsupported", reason="unknown_tool")
        return getattr(self, tool)(**args)

    def locate(self, query, use_segment=False):
        camera = self.ctx.obs["cameras"]["agentview"]
        if self.ctx.profile == "benchmark_rgb" and not use_segment:
            from .libero_rgb import predict

            return predict(camera["rgb"], query)
        if self.ctx.profile != "robot_rgbd":
            return dict(status="unsupported", reason="requires_calibrated_depth")
        if not use_segment:
            return locate(camera, query)
        if query not in ("bowl", "plate") or not self.ctx.has("segment"):
            return dict(status="unsupported", reason="segmentation_unavailable")
        result = self.ctx.call("segment", camera="agentview", prompt=query)
        if result["status"] != "success":
            return result
        masks = result["masks"]
        scores = np.asarray(result["scores"])
        if scores.shape != (len(masks),) or not len(masks) or not np.isfinite(scores).all():
            return dict(status="uncertain", reason="no_usable_masks")
        ranking = np.argsort(-scores, kind="stable")
        index = int(ranking[0])
        if len(masks) > 1 and scores[index] - scores[ranking[1]] < 0.05:
            return dict(status="uncertain", reason="ambiguous_masks")
        estimate = locate(camera, query, mask=np.asarray(masks[index], dtype=bool))
        return dict(estimate, selected_mask=index, score=float(scores[index]))

    @property
    def _state(self):
        return self.ctx.obs["proprioception"]

    def _servo(self, position, quaternion_wxyz, grip, max_steps, step_m, hold=False):
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        position = np.asarray(position, dtype=float)
        q = np.asarray(quaternion_wxyz, dtype=float)
        if (
            position.shape != (3,)
            or not np.isfinite(position).all()
            or q.shape != (4,)
            or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-5)
            or grip not in ("open", "closed")
            or type(max_steps) is not int
            or not 1 <= max_steps <= 60
            or not 0 < step_m <= 0.05
        ):
            return dict(status="refused", reason="invalid_servo_target")
        goal = Rotation.from_quat(q[[1, 2, 3, 0]])
        for tick in range(max_steps + 1):
            state = self._state
            delta = position - state["robot0_eef_pos"]
            attitude = Rotation.from_quat(state["robot0_eef_quat"])
            rotation = (goal * attitude.inv()).as_rotvec()
            distance = float(np.linalg.norm(delta))
            angle = float(np.linalg.norm(rotation))
            if tick == max_steps or (not hold and distance < 0.0035 and angle < 0.023):
                break
            # Native OSC_POSE uses 5 cm and 0.5 rad per unit command.
            action = np.r_[
                np.clip(1.8 * delta, -step_m, step_m) / 0.05,
                np.clip(1.55 * rotation, -0.29, 0.29) / 0.5,
                -1 if grip == "open" else 1,
            ]
            self.ctx.step(action)
        left, right = state["robot0_gripper_qpos"]
        measurements = dict(distance_m=distance, angle_rad=angle, gripper_width_m=float(left - right))
        if distance > 0.015 or angle > 0.06:
            return dict(status="failed", reason="tracking_error", measurements=measurements)
        return dict(status="success", measurements=measurements, collision_scope="none")

    def move_to_pose(self, position, quaternion_wxyz, grip="open", max_steps=42, step_m=0.035):
        return self._servo(position, quaternion_wxyz, grip, max_steps, step_m)

    def set_gripper(self, grip, max_steps=10):
        state = self._state
        position = state["robot0_eef_pos"]
        q = np.roll(state["robot0_eef_quat"], 1)
        result = self._servo(position, q, grip, max_steps, 0.016, hold=True)
        if result["status"] == "success":
            width = result["measurements"]["gripper_width_m"]
            if (grip == "open" and width < 0.07) or (grip == "closed" and width > 0.07):
                return dict(result, status="failed", reason="no_gripper_convergence")
        return result

    def _run(self, orientation, stages):
        for name, position, grip, steps, speed in stages:
            if position is None:
                result = self.ctx.call("set_gripper", grip=grip, max_steps=steps)
            else:
                result = self.ctx.call(
                    "move_to_pose",
                    position=position.tolist(),
                    quaternion_wxyz=orientation,
                    grip=grip,
                    max_steps=steps,
                    step_m=speed,
                )
            if result["status"] != "success":
                return dict(result, stage=name)
        # Converged poses do not establish the relation. The environment may
        # have ended inside a child call, in which case the host owns the verdict.
        return dict(status="uncertain", stage="verify", reason="effect_not_confirmed")

    def open(self, object="middle drawer"):
        instruction = self.ctx.obs["instruction"].lower()
        if object != "middle drawer" or not all(t in instruction for t in ("open", "middle", "drawer")):
            return dict(status="unsupported", reason="instruction")
        handle = self.ctx.call("locate", query=object)
        if handle["status"] != "success":
            return handle
        point = np.asarray(handle["position"])
        return self._run(
            _SIDE,
            [
                ("orient", point + [0, 0.133, 0.061], "open", 42, 0.035),
                ("align", point + [0, 0.054, 0], "open", 42, 0.035),
                ("approach", point + [0, -0.005, 0], "open", 42, 0.016),
                ("close", None, "closed", 8, 0),
                ("pull", point + [0, 0.18, 0], "closed", 60, 0.014),
            ],
        )

    def carry(self, object="bowl", target="plate", use_segment=False):
        instruction = self.ctx.obs["instruction"].lower()
        if (object, target) != ("bowl", "plate") or not all(t in instruction for t in (object, target)):
            return dict(status="unsupported", reason="instruction")
        bowl = self.ctx.call("locate", query=object, use_segment=use_segment)
        if bowl["status"] != "success":
            return bowl
        plate = self.ctx.call("locate", query=target, use_segment=use_segment)
        if plate["status"] != "success":
            return plate
        # Pinch the positive Y rim. Preserve its offset from the centre when
        # placing, rather than aligning the fingers with the plate centre.
        rim = [0, 0.044, 0]
        pick = np.asarray(bowl["position"]) + rim - [0, 0, 0.026]
        place = np.asarray(plate["position"]) + rim
        return self._run(
            _DOWN,
            [
                ("approach", pick + [0, 0, 0.128], "open", 42, 0.035),
                ("align", pick + [0, 0, 0.043], "open", 42, 0.035),
                ("descend", pick, "open", 42, 0.016),
                ("close", None, "closed", 10, 0),
                ("lift", pick + [0, 0, 0.129], "closed", 42, 0.021),
                ("transport", place + [0, 0, 0.129], "closed", 42, 0.021),
                ("lower", place + [0, 0, 0.051], "closed", 42, 0.021),
                ("release", None, "open", 12, 0),
                ("retreat", place + [0, 0, 0.18], "open", 42, 0.035),
            ],
        )
