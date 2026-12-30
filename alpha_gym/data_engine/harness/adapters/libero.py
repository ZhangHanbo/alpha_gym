"""Public-only LIBERO OSC skills. No simulator handles or task identities."""

from __future__ import annotations

import math

import numpy as np

from . import libero_insertion
from .libero_language import into_top_drawer
from .libero_service import ServiceMap
from .libero_spatial import TABLE_RELATIONS, locate_bowl, locate_rgb, relation
from .libero_vision import locate
from .service_order import ORDER

TOOLS = ("open", "carry", "locate", "move_to_pose", "set_gripper")
# Full route. The public landmark fit can omit the intermediate alignment
# and clearance poses. Only issued requests appear in the decision journal.
PLATE_PATH = (
    "locate",
    "locate",
    *("move_to_pose",) * 3,
    "set_gripper",
    *("move_to_pose",) * 4,
    "set_gripper",
    "move_to_pose",
)
_DOWN = [0.0, 1.0, 0.0, 0.0]
_SIDE = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]


class Libero:
    """Single-arm motions in the public world frame, metres and wxyz quaternions."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.service = ServiceMap()
        self.access: libero_insertion.Access | None = None
        self._phase: str | None = None

    def execute(self, tool, **args):
        if tool not in TOOLS:
            return dict(status="unsupported", reason="unknown_tool")
        return getattr(self, tool)(**args)

    def locate(self, query, use_segment=False, surface_m=None):
        from . import (
            grocery_wrist,
            libero_cookware,
            libero_counter,
            libero_drawers,
            libero_microwave,
            libero_setting,
            libero_shelf,
        )

        if surface_m is not None or query == grocery_wrist.QUERY:
            if query != grocery_wrist.QUERY or use_segment or type(surface_m) not in (int, float):
                return dict(status="refused", reason="invalid_wrist_request")
            try:
                return grocery_wrist.lid(self.ctx.obs, surface_m)
            except (ValueError, KeyError) as exc:
                return dict(status="uncertain", reason=str(exc))
        camera = self.ctx.obs["cameras"]["agentview"]
        if self.ctx.obs.get("instruction") == ORDER and not use_segment:
            return self.service.locate(camera, query, self.ctx.profile, step=self.ctx.tick)
        if not use_segment and query in (
            "stove knob",
            "plate on worktop",
            "tray",
            "desk caddy",
            "black desk bowl",
            "black book",
            *libero_setting.QUERIES,
            *libero_counter.QUERIES,
            *libero_drawers.QUERIES,
            *libero_cookware.QUERIES,
            *libero_microwave.QUERIES,
            *libero_shelf.QUERIES,
        ):
            from . import libero_landmarks

            return libero_landmarks.locate(camera, query)
        if not use_segment and query in ("bowl", "plate"):
            condition = relation(self.ctx.obs.get("instruction", ""))
            if condition in TABLE_RELATIONS:
                if self.ctx.profile == "robot_rgbd":
                    result = locate_bowl(camera, condition) if query == "bowl" else locate(camera, query)
                    if result["status"] == "success":
                        return result
                if self.ctx.profile in {"robot_rgbd", "benchmark_rgb"}:
                    return locate_rgb(camera, condition, query)
        if self.ctx.profile == "benchmark_rgb" and not use_segment:
            from . import groceries
            from .grocery_rgb import locate as locate_grocery
            from .libero_rgb import predict

            if query in (*groceries.GOODS, "basket"):
                return locate_grocery(camera["rgb"], query)
            return predict(camera["rgb"], query)
        if self.ctx.profile != "robot_rgbd":
            return dict(status="unsupported", reason="requires_calibrated_depth")
        if not use_segment:
            from . import groceries

            if query in (*groceries.GOODS, "basket"):
                return groceries.locate(camera, query)
            if query == "bowl" and (condition := relation(self.ctx.obs.get("instruction", ""))):
                return locate_bowl(camera, condition)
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
        control = dict(
            phase=self._phase or ("set_gripper" if hold else "move_to_pose"),
            channels=[
                dict(
                    controller="pose_path",
                    effector="arm",
                    target=dict(
                        position_m=position.tolist(),
                        quaternion_wxyz=q.tolist(),
                        frame="world",
                        max_steps=max_steps,
                        step_m=step_m,
                        hold=hold,
                    ),
                ),
                dict(controller="gripper", effector="hand", target=dict(grip=grip)),
            ],
        )
        for tick in range(max_steps + 1):
            state = self._state
            delta = position - state["robot0_eef_pos"]
            attitude = Rotation.from_quat(state["robot0_eef_quat"])
            rotation = (goal * attitude.inv()).as_rotvec()
            distance = float(np.linalg.norm(delta))
            angle = float(np.linalg.norm(rotation))
            relaxing = step_m > 0.04
            if tick == max_steps or (
                not hold
                and distance < (0.010 if relaxing else 0.0035)
                and angle < (0.045 if relaxing else 0.023)
            ):
                break
            # Native OSC_POSE uses 5 cm and 0.5 rad per unit command.
            action = np.r_[
                np.clip(1.8 * delta, -step_m, step_m) / 0.05,
                np.clip(1.55 * rotation, -0.29, 0.29) / 0.5,
                -1 if grip == "open" else 1,
            ]
            if getattr(self.ctx, "record_turns", False):
                self.ctx.step(action, control=control)
            else:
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

    def stage(self, name, position, orientation, grip, steps, speed):
        self._phase = name
        try:
            if position is None:
                return self.ctx.call("set_gripper", grip=grip, max_steps=steps)
            return self.ctx.call(
                "move_to_pose",
                position=position.tolist(),
                quaternion_wxyz=orientation,
                grip=grip,
                max_steps=steps,
                step_m=speed,
            )
        finally:
            self._phase = None

    def _run(self, orientation, stages):
        for name, position, grip, steps, speed in stages:
            result = self.stage(name, position, orientation, grip, steps, speed)
            if result["status"] != "success":
                return dict(result, stage=name)
            if (
                name in ("lift", "transport")
                and self.ctx.obs.get("instruction") == ORDER
                and grip == "closed"
            ):
                # Empty fingers above a station can descend inside an already
                # dropped bowl and wedge it open. Reobserve from above instead.
                if result["measurements"]["gripper_width_m"] < 0.003:
                    return dict(status="uncertain", reason="grasp_unconfirmed", stage=name)
        # Converged poses do not establish the relation. The environment may
        # have ended inside a child call, in which case the host owns the verdict.
        return dict(status="uncertain", stage="verify", reason="effect_not_confirmed")

    def open(self, object="middle drawer", pull_m=None):
        if pull_m is not None and (
            object != "top drawer" or type(pull_m) not in (int, float) or not 0.09 <= pull_m <= 0.16
        ):
            return dict(status="refused", reason="invalid_pull")
        instruction = self.ctx.obs["instruction"].lower()
        if (
            object == "top drawer"
            and pull_m is None
            and into_top_drawer(instruction)
            and np.shape(self.ctx.obs["cameras"]["agentview"]["rgb"]) == (128, 128, 3)
        ):
            return libero_insertion.prepare(self)
        if object == "top drawer" and "open" not in instruction and into_top_drawer(instruction):
            state = self.ctx.call("locate", query="top drawer state")
            if state.get("opening") == "open":
                return dict(status="success", opening="already_open")
            if state.get("opening") != "closed":
                return dict(status="uncertain", reason="drawer_state_unobserved")
        elif object not in ("middle drawer", "top drawer", "bottom drawer") or not all(
            t in instruction for t in ("open", object.split()[0], "drawer")
        ):
            return dict(status="unsupported", reason="instruction")
        from . import libero_passage

        if object == "bottom drawer" and "keep it open" not in instruction:
            return libero_passage.bottom(self)
        if object == "top drawer" and self.ctx.profile == "benchmark_rgb":
            handle = libero_passage.front(self.ctx, object)
        else:
            handle = self.ctx.call("locate", query=object)
            if (
                handle["status"] != "success"
                and object == "middle drawer"
                and np.shape(self.ctx.obs["cameras"]["agentview"]["rgb"]) == (128, 128, 3)
            ):
                handle = libero_passage.front(self.ctx, object)
        if handle["status"] != "success":
            return handle
        point = np.asarray(handle["position"])
        if object != "middle drawer" or "keep it open" in instruction:
            insertion = into_top_drawer(instruction)
            travel = pull_m if pull_m is not None else (0.125 if insertion else 0.16)
            result = self._run(
                _SIDE,
                [
                    ("orient", point + [0, 0.133, 0.061], "open", 42, 0.05),
                    ("align", point + [0, 0.054, 0], "open", 42, 0.05),
                    ("approach", point + [0, -0.005, 0], "open", 42, 0.038),
                    ("close", None, "closed", 8, 0),
                    ("pull", point + [0, travel, 0], "closed", 60, 0.05),
                    ("release", None, "open", 14, 0),
                    ("retreat", point + [0, 0.27, 0.04], "open", 42, 0.05),
                    ("clear_view", point + [-0.19, 0.27, 0.16], "open", 42, 0.05),
                ],
            )
            if result["stage"] != "verify":
                return result
            after = self.ctx.call("locate", query=f"open {object}")
            if after["status"] != "success":
                return after
            delta = np.asarray(after["position"]) - point
            if delta[1] < (0.090 if insertion else 0.14) or np.linalg.norm(delta[[0, 2]]) > 0.025:
                return dict(status="uncertain", reason="opening_unverified")
            return dict(status="success", displacement_m=delta.tolist())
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

    def carry(
        self,
        object="bowl",
        target="plate",
        use_segment=False,
        rim_yaw=None,
        wrist_pitch=None,
        rim_radius_m=None,
    ):
        if self.ctx.obs.get("instruction") == ORDER:
            if (
                use_segment
                or rim_yaw is not None
                or wrist_pitch is not None
                or rim_radius_m not in (None, 0.047)
            ):
                return dict(status="refused", reason="invalid_service_grasp")
            return self.service.transfer(self, object, target, retry=rim_radius_m is not None)
        if rim_radius_m is not None:
            return dict(status="unsupported", reason="invalid_rim_radius")
        instruction = self.ctx.obs["instruction"].lower()
        if (object, target) == ("bowl", "open top drawer") and into_top_drawer(instruction):
            if rim_yaw is not None or wrist_pitch is not None:
                if (
                    type(rim_yaw) not in (float, int)
                    or type(wrist_pitch) not in (float, int)
                    or not -1.7 <= rim_yaw <= -1.05
                    or not 0.2 <= wrist_pitch <= 0.5
                ):
                    return dict(status="refused", reason="invalid_rim_approach")
                return self._tilted_insert(rim_yaw, wrist_pitch)
            if self.access is not None or self.ctx.profile == "benchmark_rgb":
                return libero_insertion.insert(self)
            return self._insert_bowl()
        if (object, target) != ("bowl", "plate") or not all(t in instruction for t in (object, target)):
            return dict(status="unsupported", reason="instruction")
        return self.place_bowl(use_segment=use_segment)

    def place_bowl(self, *, use_segment=False):
        """Plan from the two measured landmarks and stop on the first failed tool return."""
        from . import libero_counter

        instruction = self.ctx.obs["instruction"].lower()
        if "bowl" not in instruction or "plate" not in instruction:
            return dict(status="unsupported", reason="instruction")
        item = libero_counter.plate_source(instruction) if not use_segment else None
        if item:
            source = self.ctx.call("locate", query=item)
            if source["status"] != "success":
                return source
            landing = self.ctx.call("locate", query="counter plate")
            if landing["status"] != "success":
                return landing
            try:
                stages = libero_counter.trajectory(item, "counter plate", source, landing)
            except ValueError:
                return dict(status="uncertain", reason="incompatible_landmarks")
            return self._run(_DOWN, stages)
        bowl = self.ctx.call("locate", query="bowl", use_segment=use_segment)
        if bowl["status"] != "success":
            return bowl
        plate = self.ctx.call("locate", query="plate", use_segment=use_segment)
        if plate["status"] != "success":
            return plate
        if bowl.get("method") == "spatial_rim" or bowl.get("relation") in TABLE_RELATIONS:
            return self._spatial_transfer(bowl, plate)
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

    def _spatial_transfer(self, bowl, plate):
        """Clear elevated supports before descending across a long table."""
        center = np.asarray(bowl["position"])
        destination = np.asarray(plate["position"])
        support = bowl["relation"]
        # Pinch the near side of distant objects, and run across the
        # width of an open drawer to avoid its projecting front panel.
        cross_table = support == "on_ramekin" and destination[1] < center[1] - 0.10
        short_reach = support == "on_stove" and destination[0] < -0.1
        transverse = center[0] > 0.075 or support in ("drawer", "near_cookie") or cross_table or short_reach
        rim = np.array([-0.044, 0, 0]) if transverse else np.array([0, 0.044, 0])
        orientation = [0.0, 2**-0.5, 2**-0.5, 0.0] if transverse else _DOWN
        if support == "on_cookie" and destination[1] < center[1] - 0.15:
            # Grasp on the side facing the open path to the plate.
            rim = np.array([0, -0.046, 0])
            orientation = _DOWN
        pick = center + rim - [0, 0, 0.017 if short_reach else 0.026]
        place = destination + rim
        height = max(place[2] + 0.13, pick[2] + 0.095)
        clear = np.r_[0.57 * pick[:2] + 0.43 * place[:2], height]
        # Do not start lowering the suspended payload over a drawer lip.
        over_plate = np.r_[place[:2], height] if support == "drawer" else place + [0, 0, 0.129]
        return self._run(
            orientation,
            [
                ("approach", pick + [0, 0, 0.10], "open", 53, 0.048),
                ("align", pick + [0, 0, 0.046], "open", 32, 0.040),
                ("descend", pick, "open", 32, 0.018),
                ("close", None, "closed", 11, 0),
                ("lift", np.r_[pick[:2], height], "closed", 44, 0.033),
                ("clear", clear, "closed", 40, 0.045),
                ("transport", over_plate, "closed", 60, 0.045),
                ("lower", place + [0, 0, 0.054], "closed", 40, 0.030),
                ("release", None, "open", 11, 0),
                ("retreat", place + [0, 0, 0.14], "open", 35, 0.05),
            ],
        )

    def _insert_bowl(self):
        drawer = self.ctx.call("locate", query="open top drawer")
        if drawer["status"] != "success":
            return drawer
        bowl = self.ctx.call("locate", query="bowl rim")
        if bowl["status"] != "success":
            return bowl
        rim = np.array([-0.044, 0.0, 0.0])
        pick = np.asarray(bowl["position"]) + rim - [0, 0, 0.026]
        place = np.asarray(drawer["position"]) + rim + [-0.005, -0.074, 0.041]
        return self._run(
            [0.0, 2**-0.5, 2**-0.5, 0.0],
            [
                ("approach", pick + [0, 0, 0.182], "open", 42, 0.05),
                ("align", pick + [0, 0, 0.043], "open", 42, 0.05),
                ("descend", pick, "open", 42, 0.016),
                ("close", None, "closed", 10, 0),
                ("lift", pick + [0, 0, 0.285], "closed", 42, 0.05),
                ("transport", place + [0, 0, 0.085], "closed", 42, 0.05),
                ("lower", place, "closed", 42, 0.05),
                ("release", None, "open", 12, 0),
                ("retreat", place + [0, 0, 0.12], "open", 42, 0.05),
            ],
        )

    def _tilted_insert(self, yaw, pitch):
        """Give the wrist clearance from the visible open drawer during rim acquisition."""
        from scipy.spatial.transform import Rotation

        tray = self.ctx.call("locate", query="open top drawer")
        if tray["status"] != "success":
            return tray
        bowl = self.ctx.call("locate", query="bowl rim")
        if bowl["status"] != "success":
            return bowl
        down = np.array([0.0, 0.0, -1.0])
        radial = np.array([math.sin(yaw), math.cos(yaw), 0.0])
        wrist = (
            Rotation.from_euler("x", -pitch)
            * Rotation.from_matrix(np.column_stack([radial, np.cross(down, radial), down]))
            * Rotation.from_euler("z", math.pi / 2)
        )
        q = np.roll(wrist.as_quat(), 1).tolist()
        rim = (bowl["radius_m"] - 0.0055) * radial
        pick = np.array(bowl["position"]) + rim + [0, 0, -0.021]
        place = np.array(tray["position"]) + rim + [0, -0.068, 0.059]
        clear = pick - wrist.apply([0, 0, 0.12])
        high = clear + [0, 0, 0.13]
        return self._run(
            q,
            [
                ("approach", high, "open", 54, 0.05),
                ("align", clear, "open", 32, 0.05),
                ("descend", pick, "open", 36, 0.02),
                ("close", None, "closed", 10, 0),
                ("lift", clear, "closed", 38, 0.034),
                ("lift", high, "closed", 32, 0.05),
                ("transport", place + [0, 0, 0.08], "closed", 42, 0.05),
                ("lower", place, "closed", 28, 0.04),
                ("release", None, "open", 12, 0),
                ("retreat", place + [0, 0, 0.12], "open", 24, 0.05),
            ],
        )
