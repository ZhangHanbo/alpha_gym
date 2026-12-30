"""Closed structure for the training view. Extend a field set only with a public producer.

Raw receipts, annotations, sensor packets and private evaluation have separate
schemas. A new host diagnostic must not silently become an input to a learner.
"""

from __future__ import annotations

import math
from dataclasses import fields

from ..execution.observations import public_measurements
from ..harness.contracts import STATUSES, ToolSpec
from ..harness.registry import CATALOG

_CORE = frozenset(
    (
        "profile instruction tools contract robot control_hz dimension "
        "proprioception calls receipts turns segments"
    ).split()
)
_ARCHIVE = frozenset("schema block cameras steps dtype depth_ticks".split())
_TOOL = frozenset(f.name for f in fields(ToolSpec))
_TOOL_NAMES = frozenset(" ".join(CATALOG.values()).split())
_CALL = frozenset("call_id decision_id tool arguments caller parent_call_id start_step".split())
_REPLY = frozenset(
    (
        "status reason position direction measurements camera observation_ref observation_step "
        "frame selected_mask score features method observed_points radius_m extent_m relation opening "
        "stage displacement_m collision_scope recoverable position_error_m rotation_error_rad "
        "gripper_width_m steps_executed drawer utensil height height_m stations station offset_m "
        "weights_sha256 pixels odometry appearance descriptor_distance margin "
        "proprioception history blocks pads block plan_id count start valid_at_tick value "
        "scores boxes model_digest model checkpoint_sha256 actions pick place"
    ).split()
)
_NESTED = {
    "measurements": "angle_rad distance_m gripper_width_m",
    "drawer": "back center front width contact_y",
    "utensil": "length position yaw",
    "stations": "blue cyan far first green middle near plate purple red second third violet yellow",
    "history": "call_id tool status end_step",
    "block": "color size xy yaw",
    "blocks": "color size xy yaw",
    "pads": "left center right",
}
_CONTROL_TARGET = frozenset(
    (
        "position_m quaternion_wxyz frame max_steps step_m hold grip q_rad path width_m force_limit_n "
        "position yaw pitch roll steps settle tolerance arm closed dx dy dyaw direction gentle_push"
    ).split()
)


def _keys(item, required, allowed=None):
    if allowed is None:
        allowed = required
    if not isinstance(item, dict) or not required <= item.keys() <= allowed:
        raise ValueError("Unexpected or missing public trajectory field")


def _plain(value):
    """A scalar or an array, never a metadata envelope in an array."""
    if isinstance(value, (tuple, list)):
        for item in value:
            _plain(item)
    elif isinstance(value, dict):
        raise ValueError("Unexpected nested public value")


def _receipt(robot, receipt, end):
    # A public surface fit reports a signed hinge angle in the robot frame.
    # Simulator joint positions and arbitrary metadata are never part of this tool.
    fields = _REPLY
    if "viewpoint" in receipt:
        from ..harness.adapters.kitchen_packing import valid_hint

        if robot != "robocasa365" or not valid_hint(receipt):
            raise ValueError("Invalid public packing viewpoint")
        fields = fields | {"viewpoint"}
    if receipt.get("method") == "bowl_on_path":
        from ..harness.adapters.service_order import valid_path

        if robot != "libero_classic" or not valid_path(receipt) or receipt["observation_ref"] != end:
            raise ValueError("Invalid path localization")
    near = receipt.get("method") == "rgb_projected_near_edges_v1"
    if near or receipt.get("method") == "depth_with_rgb_edge_check":
        _keys(receipt, {"status", "method", "frame", "height", "drawer"})
        drawer = receipt["drawer"]
        _keys(drawer, {"front", "back", "center", "contact_y", "width"})
        if (
            robot != "robocasa365"
            or receipt["status"] != "success"
            or receipt["frame"] != "robot_base"
            or not all(
                type(v) in (int, float) and math.isfinite(v) for v in (*drawer.values(), receipt["height"])
            )
            or not 0.04 < receipt["height"] < 0.43
            or not (0.075 if near else 0.10) < drawer["front"] < 0.68
            or not 0.14 < drawer["back"] - drawer["front"] < 0.45
            or not 0.21 < drawer["width"] < 0.95
            or not abs(drawer["contact_y"] - drawer["center"]) < drawer["width"] / 2
            or not abs(drawer["center"]) < 0.9
        ):
            raise ValueError("Invalid drawer edge estimate")
        if near:
            from ..harness.adapters.kitchen_rgb import valid_near_edges

            if not valid_near_edges(drawer, receipt["height"]):
                raise ValueError("Invalid near drawer measurement")
    if receipt.get("method") == "raised_plate_rgb_v1":
        from ..harness.adapters import libero_plate

        if robot not in ("libero_classic", "libero_pro") or not libero_plate.valid(receipt):
            raise ValueError("Invalid raised plate measurement")
    if receipt.get("method") == "lever_tip_rgbd_v1":
        from ..harness.adapters import kitchen_temperature

        if robot != "robocasa365" or not kitchen_temperature.valid(receipt):
            raise ValueError("Invalid faucet temperature measurement")
    if receipt.get("method") in ("counter_rail_rgbd_v1", "counter_rail_rgb_v1"):
        from ..harness.adapters import kitchen_counter_door

        if robot != "robocasa365" or not kitchen_counter_door.valid(receipt):
            raise ValueError("Invalid countertop oven rail measurement")
        fields = frozenset(kitchen_counter_door.FIELDS)
    if receipt.get("method") in ("counter_dial_rgbd_v1", "counter_dial_rgb_v1"):
        from ..harness.adapters import kitchen_oven_dial

        if robot != "robocasa365" or not kitchen_oven_dial.valid(receipt):
            raise ValueError("Invalid public countertop dial measurement")
        fields = frozenset(kitchen_oven_dial.FIELDS)
    if receipt.get("method") in ("countertop_push_v1", "stereo_push_v1"):
        from ..harness.adapters import kitchen_mechanism

        if robot != "robocasa365" or not any(
            kitchen_mechanism.valid(goal, receipt) for goal in kitchen_mechanism.QUERIES
        ):
            raise ValueError("Invalid public mechanism measurement")
        fields = frozenset(kitchen_mechanism.FIELDS)
    if receipt.get("method") in ("appliance_control_v1", "stereo_control_v1"):
        from ..harness.adapters.kitchen_appliance import QUERIES, valid

        _keys(receipt, {"status", "frame", "method", "position", "angle_rad"})
        if (
            robot != "robocasa365"
            or receipt["frame"] != "robot_base"
            or receipt["status"] != "success"
            or not any(valid(goal, receipt["position"], receipt["angle_rad"]) for goal in QUERIES)
        ):
            raise ValueError("Invalid public appliance measurement")
        fields = fields | {"angle_rad"}
    if receipt.get("method") in ("burner_knob_v1", "stereo_dial_v1"):
        _keys(receipt, {"status", "frame", "method", "position"})
        point = receipt["position"]
        if (
            robot != "robocasa365"
            or receipt["frame"] != "robot_base"
            or receipt["status"] != "success"
            or not isinstance(point, list)
            or len(point) != 3
            or not all(type(v) in (int, float) for v in point)
            or not (
                (0.115 < point[0] < 0.716 and abs(point[1]) < 0.515 and 0.065 < point[2] < 0.19)
                or (0.17 < point[0] < 0.61 and abs(point[1]) < 0.515 and 0.21 < point[2] < 0.286)
                or (0.63 < point[0] < 0.84 and abs(point[1]) < 0.37 and 0.32 < point[2] < 0.51)
            )
        ):
            raise ValueError("Invalid burner measurement")
    if receipt.get("method") in ("drawer_face_v1", "drawer_rim_v1"):
        _keys(receipt, {"status", "method", "frame", "position"})
        point = receipt["position"]
        opening = receipt["method"] == "drawer_rim_v1"
        near, far = (0.23, 0.618) if opening else (0.01, 0.24)
        low, high = (0.20, 0.342) if opening else (0.13, 0.28)
        if (
            robot != "robocasa365"
            or receipt["frame"] != "robot_base"
            or receipt["status"] != "success"
            or not isinstance(point, list)
            or len(point) != 3
            or not all(type(v) in (int, float) for v in point)
            or not (near < point[0] < far and 0.1 < abs(point[1]) < 0.38 and low < point[2] < high)
        ):
            raise ValueError("Invalid public drawer measurement")
    if receipt.get("method") == "horizontal_handle_v1":
        _keys(receipt, {"status", "method", "frame", "position", "pivot"})
        if robot != "robocasa365" or receipt["frame"] != "robot_base" or receipt["status"] != "success":
            raise ValueError("Invalid public handle measurement")
        for vector in (receipt["position"], receipt["pivot"]):
            if (
                not isinstance(vector, list)
                or len(vector) != 3
                or not all(type(v) in (int, float) and abs(v) < 1.0 for v in vector)
            ):
                raise ValueError("Invalid handle coordinates")
        x, y, z = receipt["position"]
        panel, lateral, height = receipt["pivot"]
        if not (0.18 < x < panel < 0.6 and y == lateral and 0.3 < z - height < 0.82):
            raise ValueError("Inconsistent handle and panel")
        fields = fields | {"pivot"}
    if (
        robot == "robocasa365"
        and receipt.get("method") == "fixture_surface_v1"
        and receipt.get("frame") == "robot_base"
        and receipt.get("status") == "success"
    ):
        angle = receipt.get("angle_rad")
        if type(angle) not in (float, int) or not abs(angle) <= math.pi:
            raise ValueError("Invalid fixture angle")
        fields = fields | {"angle_rad"}
    _keys(receipt, {"status"}, fields)
    if receipt["status"] not in STATUSES:
        raise ValueError("Unknown tool status")
    for key, value in receipt.items():
        if key in ("observation_step", "observation_ref") and (
            type(value) is not int or not 0 <= value <= end
        ):
            raise ValueError("Reference to an unseen observation")
        if key == "proprioception":
            public_measurements(robot, value)
        elif key in _NESTED:
            for entry in value if isinstance(value, list) else (value,):
                _keys(entry, set(), set(_NESTED[key].split()))
                if key == "history" and not 0 <= entry["end_step"] <= end:
                    raise ValueError("Reference to unobserved history")
                for child in entry.values():
                    _plain(child)
        else:
            _plain(value)


def _arguments(spec, arguments, *, request=False):
    names = [item.split(":", 1)[0] for item in spec["inputs"]]
    _keys(arguments, {n for n in names if not n.endswith("?")}, {n.rstrip("?") for n in names})
    for key, value in arguments.items():
        if request and isinstance(value, str) and value.startswith("$"):
            # Ordered calls can pass an earlier result by reference. Bind checks
            # causal availability for executed calls. No opaque objects here.
            continue
        if key == "source":
            _keys(value, {"size", "xy", "yaw"}, {"color", "size", "xy", "yaw"})
            for child in value.values():
                _plain(child)
        elif key == "clauses":
            for clause in value:
                _keys(clause, {"color", "selector", "target", "count"})
                for v in clause.values():
                    _plain(v)
        else:
            _plain(value)


def _service_recovery(data, ref, call, receipt):
    """Require causal public evidence for a successful mid-transfer location or regrasp."""
    from ..harness.adapters.service_order import ORDER, between, route

    args = call["arguments"]
    tick = call["start_step"]
    decision = call["decision_id"]
    if (
        data["robot"] != "libero_classic"
        or data["instruction"] != ORDER
        or data["profile"] not in ("benchmark_rgb", "robot_rgbd")
        or call["parent_call_id"] is not None
        or call["caller"] != "agent"
        or type(decision) is not int
        or not 0 < decision < len(data["turns"])
        or data["turns"][decision]["ids"] != [ref]
    ):
        raise ValueError("Unregistered transfer recovery")
    earlier = data["turns"][decision - 1]["ids"]
    if len(earlier) != 1 or earlier[0] not in data["calls"]:
        raise ValueError("Missing transfer evidence")
    previous = data["calls"][earlier[0]]
    answer = data["receipts"][earlier[0]]
    if answer["end_step"] != tick:
        raise ValueError("Stale transfer evidence")
    for bowl, source, target in route():
        query = between(bowl, source, target)
        if (
            call["tool"] == "locate"
            and args == dict(query=query)
            and receipt["end_step"] == tick
            and receipt["result"].get("method") == "bowl_on_path"
            and previous["tool"] == "carry"
            and previous["arguments"] == dict(object=f"{bowl} bowl from {source}", target=target)
            and answer["result"]
            == dict(status="uncertain", reason="placement_unverified", stage="transport", recoverable=False)
        ):
            return
        if (
            call["tool"] == "carry"
            and args == dict(object=query, target=target, rim_radius_m=0.047)
            and previous["tool"] == "locate"
            and previous["arguments"] == dict(query=query)
            and answer["result"].get("method") == "bowl_on_path"
            and receipt["result"].get("method") != "bowl_on_path"
        ):
            return
    raise ValueError("Unconfirmed transfer recovery")


def check_structure(data):
    """Both the raw projection and the archive reader use this check."""
    _keys(data, _CORE | _ARCHIVE if "schema" in data else _CORE)
    if data["calls"].keys() != data["receipts"].keys():
        raise ValueError("Missing tool receipt")
    tools = {}
    for spec in data["tools"]:
        _keys(spec, {"name", "category", "inputs"}, _TOOL)
        name = spec["name"]
        if name not in _TOOL_NAMES or name in tools:
            raise ValueError("Unknown or duplicate tool")
        if name == "back_project" and data["profile"] != "robot_rgbd":
            raise ValueError("Depth tool in RGB-only trajectory")
        for value in spec.values():
            _plain(value)
        tools[name] = spec
    for turn in data["turns"]:
        _keys(turn, {"step", "ids", "target"})
        for request in turn["target"]["calls"]:
            _keys(request, {"tool", "arguments"})
            if request["tool"] not in tools:
                raise ValueError("Unregistered tool request")
            # A failed call may prevent the rest of this request from running.
            # Unexecuted arguments are still upper-level training labels.
            _arguments(tools[request["tool"]], request["arguments"], request=True)
    for ref, call in data["calls"].items():
        _keys(call, _CALL)
        if call["tool"] not in tools or call["caller"] not in {"agent", "skill", "controller", "provider"}:
            raise ValueError("Unregistered tool invocation")
        _arguments(tools[call["tool"]], call["arguments"])
        item = data["receipts"][ref]
        _keys(item, {"end_step", "result"})
        if "viewpoint" in item["result"]:
            from ..harness.adapters.kitchen_packing import LAYOUT
            from ..harness.adapters.restock_order import ORDER

            if (
                call["tool"] != "locate"
                or call["arguments"] != {"query": LAYOUT}
                or not data["instruction"].startswith(ORDER)
            ):
                raise ValueError("Unregistered packing viewpoint")
        method = item["result"].get("method")
        if method == "bowl_on_path" or (
            call["tool"] in ("locate", "carry")
            and " bowl between " in str(call["arguments"].get("query", call["arguments"].get("object", "")))
            and (item["result"].get("status") == "success" or item["end_step"] > call["start_step"])
        ):
            _service_recovery(data, ref, call, item)
        if method in ("depth_with_rgb_edge_check", "rgb_projected_near_edges_v1"):
            from ..harness.adapters.restock_order import ORDER

            if (
                data["profile"]
                != ("robot_rgbd" if method == "depth_with_rgb_edge_check" else "benchmark_rgb")
                or not data["instruction"].startswith(ORDER)
                or call["tool"] != "locate"
                or call["arguments"] != {"utensil": False}
            ):
                raise ValueError("Unregistered packing edge estimate")
        if method == "raised_plate_rgb_v1":
            from ..harness.adapters.libero_spatial import TABLE_RELATIONS, relation

            if (
                call["tool"] != "locate"
                or call["arguments"] not in ({"query": "plate"}, {"query": "plate", "use_segment": False})
                or relation(data["instruction"]) not in TABLE_RELATIONS
            ):
                raise ValueError("Unregistered raised plate measurement")
        if method == "lever_tip_rgbd_v1" or (
            call["tool"] == "locate"
            and call["arguments"].get("query") == "faucet temperature lever"
            and item["result"].get("status") == "success"
        ):
            from ..harness.adapters import kitchen_temperature

            if (
                data["robot"] != "robocasa365"
                or data["profile"] != "robot_rgbd"
                or kitchen_temperature.target(data["instruction"]) is None
                or call["tool"] != "locate"
                or call["arguments"] != {"query": kitchen_temperature.QUERY}
                or not kitchen_temperature.valid(item["result"])
            ):
                raise ValueError("Unregistered faucet temperature measurement")
        if method in ("counter_rail_rgbd_v1", "counter_rail_rgb_v1") or (
            call["tool"] == "locate"
            and call["arguments"].get("query") == "toaster oven door handle"
            and item["result"].get("status") == "success"
        ):
            from ..harness.adapters import kitchen_counter_door, kitchen_doors

            if (
                kitchen_doors.request(data["instruction"]) != kitchen_counter_door.OPEN
                or call["tool"] != "locate"
                or call["arguments"] != {"query": kitchen_counter_door.QUERY}
                or method != kitchen_counter_door.METHODS.get(data["profile"])
            ):
                raise ValueError("Unregistered countertop oven rail measurement")
        if method in ("counter_dial_rgbd_v1", "counter_dial_rgb_v1") or (
            call["tool"] == "locate"
            and call["arguments"].get("query") in ("toaster oven timer dial", "toaster oven temperature dial")
            and item["result"].get("status") == "success"
        ):
            from ..harness.adapters import kitchen_doors, kitchen_oven_dial

            goal = kitchen_doors.request(data["instruction"])
            if (
                goal not in kitchen_oven_dial.QUERIES
                or call["tool"] != "locate"
                or call["arguments"] != {"query": kitchen_oven_dial.QUERIES[goal]}
                or data["profile"] not in kitchen_doors.PROFILES[goal]
                or method != kitchen_oven_dial.METHODS.get(data["profile"])
            ):
                raise ValueError("Unregistered countertop dial measurement")
        if method in ("countertop_push_v1", "stereo_push_v1"):
            from ..harness.adapters import kitchen_doors, kitchen_mechanism

            goal = kitchen_doors.request(data["instruction"])
            if (
                goal not in kitchen_mechanism.QUERIES
                or call["tool"] != "locate"
                or call["arguments"] != {"query": kitchen_mechanism.QUERIES[goal]}
                or method != kitchen_mechanism.METHODS.get(data["profile"])
                or not kitchen_mechanism.valid(goal, item["result"])
            ):
                raise ValueError("Unregistered mechanism measurement")
        if method in ("appliance_control_v1", "stereo_control_v1"):
            from ..harness.adapters import kitchen_appliance, kitchen_doors

            goal = kitchen_doors.request(data["instruction"])
            if (
                goal not in kitchen_appliance.QUERIES
                or call["tool"] != "locate"
                or call["arguments"] != {"query": kitchen_appliance.QUERIES[goal]}
                or method != kitchen_appliance.METHODS.get(data["profile"])
                or not kitchen_appliance.valid(
                    goal, item["result"].get("position"), item["result"].get("angle_rad")
                )
            ):
                raise ValueError("Unregistered appliance measurement")
        if method in ("burner_knob_v1", "stereo_dial_v1"):
            from ..harness.adapters.kitchen_burner import DIAL, ROW, burner

            if (
                call["tool"] != "locate"
                or call["arguments"] not in ({"query": ROW}, {"query": DIAL})
                or data["profile"] != ("robot_rgbd" if method == "burner_knob_v1" else "benchmark_rgb")
                or burner(data["instruction"]) is None
            ):
                raise ValueError("Unregistered burner measurement")
            _receipt(data["robot"], item["result"], item["end_step"])
            point = item["result"]["position"]
            working = call["arguments"]["query"] == DIAL
            close = 0.42 < point[0] and abs(point[1] + 0.30) < 0.05 and point[2] < 0.286
            initial = point[0] < 0.245 or point[2] > 0.32 or (point[0] < 0.46 and 0.21 < point[2] < 0.286)
            if not (close if working else initial):
                raise ValueError("Wrong burner measurement phase")
            continue
        if method in ("drawer_face_v1", "drawer_rim_v1"):
            query = "fridge drawer rim" if method == "drawer_rim_v1" else "fridge drawer front"
            if (
                call["tool"] != "locate"
                or call["arguments"] != {"query": query}
                or data["profile"] != "robot_rgbd"
            ):
                raise ValueError("Unregistered drawer measurement")
        if item["result"].get("method") == "horizontal_handle_v1":
            if (
                call["tool"] != "locate"
                or call["arguments"].get("query") not in ("oven door handle", "dishwasher door handle")
                or data["profile"] != "robot_rgbd"
            ):
                raise ValueError("Unregistered handle measurement")
        _receipt(data["robot"], item["result"], item["end_step"])
    for segment in data["segments"]:
        for channel in segment["channels"]:
            target = channel["target"]
            _keys(target, set(), _CONTROL_TARGET)
            for value in target.values():
                _plain(value)
