"""Construct inspectable decision labels from the instruction, prior receipts and issued request.

A label is a deterministic teaching annotation, never a transcript of internal
model reasoning. This module cannot read an episode, a teacher or an evaluator.
"""

from __future__ import annotations

import re

V1 = "alpha_gym.public_decision/v1"
V2 = "alpha_gym.public_decision/v2"
V3 = "alpha_gym.public_decision/v3"
V4 = "alpha_gym.public_decision/v4"
V5 = "alpha_gym.public_decision/v5"
V6 = "alpha_gym.public_decision/v6"
V7 = "alpha_gym.public_decision/v7"
V8 = "alpha_gym.public_decision/v8"
ANNOTATION = "alpha_gym.public_decision/v9"
_DRAWER_ACCESS = "Locate the bowl and check whether the top drawer is already open."
_LOW_BANK = "Reposition the base and locate the same knob again."
_BOTH_BANKS = "For a low control, reposition and reobserve. For a high bank, reach under the cabinet."
_FORBIDDEN = {
    "private",
    "private_state",
    "privileged",
    "privileged_state",
    "ground_truth",
    "true_predicates",
    "case_id",
    "task_id",
    "pair_id",
    "instance_id",
    "seed",
    "split",
    "teacher",
    "oracle",
    "qpos",
    "qvel",
    "symbolic_goals",
    "world_state",
    "reset_digest",
    "evaluator_annex",
    "native_metrics",
    "reward",
    "fault_schedule",
    "injected_faults",
    "faults",
    "identified_cause",
    "native_success",
    "future",
    "verified_success",
    "time_ns",
    "model_io",
    "private_plan",
    "object_poses",
}


def check_public(value, profile):
    """Defence in depth after the host projection, including nested tool arguments."""
    if isinstance(value, dict):
        for name, child in value.items():
            key = name.lower()
            if key in _FORBIDDEN or key.startswith(("private_", "privileged_", "oracle_", "teacher_")):
                raise ValueError(f"Non-public field {name}")
            if profile == "benchmark_rgb" and key in {
                "depth",
                "depth_valid",
                "intrinsics",
                "extrinsics",
                "calibration",
                "point_cloud",
            }:
                raise ValueError(f"RGB observation contract violation: {name}")
            check_public(child, profile)
    elif isinstance(value, (tuple, list)):
        for child in value:
            check_public(child, profile)


def _legacy_plan(instruction):
    """No choice of a per-scene route until a measurement is available."""
    text = " ".join(instruction.lower().split())
    if "drawer" in text:
        if "bowl" in text or "inside" in text or "into" in text:
            return [
                "Locate the drawer and check access",
                "Open it if needed",
                "Locate the requested object and destination",
                "Transfer and verify placement",
            ]
        if "close" in text or "shut" in text:
            return ["Locate the open drawer", "Push it inward", "Check closure"]
        return ["Locate the requested handle", "Approach and grasp", "Pull and check displacement"]
    if "radio" in text:
        return ["Locate the radio and switch", "Check reachability", "Press and check its state"]
    if re.search(r"\b(put|place|carry|move|pick|transfer|stack)\b", text):
        return [
            "Locate source and destination",
            "Select a reachable grasp and path",
            "Transport the object",
            "Check the requested relation",
        ]
    return [instruction, "Check the requested effect"]


def _legacy_label(instruction, calls, previous, version):
    """The previous item is the most recent *completed* public root call, even for zero-step tools."""
    if not calls:
        raise ValueError("An empty request is not a training target")
    call = calls[0]
    name, args = call["tool"], call["arguments"]
    last = previous["receipt"] if previous else {}
    prior_name = previous["action"]["tool"] if previous else None
    opening = last.get("opening")
    evidence: dict = {"source": "observation"}
    reason = ""
    if previous:
        evidence.update(source="previous_receipt", tool=prior_name, status=last["status"])
        if last["status"] != "success":
            reason = f"The prior {prior_name} returned {last['status']}. "
            if last.get("reason"):
                evidence["reason"] = last["reason"]
        elif opening in ("open", "closed"):
            evidence["opening"] = opening
            reason = f"The observed drawer is {opening}. "
        elif prior_name == "locate" and "position" in last:
            reason = "The preceding localization supplies the measured target. "
            evidence["position"] = last["position"]
        elif "measurements" in last:
            evidence["measurements"] = last["measurements"]
            reason = f"The previous {prior_name} reached its controller tolerance. "
    if name == "move_to_pose":
        if args.get("grip") == "closed" and "drawer" in instruction.lower():
            action = "Move along the requested pull path while maintaining the grip."
        elif prior_name == "locate":
            action = "Approach the measured target with clearance."
        else:
            action = "Track the next Cartesian waypoint using the current end-effector feedback."
    elif name == "set_gripper":
        grip = args.get("grip", args.get("state"))
        action = (
            "Close the gripper at the approach pose."
            if grip == "closed"
            else ("Open the gripper." if grip == "open" else "Set and check the commanded gripper aperture.")
        )
    elif name == "locate":
        action = "Measure " + args.get("query", "the task objects") + " before choosing a motion."
    elif name == "carry":
        obj = args.get("object", "the requested object")
        dest = args.get("target", "the requested destination")
        action = f"Transfer {obj} to {dest} using current measurements."
    elif name == "open":
        action = f"Pull the handle to open the {args.get('object', 'drawer')}."
    else:
        action = {
            "observe": "Check the current scene before acting.",
            "reobserve": (
                "Check the requested camera in the current observation. This does not advance time."
                if version in (V8, ANNOTATION)
                else "Acquire fresh evidence before retrying."
            ),
            "close": (
                "Locate the drawer and push inward while tracking the hand. "
                "Hand position alone cannot confirm closure."
                if version == ANNOTATION
                else "Push the visible drawer inward and check its displacement."
            ),
            "press": "Align with the measured switch before pressing.",
            "plan_motion": "Check for a feasible motion from the current robot state.",
            "execute_trajectory": "Execute the motion selected from the public plan.",
            "check_placement": "Inspect the destination to check the requested relation.",
            "move_base": "Reposition the base for the next operation.",
            "segment": "Identify the instruction-relevant region in the image.",
        }.get(name, f"Use {name} to advance the current task.")
    return dict(
        source=V1, plan=_legacy_plan(instruction), evidence=evidence, rationale=reason + action, calls=calls
    )


def plan(instruction, *, version=ANNOTATION):
    """Task-level commitments drawn exclusively from user-visible language."""
    from ..harness.adapters import restock_order
    from ..harness.adapters.service_order import BOWLS, CHECKPOINTS, FINISH, ORDER

    if version in (V3, V4, V5, V6, V7, V8, ANNOTATION):
        from ..harness.adapters import (
            kitchen_appliance,
            kitchen_counter_door,
            kitchen_doors,
            kitchen_mechanism,
            kitchen_oven_dial,
            kitchen_pull,
            libero_cookware,
            libero_drawers,
            libero_stack,
        )
        from ..harness.adapters.libero_caddy import requested as compartment
        from ..harness.adapters.libero_caddy import vessel
        from ..harness.adapters.libero_counter import requested as counter
        from ..harness.adapters.libero_microwave import requested as microwave
        from ..harness.adapters.libero_push import requested as slide
        from ..harness.adapters.libero_setting import PLATES
        from ..harness.adapters.libero_setting import requested as setting
        from ..harness.adapters.libero_shelf import requested as bookshelf
        from ..harness.adapters.libero_stove import requested as stove

        if book := bookshelf(instruction):
            destination = {
                "shelf_top": "Carry the book upright over the top board and set it down.",
                "shelf_insert": "Tilt the book and insert it through the upper opening.",
                "shelf_slide": "Lay the book flat, withdraw the fingers and push it into the lower opening.",
            }[book.goal]
            return [
                f"Locate the {book.book} and the two-level shelf.",
                "Pinch across the thickness of the book and check the grasp during lift.",
                destination,
            ]
        if oven := microwave(instruction):
            steps = ["Locate the microwave and check the handle position against its hinge."]
            if oven.goal == "microwave_pull":
                return [*steps, "Grasp the handle and pull it along the opening arc."]
            if oven.cup:
                steps.extend(
                    [
                        f"Grasp the {oven.cup} by the rim and lift it clear.",
                        "Turn the mug through the opening, release it inside and withdraw the fingers.",
                    ]
                )
            return [*steps, "Push the door along its arc to the closed position."]
        if cookware := libero_cookware.requested(instruction):
            return libero_cookware.plan(cookware)
        if bowls := libero_stack.requested(instruction):
            return [
                "Locate both bowls and the tray.",
                f"Nest the {bowls[0]} in the {bowls[1]} and release it.",
                "Grip both rims and check the gripper opening during the lift.",
                "Carry both bowls together and lower the stack into the tray.",
            ]
        if drawer := libero_drawers.requested(instruction):
            return libero_drawers.plan(drawer)
        if version in (V7, V8, ANNOTATION):
            from ..harness.adapters.libero_language import into_top_drawer

            if into_top_drawer(instruction):
                return [
                    _DRAWER_ACCESS,
                    "If closed, pull the handle and measure the opening again.",
                    "Grasp the exposed rim and lift the bowl clear of the front panel.",
                    "Lower the bowl into the drawer, release it and check its position.",
                ]
        if moving := slide(instruction):
            item = "plate" if moving == "slide_plate" else "cream cheese"
            return [
                f"Locate the {item} and the stove on the worktop.",
                "Plan a clear sliding path to the table in front of the burner.",
                "Make contact inside the rim and push along the table."
                if moving == "slide_plate"
                else "Approach the trailing face and push the packet along the table.",
                f"Check that the {item} reached the front of the stove.",
            ]
        if fixture := kitchen_doors.request(instruction):
            if fixture == kitchen_counter_door.OPEN:
                return [
                    "Find the horizontal handle and lower hinge of the toaster oven.",
                    "Back away to leave room for the door, then measure the handle again.",
                    "Pinch the rail and follow its downward arc while monitoring the grip.",
                ]
            if fixture in kitchen_oven_dial.QUERIES:
                target = kitchen_oven_dial.QUERIES[fixture]
                change = (
                    "start the timer"
                    if fixture == kitchen_oven_dial.TIMER
                    else (
                        "increase the temperature"
                        if kitchen_oven_dial.direction(instruction) > 0
                        else "decrease the temperature"
                    )
                )
                return [
                    f"Identify the {target} and estimate the angle of its grip.",
                    "If reach is limited, move the base and measure the same dial again.",
                    f"Align the jaws with the grip and turn in small increments to {change}.",
                ]
            if fixture in kitchen_mechanism.QUERIES:
                target = kitchen_mechanism.QUERIES[fixture]
                if fixture == kitchen_mechanism.TOASTER:
                    return [
                        f"Identify the {target} from the slot containing bread.",
                        "Align the closed fingers just above the lever and follow its downward travel.",
                        "Release the lever and check whether the toaster has switched on.",
                    ]
                return [
                    f"Find the {target} and estimate the pivot and span.",
                    "Approach the exposed edge and follow the closing arc with closed fingers.",
                    "Withdraw and check that the cover has closed.",
                ]
            if fixture in kitchen_appliance.QUERIES:
                target = kitchen_appliance.QUERIES[fixture]
                return [
                    *(
                        ["Back away to leave room for the wrist in front of the blender."]
                        if fixture == kitchen_appliance.BLENDER
                        else []
                    ),
                    f"Locate the {target} and estimate its pressing direction.",
                    "Approach the button with closed fingers and apply a short press.",
                    "Withdraw from the switch and check the requested effect.",
                ]
            if fixture == "stove_burner_on":
                from ..harness.adapters.kitchen_burner import burner

                return [
                    f"Identify the {burner(instruction)} burner knob from the control layout.",
                    _BOTH_BANKS if version in (V6, V7, V8, ANNOTATION) else _LOW_BANK,
                    "Pinch the dial and rotate the wrist in increments while checking contact.",
                ]
            if fixture == "fridge_drawer_open":
                return [
                    "Back up to leave room for the fridge drawer to extend.",
                    "Measure the drawer rim from the new viewpoint and approach from above.",
                    "Pinch the rim and pull straight back while checking the grip.",
                ]
            if fixture == "fridge_drawer_closed":
                return [
                    "Locate the open fridge drawer and a visible patch on the front.",
                    "With the fingers closed, clear the lip before descending outside the drawer.",
                    "Push the front straight in and monitor tracking error for obstruction.",
                ]
            if fixture in kitchen_pull.GOALS:
                opening = [
                    f"Locate the {kitchen_doors.QUERIES[fixture]} and estimate the panel behind it.",
                    "Approach with open fingers and pinch the horizontal handle.",
                    "Pull outward and down along the hinge arc.",
                ]
                if fixture == "oven_open":
                    opening.append("Release the handle and guide the panel down from above if needed.")
                return opening
            if fixture == "spout_turned":
                direction = kitchen_doors.spout_side(instruction)
                return [
                    "Locate the upright and the horizontal spout above the sink.",
                    "Approach the pipe from the opposite side, keeping clear of the lever.",
                    f"Guide the spout to the {direction} along its horizontal arc.",
                ]
            if fixture == "temperature_adjusted":
                from ..harness.adapters.kitchen_temperature import target as temperature

                return [
                    "Locate the temperature lever beside the running faucet.",
                    "Approach the raised tip without pressing the flow control.",
                    f"Adjust the lever toward {temperature(instruction)} and keep the water running.",
                ]
            if fixture == "faucet_off":
                return [
                    "Locate the faucet lever beside the upright spout.",
                    "Align the closed gripper beside the raised lever.",
                    "Push the lever toward the off position and check for flow.",
                ]
            side = (
                "under the door to its outer face"
                if fixture == "microwave_closed"
                else "around the lower door to its outer face"
            )
            return [
                f"Find the {kitchen_doors.QUERIES[fixture]} and estimate its hinge.",
                f"Bring the closed gripper {side}.",
                "Follow the hinge arc toward closure and check the panel.",
            ]
        if instruction.strip().lower().rstrip(".") == "press the stop button on the microwave":
            return [
                "Find the stop key on the microwave panel.",
                "Approach the key with the closed gripper facing the panel.",
                "Press the key briefly and withdraw the hand.",
            ]
        if transfer := counter(instruction):
            obj, site = transfer
            method = (
                "the neck" if obj == "wine bottle" else "the sides" if obj == "cheese packet" else "the rim"
            )
            location = "to the right of the plate" if site == "right of plate" else f"on the {site}"
            return [
                f"Locate the {obj} and estimate its destination {location}.",
                f"Pinch {method} and monitor finger separation during lift and transfer.",
                f"Lower the {obj} {location}, release it and withdraw if the episode continues.",
            ]
        if orders := setting(instruction):
            steps = ["Measure the requested destinations before the arm can obscure them."]
            for item, destination in orders:
                grasp = "across the sides" if item == "pudding pack" else "at the rim"
                place = "on the " + destination if destination in PLATES else "to the " + destination
                steps.extend(
                    [
                        f"Locate the {item}, pinch it {grasp} and check the opening during lift.",
                        f"Lower the {item} {place}. Release and withdraw if the episode continues.",
                    ]
                )
            return steps
        if container := vessel(instruction):
            return [
                f"Locate the {container} and the desk caddy.",
                "Grip the rim and check the gripper opening during the lift.",
                "Bring the container above the back compartment and clear the rear wall.",
                "Lower it over the divider, release and withdraw if the episode continues.",
            ]
        if slot := compartment(instruction):
            return [
                "Find the upright book, its orientation and the desk caddy.",
                "Grasp across the book cover and lift it clear of the dividers.",
                f"Align the upright book with the {slot} compartment and lower it into the opening.",
                "Check insertion before opening the gripper if the episode continues.",
            ]
        if effect := stove(instruction):
            return [
                "Locate the stove knob and estimate its orientation.",
                "Align the open fingers with the knob and pinch its sides.",
                f"Rotate the knob in stages and check that the stove is {effect[6:]}.",
            ]
    if version in (V3, V4, V5, V6, V7, V8, ANNOTATION) and any(
        k in instruction.lower() for k in ("basket", "tray")
    ):
        from ..harness.adapters.groceries import requested

        items = requested(instruction)
        if items:
            container = "tray" if "tray" in instruction.lower() else "basket"
            steps = []
            if version in (V4, V5, V6, V7, V8, ANNOTATION) and container == "basket":
                steps.append("Hold the hand open and still while the groceries settle.")
                if len(items) == 2 and "alphabet soup" in items:
                    other = next((item for item in items if item != "alphabet soup"), None)
                    if other:
                        return [
                            *steps,
                            f"Check the alphabet soup can. If it is wide, pack the {other} first.",
                            f"Locate the basket, the {other} and the alphabet soup as needed.",
                            "Use a wrist view if needed. Grasp a wide can off centre to fit the fingers.",
                            "Check the grip on lifting, clear the rim and leave space for both items.",
                            "Check that both items are inside the basket.",
                        ]
            for item in items:
                steps.extend(
                    [
                        f"Locate the {item} and the {container} in the current view.",
                        f"Approach the {item}, pinch it and check grip width during lift.",
                        f"Clear the {container} rim, lower the item, release and withdraw.",
                    ]
                )
            return [*steps, f"Check that all requested items are inside the {container}."]

    if instruction.startswith(restock_order.ORDER):
        return [
            "Locate the three orange jars and map the six stations and white squares.",
            "For each jar, release it at red, green, blue, yellow, cyan and purple in order.",
            "Check each handoff and finish each jar on its opposite white square.",
            (
                "Move the hand clear of the jars and push the indicated drawer closed."
                if version == ANNOTATION
                else "Clear the board and close the indicated drawer."
            ),
        ]

    if instruction == ORDER:
        sequence = ", ".join(CHECKPOINTS)
        return ["Map the supply row, stations and plate."] + [
            f"Release the {bowl} bowl at {sequence}, then on {end}. Check each transfer."
            for bowl, end in zip(BOWLS, FINISH, strict=True)
        ]
    text = " ".join(instruction.lower().split())
    if "drawer" in text:
        if "open" in text and "bottom drawer" in text and "keep" not in text:
            return [
                "Locate the bottom rail and the dishes in front of the cabinet.",
                "Move any dishes in the drawer path to separate areas of the table.",
                "Angle the wrist above the table, grasp the handle and pull along the slide.",
            ]
        if "plate" in text and "bowl" in text:
            if "keep" in text:
                return [
                    "Open the indicated drawer and check displacement.",
                    "Locate the bowl and plate.",
                    "Transfer the bowl while keeping the drawer open.",
                ]
            return [
                "Identify the bowl in the indicated drawer and the destination plate.",
                "Check lift clearance.",
                "Transfer the bowl to the plate and check placement.",
            ]
        if re.search(r"\b(pick|put|place|transfer|insert|move)\b", text):
            return [
                "Identify the requested object and the drawer.",
                "Check access and open the drawer if required.",
                "Transfer the object and check the destination.",
            ]
    if "bowl" in text and "plate" in text:
        return [
            "Disambiguate the requested bowl using the instruction and image.",
            "Locate the plate and choose an accessible rim.",
            "Lift the bowl, release it on the plate and check placement.",
        ]
    if version == ANNOTATION and "drawer" in text and ("close" in text or "shut" in text):
        return ["Locate the open drawer.", "Push it inward using hand pose feedback."]
    return _legacy_plan(instruction)


def annotate(instruction, calls, previous, *, version=ANNOTATION):
    """Causal supervision constructed at decision time. No result of this call is available."""
    if version not in (V1, V2, V3, V4, V5, V6, V7, V8, ANNOTATION):
        raise ValueError("Unknown decision annotation version")
    label = _legacy_label(instruction, calls, previous, version)
    if version == V1:
        return label
    label.update(source=version, plan=plan(instruction, version=version))
    latest = previous["receipt"] if previous else {}
    first = calls[0]
    args = first["arguments"]
    if latest.get("status") == "success":
        if "station" in latest:
            station = latest["station"]
            label["evidence"]["station"] = station
            if "offset_m" in latest:
                label["evidence"]["offset_m"] = latest["offset_m"]
            label["rationale"] = f"The previous item was observed at {station}. " + label["rationale"]
        elif "stations" in latest:
            label["evidence"]["mapped"] = sorted(latest["stations"])
            label["rationale"] = (
                "The current image identifies the supply order and destinations. " + label["rationale"]
            )
        elif "displacement_m" in latest:
            label["evidence"]["displacement_m"] = latest["displacement_m"]
        elif "drawer" in latest:
            label["evidence"]["drawer"] = latest["drawer"]
    if first["tool"] == "carry" and " from " in str(args.get("object", "")):
        label["rationale"] += " Release and check the item before continuing."
    if first["tool"] == "open" and "open" not in instruction.lower():
        label["rationale"] = "Check the drawer state first. Open it only if access is blocked."
    if len(calls) > 1:
        label["rationale"] += f" Follow the ordered {len(calls)} requests while each prerequisite holds."
    if version in (V3, V4, V5, V6, V7, V8, ANNOTATION):
        _explain_control(label, first, previous)
        if any("estimate its pressing direction" in step for step in label["plan"]):
            _button_control(label, first, previous)
        if not previous and first["tool"] == "set_gripper" and "groceries settle" in label["plan"][0]:
            label["rationale"] = "Keep the jaws open and the wrist still before measuring the groceries."
    if version in (V5, V6, V7, V8, ANNOTATION) and label["plan"][0].startswith(
        ("Disambiguate the requested bowl", "Identify the bowl in the indicated drawer")
    ):
        _explain_bowl(label, first, previous)
    if version in (V7, V8, ANNOTATION) and len(calls) == 1:
        if label["plan"][0].startswith("Locate the three orange jars"):
            if (
                latest.get("status") == "uncertain"
                and "viewpoint" in latest
                and first["tool"] == "move_to_pose"
            ):
                label["evidence"]["viewpoint"] = latest["viewpoint"]
                label["rationale"] = (
                    "The side cameras did not resolve all stations. Use the visible supply row "
                    "to bring the wrist above the board before picking a jar."
                )
            elif first["tool"] == "locate" and previous and previous["action"]["tool"] == "move_to_pose":
                label["rationale"] = "Recheck the layout from the new pose before starting the transfers."
            elif latest.get("method") == "wrist" and first["tool"] == "carry":
                label["evidence"]["method"] = "wrist"
                label["rationale"] = (
                    "The wrist view resolved the stations. Confirm the first jar at its source and move it."
                )
        if label["plan"][0] == _DRAWER_ACCESS:
            if first["tool"] == "open":
                label["rationale"] = "Check access before pulling so an extended drawer is left in place."
            elif first["tool"] == "carry" and latest.get("status") == "success":
                if latest.get("opening") == "already_open":
                    label["evidence"]["opening"] = "already_open"
                    label["rationale"] = "The drawer was already open. Lift the bowl over the exposed rail."
                elif "displacement_m" in latest:
                    label["rationale"] = "The handle moved outward. Lift the bowl clear of the drawer front."
        if first["tool"] == "carry" and "rim_radius_m" in args:
            from ..harness.adapters.service_order import ORDER

            if instruction == ORDER:
                label["rationale"] = (
                    "Measure the bowl again and retry higher on the rim with a slower lift."
                    if str(args.get("object", "")).endswith(" from blue")
                    else "Measure the bowl again and retry with a wider rim offset."
                )
    if version in (V8, ANNOTATION) and len(calls) == 1:
        _explain_recovery(label, instruction, first, latest)
    if version == ANNOTATION and len(calls) == 1:
        from ..harness.adapters import restock_order

        if (
            instruction.startswith(restock_order.ORDER)
            and first["tool"] == "move_to_pose"
            and latest.get("status") == "success"
            and latest.get("station") == restock_order.BINS[-1]
            and args.get("position") == list(restock_order.CLEAR_POSITION)
        ):
            label["rationale"] = (
                "The last jar was observed at the far white square. "
                "Raise the hand above the loaded board before approaching the drawer."
            )
    return label


def _explain_recovery(label, instruction, first, latest):
    """Only information available before this decision can justify a recovery."""
    from ..harness.adapters.service_order import ORDER, valid_path

    args = first["arguments"]
    if instruction != ORDER:
        return
    if first["tool"] == "locate" and " bowl between " in args.get("query", ""):
        if latest.get("reason") == "placement_unverified" and latest.get("stage") == "transport":
            label["evidence"]["stage"] = "transport"
            label["rationale"] = (
                "Placement is unconfirmed after transport. In the current view, account for the "
                "other two bowls and look for one isolated bowl along the transfer path."
            )
    elif first["tool"] == "carry" and "rim_radius_m" in args:
        if " bowl between " in args.get("object", "") and valid_path(latest):
            label["evidence"].update(method=latest["method"], observation_ref=latest["observation_ref"])
            label["rationale"] = (
                "The other bowls were accounted for and one isolated bowl was measured on the path. "
                "Use its measured position and a wider rim offset to retry the same destination once."
            )
        elif latest.get("reason") == "placement_unverified" and latest.get("recoverable") is True:
            label["evidence"]["recoverable"] = True
            label["rationale"] = "The bowl was visible at the source. " + label["rationale"]


def _button_control(label, call, previous):
    """Explain the current action without reading the outcome of the press."""
    args = call["arguments"]
    prior = previous["action"] if previous else {}
    if call["tool"] == "move_base":
        reason = "Increase clearance for a front approach before measuring the blender."
    elif call["tool"] == "locate":
        reason = f"Measure the {args['query']} in the current base frame."
    elif call["tool"] != "move_to_pose":
        return
    elif prior.get("tool") == "locate":
        reason = "Clear the work surface before bringing the wrist into line with the control."
    elif args.get("settle"):
        reason = "Press along the estimated surface normal, limiting the time in contact."
    elif prior.get("arguments", {}).get("settle"):
        reason = "Release pressure by withdrawing along the approach direction."
    elif args.get("steps") == 80:
        reason = "Move clear of the appliance so the fingers cannot keep the button depressed."
    elif args.get("steps") == 55:
        reason = "Stop just short of the button and check alignment before pressing."
    else:
        reason = "Orient the fingers above the button or in front of its panel."
    if previous and previous["receipt"].get("reason") == "pose_not_reached":
        reason = "The previous pose was not reached. " + reason
    label["rationale"] = reason


def matches_annotation(target, instruction, calls, previous):
    """Recreate every field. Two frozen v5 builds differed by one fixed burner sentence."""
    version = target.get("source")
    expected = annotate(instruction, calls, previous, version=version)
    if expected == target:
        return True
    if version == V5 and expected["plan"][1:2] == [_LOW_BANK]:
        expected["plan"][1] = _BOTH_BANKS
        return expected == target
    return False


def _explain_bowl(label, call, previous):
    """Explain the requested contact phase without claiming that a grip succeeded."""
    args = call["arguments"]
    if not previous or previous["receipt"].get("status") != "success":
        return
    prior = previous["action"]
    if call["tool"] == "locate" and prior["tool"] == "locate":
        reason = "Measure the plate while both landmarks are visible before approaching the bowl."
    elif call["tool"] == "set_gripper":
        if args.get("grip") == "closed":
            reason = "Close the fingers across the rim and check the measured jaw separation."
        else:
            reason = "Open the fingers over the plate to release the rim."
    elif call["tool"] == "move_to_pose" and "position" in args:
        if prior["tool"] == "locate":
            reason = "Approach the selected rim from above with the jaws open."
        elif prior["tool"] == "set_gripper":
            if args.get("grip") == "closed":
                reason = "Lift vertically and check whether the jaw separation is consistent with a grasp."
            else:
                reason = "Lift the open fingers clear of the plate."
        elif args.get("grip") == "open":
            reason = "Descend with the open fingers straddling the measured rim."
        elif (source := prior["arguments"].get("position")) and args["position"][2] < source[2] - 0.04:
            reason = "Lower toward the plate while preserving the offset between the pinch and bowl center."
        else:
            reason = "Keep the fingers closed and clear the supports on the way to the plate."
    else:
        return
    label["rationale"] = reason


def _book_control(task, args, prior):
    """Describe a planned wrist motion without presuming the book moved."""
    if prior["tool"] == "locate":
        return "Align the open jaws with the measured book edge."
    if prior["tool"] == "set_gripper":
        if args["grip"] == "open":
            return "Clear the cover without dragging it out of position."
        if "lower opening" in task and args["position"][2] < 1.0:
            return "Bring the closed fingers down behind the book for the push."
        return "Lift vertically and check the measured finger separation for a missed grasp."
    source = prior["arguments"].get("position")
    if source is None:
        return None
    target = args["position"]
    if args["grip"] == "open":
        if target[2] < source[2]:
            return "Lower the open jaws around the cover before closing."
        return "Raise the open hand clear of the shelf."
    if target[2] < source[2] - 0.02:
        if "top board" in task:
            return "Lower the upright book toward the top board."
        if "lower opening" in task:
            return "Set the tilted book in front of the low opening."
        return "Lower the book to the height of the upper opening."
    if target[1] > source[1] and abs(target[2] - source[2]) < 0.005:
        if "lower opening" in task and target[2] < 1.0:
            return "Push the exposed edge forward while keeping the fingers outside the shelf."
        if "upper opening" in task and target[2] < 1.1:
            return "Guide the tilted book into the opening without raising the wrist."
    if "top board" in task:
        return "Carry the book above the other covers with the spine upright."
    return "Turn the wrist in the clear space in front of the shelf."


def _handle_control(label, args, previous):
    """Describe a pinch or a contact sweep without inferring a successful grasp."""
    receipt = previous["receipt"]
    if receipt.get("status") != "success" and receipt.get("reason") != "pose_not_reached":
        return
    for field in ("position", "gripper_width_m", "position_error_m", "pivot"):
        if field in receipt:
            label["evidence"][field] = receipt[field]
    if args.get("settle"):
        reason = (
            "Close the fingers around the measured handle and hold briefly."
            if args.get("closed")
            else "Open the jaws before moving over the edge of the door."
        )
    elif previous["action"]["tool"] == "locate":
        reason = "Raise the open gripper clear of the space in front of the measured handle."
    elif not args.get("closed"):
        reason = (
            "Withdraw the open fingers from the handle."
            if args.get("pitch", 0) < -1.9
            else "Position the open jaws around the horizontal bar."
        )
    elif args.get("pitch", 0) < -1.0:
        reason = "Follow the hinge arc while monitoring the measured finger separation."
    elif args.get("pitch", 0) < 0:
        reason = "Lift clear of the released handle before moving over the door."
    else:
        reason = "Approach the panel from above and guide it down using measured hand height."
    if receipt.get("reason") == "pose_not_reached":
        reason = "The hand stopped short of its target. " + reason
    label["rationale"] = reason


def _explain_control(label, call, previous):
    """Explain the command using only the preceding return and current request."""
    if label["plan"][0] == "Find the horizontal handle and lower hinge of the toaster oven.":
        if call["tool"] == "move_to_pose" and previous:
            _handle_control(label, call["arguments"], previous)
        elif call["tool"] == "move_base" and previous:
            for key in ("position", "pivot"):
                if key in previous["receipt"]:
                    label["evidence"][key] = previous["receipt"][key]
            label["rationale"] = "Leave room for the measured rail to swing forward and down."
        elif call["tool"] == "locate":
            label["rationale"] = (
                "Remeasure the rail and hinge after moving the base."
                if previous
                else "Locate the door rail and the axis it rotates around."
            )
        return
    if label["plan"][0].startswith("Identify the toaster oven "):
        args = call["arguments"]
        prior = previous["receipt"] if previous else {}
        for field in ("position", "angle_rad", "gripper_width_m", "position_error_m"):
            if field in prior:
                label["evidence"][field] = prior[field]
        if call["tool"] == "locate":
            reason = (
                "Remeasure the dial after base motion."
                if previous
                else "Find the requested dial among the panel controls."
            )
        elif call["tool"] == "move_base":
            reason = "Create room for wrist rotation while keeping the dial visible."
        elif args.get("settle"):
            reason = "Close gently across the raised grip and check the measured finger separation."
        elif args.get("closed"):
            reason = "Maintain the pinch and turn the wrist one increment in the requested direction."
        else:
            reason = "Align the open fingers with the measured dial before making contact."
        if prior.get("reason") == "pose_not_reached":
            reason = "The previous motion stopped short. " + reason
        label["rationale"] = reason
        return
    if label["plan"][0] == "Locate the temperature lever beside the running faucet.":
        prior = previous["receipt"] if previous else {}
        for key in ("position", "position_error_m", "rotation_error_rad"):
            if key in prior:
                label["evidence"][key] = prior[key]
        if call["tool"] == "locate":
            reason = "Find the lever tip separately from the faucet stem."
        elif prior.get("method") == "lever_tip_rgbd_v1":
            reason = "Use the observed tip to approach from outside the spout."
        elif call["arguments"].get("roll"):
            reason = "Angle the wrist around the lever to draw it back without closing the flow valve."
        else:
            reason = "Move toward the back of the sink with the fingers clear of the flow valve."
        if prior.get("reason") == "pose_not_reached":
            reason = "The previous pose was not reached. " + reason
        label["rationale"] = reason
        return
    lever = "loaded toaster lever" in label["plan"][0]
    if lever or "estimate the pivot and span" in label["plan"][0]:
        args = call["arguments"]
        prior = previous["receipt"] if previous else {}
        for key in ("position", "position_error_m"):
            if key in prior:
                label["evidence"][key] = prior[key]
        if call["tool"] == "locate":
            reason = (
                "Match the bread to its lever before pressing."
                if lever
                else "Estimate where the raised surface can be pushed around the hinge."
            )
        elif args.get("settle"):
            reason = "Maintain pressure briefly at the end of the stroke."
        elif previous and previous["action"].get("arguments", {}).get("settle"):
            reason = "Clear the moving part after the push."
        elif args.get("steps", 0) >= 30:
            reason = "Allow wrist clearance while lining up the contact."
        else:
            reason = (
                "Follow the slide down with closed fingers."
                if lever
                else "Follow the estimated arc toward the closed position."
            )
        if prior.get("reason") == "pose_not_reached":
            reason = "The hand fell short of the previous pose. " + reason
        label["rationale"] = reason
        return
    if "burner knob from the control layout" in label["plan"][0]:
        args = call["arguments"]
        if previous:
            for key in ("position", "gripper_width_m", "position_error_m"):
                if key in previous["receipt"]:
                    label["evidence"][key] = previous["receipt"][key]
        if call["tool"] == "locate":
            reason = (
                "Check that the dial in reach agrees with the previous view and base translation."
                if previous
                else "Distinguish the requested burner from adjacent controls."
            )
        elif call["tool"] == "move_base":
            reason = "Make room for the wrist and bring the selected knob to the right of the shoulder."
        elif args.get("settle"):
            reason = "Pinch the fin and measure the gap between the fingers."
        elif args.get("closed"):
            reason = "Keep the grip and turn the dial a little further while monitoring resistance."
        else:
            reason = "Approach the measured dial along its axis with the fingers open."
        label["rationale"] = reason
        return
    if "fridge drawer to extend" in label["plan"][0]:
        tip = call["arguments"]
        if call["tool"] == "move_base":
            reason = "Allow clearance between the opening drawer and the robot base."
        elif call["tool"] == "locate":
            reason = "After moving the base, measure the rim again in the current camera views."
        elif tip.get("settle"):
            reason = "Close the fingers across the rim and measure the remaining opening."
        elif tip.get("closed"):
            reason = "Keep the fingers closed and retract along the drawer slide."
        else:
            reason = "Keep the fingers open while lining them up on opposite sides of the rim."
        if previous and previous["receipt"].get("reason") == "pose_not_reached":
            reason = "The last motion stopped short. " + reason
        label["rationale"] = reason
        return
    if previous and call["tool"] == "move_to_pose" and "open fridge drawer" in label["plan"][0]:
        prior = previous["action"]["arguments"]
        target = call["arguments"]["position"]
        if "position" not in prior:
            reason = "Approach the measured side of the drawer above its lip."
        elif target[2] < prior["position"][2] - 0.1:
            reason = "Descend in front of the drawer to contact height."
        elif target[0] < prior["position"][0]:
            reason = "Clear the top edge before descending."
        else:
            reason = "Advance along the normal to the drawer front and check the next return."
        if previous["receipt"].get("reason") == "pose_not_reached":
            reason = "The hand stopped short. " + reason
        label["rationale"] = reason
        return
    if (
        previous
        and call["tool"] == "move_to_pose"
        and any("pinch the horizontal handle" in s for s in label["plan"])
    ):
        _handle_control(label, call["arguments"], previous)
        return
    if not previous or previous["receipt"]["status"] != "success":
        return
    outcome = previous["receipt"]
    prior = previous["action"]
    args = call["arguments"]
    if call["tool"] == "move_base" and prior["tool"] == "locate" and "bearing" in outcome:
        label["rationale"] = "A single RGB view gives a bearing. Move sideways to measure parallax."
        return
    if call["tool"] == "locate" and prior["tool"] == "move_base" and "reference" in args:
        label["rationale"] = "Use measured base motion and the new view to triangulate the switch."
        label["evidence"]["odometry"] = outcome["odometry"]
        return
    if call["tool"] == "locate" and args.get("query") == "alphabet soup lid from wrist":
        label["rationale"] = "Use the overhead wrist image and measured hand pose to locate the can lid."
        label["evidence"]["surface_m"] = args["surface_m"]
        return
    if prior["tool"] == "locate":
        if "query" in prior["arguments"]:
            label["evidence"]["query"] = prior["arguments"]["query"]
        if "height_m" in outcome:
            label["evidence"]["height_m"] = outcome["height_m"]
    task = " ".join(label["plan"]).lower()
    if "two-level shelf" in task and call["tool"] == "move_to_pose":
        if {"position", "grip"} <= args.keys() and (reason := _book_control(task, args, prior)):
            label["rationale"] = reason
        return
    if call["tool"] == "move_to_pose" and ("hinge arc" in task or "faucet lever" in task):
        if prior["tool"] == "locate":
            label["rationale"] = (
                "Approach the visible fixture with the fingers closed and clear of the moving surface."
            )
            if "position" in outcome:
                label["evidence"]["position"] = outcome["position"]
        elif "faucet lever" in task:
            label["rationale"] = "Move along the lever's closing direction and monitor the gripper position."
        else:
            label["rationale"] = "Track the next point of the door sweep relative to the measured hand pose."
        return
    if "microwave panel" in task and call["tool"] == "move_to_pose":
        if outcome.get("method") == "rgb_search_area":
            label["rationale"] = "Bring the wrist camera near the candidate key to measure its range."
        elif outcome.get("method") == "wrist_reference":
            label["rationale"] = "Shift the wrist sideways to triangulate the key from a second view."
        elif prior["tool"] == "locate":
            label["rationale"] = "Align the closed hand in front of the observed stop key."
        elif args.get("settle"):
            label["rationale"] = "Advance briefly along the normal of the control panel to press the key."
        else:
            label["rationale"] = "Withdraw from the panel so the hand clears the switch."
        return
    if "desk caddy" in task and call["tool"] == "move_to_pose":
        if prior["tool"] == "locate":
            label["rationale"] = "Align the open jaws across the thin edge before approaching the book."
        elif prior["tool"] == "set_gripper":
            label["rationale"] = (
                "Lift the book and monitor the width of the closed gripper."
                if args.get("grip") == "closed"
                else "Retract the open fingers above the caddy."
            )
        elif (source := prior["arguments"].get("position")) and (point := args.get("position")):
            label["evidence"]["previous_waypoint_m"] = source
            if args.get("grip") == "open":
                label["rationale"] = "Descend to the measured height with the jaws open."
            elif point[2] < source[2] - 0.02:
                label["rationale"] = "Lower the upright book between the compartment walls."
            elif source[:2] == point[:2]:
                label["rationale"] = "Turn the book above the dividers while maintaining the pinch."
            else:
                label["rationale"] = "Carry the book above the selected opening and check for slip."
        return
    if "stove knob" in task and call["tool"] == "move_to_pose":
        if prior["tool"] == "locate" and "direction" in outcome:
            label["evidence"]["direction"] = outcome["direction"]
            label["rationale"] = "Use the visible knob orientation to align the open fingers above it."
        elif args.get("grip") == "closed":
            label["rationale"] = "Maintain the pinch and rotate the wrist incrementally to operate the knob."
        else:
            label["rationale"] = "Descend to the knob while keeping the jaws aligned and open."
        return
    if call["tool"] == "move_to_pose" and any(k in task for k in ("basket", "tray")):
        source = prior["arguments"].get("position")
        position = args.get("position")
        if (
            prior["arguments"].get("query") in ("basket", "tray")
            and position
            and "position" in outcome
            and position[2] - outcome["position"][2] > 0.30
        ):
            label["rationale"] = "Move above the work surface to see the can past taller packages."
            return
        if prior["tool"] == "set_gripper":
            if args.get("grip") == "closed":
                label["rationale"] = (
                    "Closure has completed. Lift while maintaining the grip and check for a slip."
                )
            else:
                label["rationale"] = "Withdraw the open fingers to clear the item and restore the view."
        elif source is not None and position is not None:
            dz = position[2] - source[2]
            label["evidence"]["previous_waypoint_m"] = source
            if args.get("grip") == "closed":
                label["rationale"] = (
                    "Lower the item for release while keeping the fingers closed."
                    if dz < -0.01
                    else "Transport the item above the rim and monitor the grip."
                )
            elif dz < -0.01:
                label["rationale"] = "Descend with open fingers towards the measured grasp height."
    if "rim_radius_m" in args:
        label["rationale"] = "After reacquiring the view, adjust the rim grasp and check the transfer again."
