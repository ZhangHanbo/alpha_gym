"""Teacher-side task and motion hypotheses. No geometry enters a public Program."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..util import encode
from .regression import public_goal


def _mobile_search(env, world, goal):
    from dataclasses import asdict

    from ..privileged import kitchen_appliance, kitchen_doors, kitchen_mechanism, kitchen_oven_dial
    from .symbolic import Operator, Problem, SearchStats, search

    end: set[tuple[str, ...]]
    if env.case.env_id == "behavior_1k":
        from ..privileged.radio import routes

        objects = {"radio": "switch"}
        start = {("inactive", "radio")} if not world["on"] else {("activated", "radio")}
        end = {("activated", "radio")}
        operator = "press"

        def sample():
            return routes(world)
    elif env.case.task_id in kitchen_doors.TASKS:
        effect, _, fixture = kitchen_doors.TASKS[env.case.task_id]
        if goal != effect:
            return [], {"reason": "inconsistent_hinge_request"}
        water = goal == "faucet_off"
        objects = {fixture: "switch" if water else "hinged_fixture"}
        start = {("activated" if water else "panel_open", fixture)}
        end = {("inactive" if water else "panel_closed", fixture)}
        if goal == "spout_turned":
            side = kitchen_doors.spout_side(env.observe()["instruction"])
            start = {("centered", fixture)}
            end = {(f"turned_{side}", fixture)}
        if goal == "temperature_adjusted":
            from ..harness.adapters.kitchen_temperature import target

            desired = target(env.observe()["instruction"])
            if desired is None:
                return [], {"reason": "inconsistent_temperature_request"}
            objects = {fixture: "temperature_valve", "flow": "switch"}
            start = {("hot" if desired == "cold" else "cold", fixture), ("activated", "flow")}
            end = {(desired, fixture), ("activated", "flow")}
        operator = "sweep_hinge"
        if goal in kitchen_mechanism.JOINTS:
            operator = kitchen_mechanism.operator(goal)
            if goal == kitchen_mechanism.TOASTER:
                objects = {fixture: "switch"}
                start = {("inactive", fixture)}
                end = {("activated", fixture)}
        if goal in kitchen_appliance.CONTROLS:
            if goal == kitchen_appliance.KETTLE:
                start = {("panel_closed", fixture)}
                end = {("panel_open", fixture)}
            else:
                objects = {fixture: "switch"}
                start = {("inactive", fixture)}
                end = {("activated", fixture)}
            operator = "press_control"
        if goal == kitchen_oven_dial.HEAT:
            change = kitchen_oven_dial.direction(env.observe()["instruction"])
            objects = {fixture: "thermostat"}
            start = {("initial_setting", fixture)}
            end = {("increased" if change > 0 else "decreased", fixture)}
            operator = "turn_knob"
        if goal in (kitchen_doors.BURNER_ON, kitchen_oven_dial.TIMER):
            objects = {fixture: "switch"}
            start = {("inactive", fixture)}
            end = {("activated", fixture)}
            operator = "turn_knob"
        if goal in (kitchen_doors.SLIDE_CLOSE, kitchen_doors.SLIDE_OPEN):
            objects = {fixture: "drawer"}
            opening = goal == kitchen_doors.SLIDE_OPEN
            start = {("closed" if opening else "opened", fixture)}
            end = {("opened" if opening else "closed", fixture)}
            operator = "slide_drawer"
        if goal in kitchen_doors.PULL_GOALS:
            start = {("panel_closed", fixture)}
            end = {("panel_open", fixture)}
            operator = "pull_handle"

        def sample():
            return kitchen_doors.candidates(env, world, goal)
    elif goal == "microwave_off" and env.case.task_id == "TurnOffMicrowave":
        from ..privileged.microwave import candidates as microwave

        objects = {"microwave": "switch"}
        start = {("activated", "microwave")}
        end = {("inactive", "microwave")}
        operator = "press_stop"

        def sample():
            return microwave(env, world)
    else:
        from ..privileged.mobile import candidates

        if env.case.task_id != {"closed": "CloseDrawer", "placed": "PickPlaceCounterToDrawer"}.get(goal):
            return [], {"reason": "unsupported_mobile_goal"}
        drawer = env._backend._native.unwrapped.env.drawer
        joint = env._backend._sim.model._model.joint(drawer.name + "_slidejoint")
        travel = joint.range[1] - world["qpos"][joint.qposadr[0]]
        if not 0.02 < travel <= drawer.depth:
            return [], {"reason": "drawer_not_open"}
        objects = {"drawer": "drawer"}
        start = {("opened", "drawer")}
        if goal == "closed":
            end = {("closed", "drawer")}
            operator = "push"
        else:
            objects["utensil"] = "item"
            start.add(("available", "utensil"))
            end = {("inside", "utensil", "drawer")}
            operator = "carry"

        def sample():
            return candidates(env, world, goal)

    transition = Operator(
        operator,
        frozenset(start),
        frozenset(end),
        frozenset(start) - {("opened", "drawer")} if operator == "carry" else frozenset(start - end),
    )
    problem = Problem(objects, frozenset(start), frozenset(end), (transition,))
    stats = SearchStats()
    plans = search(problem, lambda op, prefix: sample(), stats=stats)
    return [binding[0] for _, binding in plans if binding], dict(**problem.pddl(), search=asdict(stats))


def _constraints(env, world, goal):
    if goal.startswith("shelf_") and env.case.env_id.startswith("libero"):
        from ..privileged.libero_shelf import solve as shelf

        return shelf(env)
    if goal in ("microwave_push", "microwave_pull", "microwave_load") and env.case.env_id.startswith(
        "libero"
    ):
        from ..privileged.libero_microwave import solve as microwave

        return microwave(env)
    if goal == "nest_and_serve" and env.case.env_id.startswith("libero"):
        from ..privileged.stack import solve as stack

        return stack(env)
    if goal.startswith(("burner_", "pan_shelf_")) and env.case.env_id.startswith("libero"):
        from ..privileged.cookware import solve as cookware

        return cookware(env)
    if goal.startswith("drawer_") and env.case.env_id.startswith("libero"):
        from ..privileged.drawers import solve as drawers

        return drawers(env)
    if goal in ("slide_plate", "slide_cheese") and env.case.env_id.startswith("libero"):
        from ..privileged.push import solve as slide

        return slide(env)
    if goal == "counter_transfer" and env.case.env_id.startswith("libero"):
        from ..privileged.counter import solve as counter

        return counter(env)
    if goal in ("set_table", "set_pair") and env.case.env_id.startswith("libero"):
        from ..privileged.setting import solve as setting

        return setting(env)
    if goal == "stow_vessel" and env.case.env_id.startswith("libero"):
        from ..privileged.caddy import solve_vessel

        return solve_vessel(env)
    if goal == "stow_book" and env.case.env_id.startswith("libero"):
        from ..privileged.caddy import solve as caddy

        return caddy(env)
    if goal in ("stove_on", "stove_off") and env.case.env_id.startswith("libero"):
        from ..privileged.stove import solve as stove

        return stove(env)
    if goal in ("basket", "double_basket", "tray") and env.case.env_id.startswith("libero"):
        from ..privileged.groceries import solve as groceries

        return groceries(env)
    if goal == "stocked":
        from ..privileged.restock import solve as restock

        return restock(env, world)
    if goal == "served":
        from ..privileged.service import solve

        return solve(env)
    if env.case.env_id == "dual_franka":
        from ..privileged.franka import search_plans

        return search_plans(env)
    if env.case.env_id.startswith("libero"):
        from ..privileged.libero_planner import search_plans as libero

        return libero(env)
    return _mobile_search(env, world, goal)


def plan(env, obs, world):
    goal = public_goal(obs["instruction"], env.case.env_id)
    alternatives, symbolic = _constraints(env, world, goal)
    data = dict(
        goal=goal,
        alternatives=alternatives,
        solver="lazy_best_first",
        symbolic=symbolic,
        verified=False,
        refinement=[],
    )
    root = os.environ.get("ALPHA_GYM_PDDLSTREAM_ROOT")
    if root and alternatives and env.case.env_id != "behavior_1k":
        import json

        result = subprocess.run(
            [sys.executable, "-m", "alpha_gym.data_engine.planning.stream", str(Path(root).resolve())],
            input=encode(alternatives),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"PDDLStream solver failed: {result.stderr[-650:]}")
        data.update(json.loads(result.stdout.strip().splitlines()[-1]))
    if alternatives:
        data["selected"] = data.get("selected", 0)
        data["refinement"] = refinements(data, obs["instruction"])
    return data


def refinements(teacher, instruction):
    """Compile witness operations to necessary effects. Do not copy object IDs or poses.

    Auxiliary clearing and relay motions belong to that witness alone. The public
    planner may find a different grasp or a different obstacle-free path.
    """
    from ..harness.adapters.franka import carry_arguments
    from ..privileged import kitchen_appliance, kitchen_counter_door, kitchen_mechanism, kitchen_oven_dial
    from ..privileged.kitchen_doors import BURNER_ON, PULL_GOALS, SLIDE_CLOSE, SLIDE_OPEN, TASKS

    goals = {
        "transfer": "placed",
        "carry": "placed",
        "push": "closed",
        "open": "opened",
        "press": "activated",
    }
    witnesses = teacher["alternatives"]
    order = [teacher["selected"], *(i for i in range(len(witnesses)) if i != teacher["selected"])]
    routes = []
    for index in order:
        moves = witnesses[index]["moves"]
        clauses = [m["clause"] for m in moves if "clause" in m and not m.get("relay")]
        ops = [m.get("operator", "transfer") for m in moves]
        terminal = goals.get(ops[-1]) if ops else None
        hinge = next((v for v in TASKS.values() if v[0] == teacher["goal"]), None)
        if hinge:
            effect, joint, fixture = hinge
            target = moves[0].get("object", "") if moves else ""
            matches = target.endswith("_" + joint)
            operation = "pull_handle" if effect in PULL_GOALS else "sweep_hinge"
            if effect == kitchen_counter_door.OPEN:
                matches = bool(moves and kitchen_counter_door.consistent(moves[0]))
            if effect in kitchen_mechanism.JOINTS:
                operation = kitchen_mechanism.operator(effect)
                matches = bool(moves and kitchen_mechanism.consistent(moves[0], effect))
            if effect in kitchen_appliance.CONTROLS:
                operation = "press_control"
                matches = bool(moves and kitchen_appliance.consistent(moves[0], effect))
            if effect in kitchen_oven_dial.JOINTS:
                operation = "turn_knob"
                matches = bool(
                    moves
                    and public_goal(instruction, "robocasa365") == effect
                    and kitchen_oven_dial.consistent(moves[0], effect, instruction)
                )
            if effect == BURNER_ON:
                from ..harness.adapters.kitchen_burner import burner

                name = burner(instruction)
                operation = "turn_knob"
                matches = bool(name and target.endswith("_knob_" + name.replace(" ", "_") + "_joint"))
                if matches and not any(step["name"] == "turn" for step in moves[0].get("controls", [])):
                    continue
            if effect in (SLIDE_CLOSE, SLIDE_OPEN):
                operation = "slide_drawer"
                if not moves or (effect == SLIDE_OPEN and "base_retreat_m" not in moves[0]):
                    continue
                # Both directions may need chassis clearance. Verify the
                # signed manipulation independently of this preparatory step.
                phases = {c["name"] for c in moves[0].get("controls", [])}
                expected = "pull" if effect == SLIDE_OPEN else "push"
                if phases and phases.intersection({"pull", "push"}) != {expected}:
                    continue
                if not phases and "base_retreat_m" in moves[0] and effect == SLIDE_CLOSE:
                    continue
                if "drawer_joints" in moves[0]:
                    from ..privileged.kitchen_doors import drawer_joint

                    matches = target == drawer_joint(moves[0]["drawer_joints"])
            if (
                ops != [operation]
                or moves[0].get("fixture") != fixture
                or not matches
                or public_goal(instruction, "robocasa365") != effect
            ):
                continue
            if effect == "spout_turned":
                from ..harness.adapters.kitchen_doors import spout_side

                if moves[0].get("direction") != spout_side(instruction):
                    continue
            if effect == "temperature_adjusted":
                from ..harness.adapters.kitchen_temperature import target as temperature

                if moves[0].get("direction") != temperature(instruction):
                    continue
            terminal = effect
        if teacher["goal"] == "microwave_off":
            if (
                ops != ["press_stop"]
                or not moves[0].get("object", "").endswith("_stop_button")
                or public_goal(instruction, "robocasa365") != "microwave_off"
            ):
                continue
            terminal = "microwave_off"
        if teacher["goal"].startswith(("burner_", "pan_shelf_")):
            from ..privileged.cookware import agrees as cookware_agrees

            if not cookware_agrees(moves, instruction, teacher["goal"]):
                continue
            terminal = teacher["goal"]
        if teacher["goal"].startswith("drawer_"):
            from ..privileged.drawers import agrees as drawer_agrees

            if not drawer_agrees(moves, instruction, teacher["goal"]):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] in ("slide_plate", "slide_cheese"):
            from ..privileged.push import agrees as slide_agrees

            if ops[-1:] != [teacher["goal"]] or not slide_agrees(moves, instruction):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] in ("microwave_push", "microwave_pull", "microwave_load"):
            from ..privileged.libero_microwave import agrees as microwave_agrees

            if not microwave_agrees(moves, instruction, teacher["goal"]):
                continue
            terminal = teacher["goal"]
        if teacher["goal"].startswith("shelf_"):
            from ..privileged.libero_shelf import agrees as shelf_agrees

            if not shelf_agrees(moves, instruction, teacher["goal"]):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] == "nest_and_serve":
            from ..privileged.stack import agrees as stack_agrees

            if not stack_agrees(moves, instruction):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] == "counter_transfer":
            from ..privileged.counter import agrees as counter_agrees

            if not counter_agrees(moves, instruction):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] in ("set_table", "set_pair"):
            from ..privileged.setting import agrees

            if len(moves) != (2 if teacher["goal"] == "set_pair" else 1) or not agrees(moves, instruction):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] == "stow_vessel":
            from ..privileged.caddy import vessel_agrees

            if not vessel_agrees(moves, instruction):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] == "stow_book":
            from ..harness.adapters.libero_caddy import requested as compartment

            slot = compartment(instruction)
            if (
                not slot
                or ops != ["carry"]
                or moves[0].get("compartment") != slot
                or moves[0].get("object") != "black_book_1_main"
                or moves[0].get("relation") != "inside"
                or moves[0].get("container") != f"desk_caddy_1_{slot}_contain_region"
            ):
                continue
            terminal = "stow_book"
        if teacher["goal"] in ("stove_on", "stove_off"):
            from ..harness.adapters.libero_stove import requested as burner

            if ops != [teacher["goal"]] or burner(instruction) != teacher["goal"]:
                continue
            terminal = teacher["goal"]
        if teacher["goal"] in ("basket", "double_basket", "tray"):
            from ..harness.adapters.groceries import name_of, requested

            if (
                ops != ["carry"] * (2 if teacher["goal"] == "double_basket" else 1)
                or sorted(name_of(m["object"].removesuffix("_1_main")) for m in moves)
                != sorted(requested(instruction))
                or any(m.get("relation") != "inside" for m in moves)
                or any(
                    (m.get("container") == "wooden_tray_1_main") != (teacher["goal"] == "tray") for m in moves
                )
            ):
                continue
            terminal = teacher["goal"]
        if teacher["goal"] == "stocked":
            from ..harness.adapters import restock_order

            if (
                not instruction.startswith(restock_order.ORDER)
                or ops[-1:] != ["push"]
                or [(m.get("item"), m.get("station")) for m in moves[:-1]]
                != [(item, target) for item, _, target in restock_order.route()]
                or any(op != "carry" for op in ops[:-1])
            ):
                continue
            terminal = "stocked"
        if teacher["goal"] == "served":
            from ..harness.adapters.service_order import ORDER, route

            if (
                instruction != ORDER
                or [(m.get("bowl"), m.get("station")) for m in moves] != [(b, t) for b, _, t in route()]
                or any(op != "carry" for op in ops)
            ):
                continue
            terminal = "served"
        if teacher["goal"] == "inside":
            initial = teacher.get("symbolic", {}).get("already_open", False)
            if (ops[-2:] != ["open", "carry"] and not (initial and ops == ["carry"])) or moves[-1].get(
                "relation"
            ) != "inside":
                continue
            terminal = "inside"
        if teacher["goal"] == "open_then_place":
            if ops[-2:] != ["open", "carry"] or moves[-1].get("relation") != "on":
                continue
            terminal = "open_then_place"
        if not ops or terminal != teacher["goal"]:
            continue
        if clauses:
            expected = carry_arguments(instruction).get("clauses", [])
            if clauses != [n for n, c in enumerate(expected) for _ in range(3 if c["count"] == "all" else 1)]:
                continue
        routes.append(
            dict(
                **(
                    {"middle_drawer": True}
                    if terminal == "open_then_place" and "middle drawer" in instruction.lower()
                    else {}
                ),
                witness=index,
                effect=terminal,
                ordered_clauses=clauses,
                dependencies=[[k, k + 1] for k in range(len(moves) - 1)],
                operators=ops,
            )
        )
    return routes


def normal_choices(teacher, profile, specs, models):
    from itertools import chain

    from .ordered import candidate
    from .regression import programs

    seen = set()
    for route in teacher["refinement"]:
        args = (route["effect"], profile, specs, models)
        choices = programs(*args)
        if route.get("middle_drawer"):
            choices = chain(choices, candidate(*args))
        for program in choices:
            if program not in seen:
                seen.add(program)
                yield program
