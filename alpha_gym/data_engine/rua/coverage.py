"""Separate upstream scope, eligible training splits, controller bindings and physical evidence."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..planning.bddl_bindings import bind_dish
from ..planning.methods import compile_methods
from ..planning.regression import public_goal
from ..privileged.groceries import binding
from ..tasks.catalog import registered
from ..tasks.language import CORRECTIONS, SUFFIX, source_ref
from ..tasks.restock import REFERENCE as RESTOCK
from ..tasks.service import REFERENCE as SERVICE
from ..tasks.upstream import ENVIRONMENTS, admission, environments, references
from .evidence import verified_report
from .scaling import interval


def bindings(ref):
    """Static controller dispatch, with no claim about visibility, IK feasibility or reliability."""
    if ref in {SERVICE, RESTOCK}:
        return (
            ("table_service", ["robot_rgbd", "benchmark_rgb"])
            if ref == SERVICE
            else ("spice_restock", ["robot_rgbd", "benchmark_rgb"])
        )
    if ref in CORRECTIONS or not admission(source_ref(ref))["training"]:
        return None, []
    if ref.startswith("libero_"):
        item = registered(ref)
        try:
            goal = public_goal(item["instruction"], item["environment"])
        except ValueError:
            return None, []
        if goal.startswith(("burner_", "pan_shelf_")):
            from ..privileged.cookware import binding as cookware

            if cookware(ref):
                return "cookware", ["robot_rgbd", "benchmark_rgb"]
        if goal.startswith("drawer_"):
            from ..privileged.drawers import binding as drawer

            if drawer(ref):
                return "cabinet_drawer", ["robot_rgbd", "benchmark_rgb"]
        if goal in ("slide_plate", "slide_cheese"):
            from ..privileged.push import binding as slide

            if slide(ref):
                return "stove_front_push", ["robot_rgbd", "benchmark_rgb"]
        if goal in ("microwave_push", "microwave_pull", "microwave_load"):
            from ..privileged.libero_microwave import binding as microwave

            if microwave(ref):
                return "microwave", ["robot_rgbd", "benchmark_rgb"]
        if goal.startswith("shelf_"):
            from ..privileged.libero_shelf import binding as shelf

            if shelf(ref):
                return "bookshelf", ["robot_rgbd", "benchmark_rgb"]
        if goal == "nest_and_serve":
            from ..privileged.stack import binding as stack

            if stack(ref):
                return "bowl_stack", ["robot_rgbd", "benchmark_rgb"]
        if goal == "counter_transfer":
            from ..privileged.counter import binding as counter

            if counter(ref):
                return "counter_transfer", ["robot_rgbd", "benchmark_rgb"]
        if goal in ("set_table", "set_pair"):
            from ..privileged.setting import binding as setting

            if setting(ref):
                return "place_setting", ["robot_rgbd", "benchmark_rgb"]
        if goal == "stow_vessel":
            from ..privileged.caddy import vessel_binding

            if vessel_binding(ref):
                return "desk_caddy", ["robot_rgbd", "benchmark_rgb"]
        if goal == "stow_book":
            from ..harness.adapters.libero_caddy import requested
            from ..privileged.caddy import binding as caddy

            if caddy(ref) == requested(item["instruction"]):
                return "book_insertion", ["robot_rgbd", "benchmark_rgb"]
        if goal in ("stove_on", "stove_off"):
            from ..privileged.stove import binding as stove

            if (match := stove(ref)) and match[0] == goal:
                return "stove_switch", ["robot_rgbd", "benchmark_rgb"]
        if ref.endswith(SUFFIX):
            return None, []
        dish = bind_dish(ref)
        if dish and dish.goal == goal:
            profiles = ["robot_rgbd"]
            if goal in ("placed", "opened", "inside"):
                profiles.append("benchmark_rgb")
            return f"dish_{goal}", profiles
        goods = binding(ref)
        if goods and goal == "tray" and goods[1] == "wooden_tray_1_main":
            return "tray_transfer", ["robot_rgbd", "benchmark_rgb"]
        if goods and goal == ("basket" if len(goods[0]) == 1 else "double_basket"):
            return "basket_transfer", ["robot_rgbd", "benchmark_rgb"]
    if ref.startswith("robocasa365/"):
        from ..harness.adapters.kitchen_doors import PROFILES
        from ..privileged.kitchen_doors import TASKS

        if binding_info := TASKS.get(ref.partition("/")[2]):
            return binding_info[0], list(PROFILES[binding_info[0]])
    if ref == "robocasa365/TurnOffMicrowave":
        return "microwave_stop", ["robot_rgbd", "benchmark_rgb"]
    if ref == "robocasa365/CloseDrawer":
        return "kitchen_drawer", ["robot_rgbd", "benchmark_rgb"]
    if ref == "robocasa365/PickPlaceCounterToDrawer":
        return "kitchen_drawer", ["robot_rgbd"]
    if ref == "behavior_1k/turning_on_radio":
        return "r1pro_toggle", ["robot_rgbd", "benchmark_rgb"]
    return None, []


def _evidence(reports):
    stats: dict[tuple[str, str], Counter] = defaultdict(Counter)
    layouts: dict[tuple[str, str], set] = defaultdict(set)
    seen = set()
    locks: dict[tuple[str, str], str] = {}
    for report in reports:
        for run, _, _, item in verified_report(report):
            key = (run["task"], run["profile"])
            if locks.setdefault(key, run["identity"]) != run["identity"]:
                raise ValueError("Report set mixes frozen runs for the same task and profile")
            if (key, item["slot"]) in seen:
                raise ValueError("Overlapping production ranges")
            seen.add((key, item["slot"]))
            group = stats[key]
            group["total"] += 1
            group["accepted"] += item["accepted"]
            group["expert"] += item["teacher_success"]
            group["infrastructure"] += item["infrastructure"]
            pair = item["accepted"] and item["teacher_success"]
            group["paired"] += pair
            if pair:
                if not item["fingerprint"] or item["fingerprint"] in layouts[key]:
                    raise ValueError("Missing or repeated physical layout in paired successes")
                layouts[key].add(item["fingerprint"])
                group["public_steps"] += item["steps"]
                group["expert_steps"] += item["teacher_training_steps"]
    by_task: dict[str, dict] = defaultdict(dict)
    for (task, profile), group in stats.items():
        by_task[task][profile] = dict(
            **group, run=locks[(task, profile)], paired_wilson95=interval(group["paired"], group["total"])
        )
    return by_task


def coverage(*, reports=(), environment=None, details=False):
    evidence = _evidence(reports)
    result = {}
    details_by_task = {}
    for env in (environment,) if environment else ENVIRONMENTS:
        counts: Counter[str] = Counter()
        for task in references(env):
            method = compile_methods(task)
            controller, profiles = bindings(task)
            measured = evidence.get(task, {})
            scene_count = sum(1 for _ in environments(task))
            counts["upstream"] += 1
            counts["scene_bindings"] += scene_count
            counts["native"] += method["admission"]["native"]
            counts["training"] += method["admission"]["training"]
            counts["method_candidates"] += bool(method["methods"])
            counts["requires_scene_binding"] += method["status"] == "requires_scene_binding"
            counts["controller_bound"] += bool(profiles)
            counts["rgb_bound"] += "benchmark_rgb" in profiles
            counts["rgbd_bound"] += "robot_rgbd" in profiles
            counts["measured"] += bool(measured)
            counts["paired_observed"] += any(x["paired"] for x in measured.values())
            if details:
                details_by_task[task] = dict(
                    **method["admission"],
                    scene_bindings=scene_count,
                    method_status=method["status"],
                    methods=len(method["methods"]),
                    controller=controller,
                    profiles=profiles,
                    measured=measured,
                )
                if task in CORRECTIONS:
                    alternative = task + SUFFIX
                    alias_controller, alias_profiles = bindings(alternative)
                    details_by_task[task]["training_annotation"] = dict(
                        ref=alternative,
                        instruction=registered(alternative)["instruction"],
                        controller=alias_controller,
                        profiles=alias_profiles,
                        measured=evidence.get(alternative, {}),
                    )
        result[env] = dict(counts)
    if any(task.split("/")[0] not in result for task in evidence):
        raise ValueError("Report outside requested benchmark")
    return dict(
        schema="alpha_gym.rua.coverage/v1",
        environments=result,
        measurements=dict(evidence),
        **({"tasks": details_by_task} if details else {}),
    )
