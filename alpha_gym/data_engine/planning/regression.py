"""Back-chain information requirements. Never encode oracle constants in a program."""

from __future__ import annotations

from ..harness.adapters import kitchen_doors, restock_order
from ..harness.adapters.libero_language import drawer, into_top_drawer
from ..harness.adapters.service_order import ORDER, route
from ..harness.contracts import Program
from ..harness.registry import GOALS, registry_id


def public_goal(instruction, env_id):
    if env_id == "robocasa365" and (effect := kitchen_doors.request(instruction)):
        return effect
    if (
        env_id == "robocasa365"
        and instruction.strip().lower().rstrip(".") == "press the stop button on the microwave"
    ):
        return "microwave_off"
    if env_id == "robocasa365" and instruction.startswith(restock_order.ORDER):
        if instruction[len(restock_order.ORDER) :].lower() not in (
            "close the right drawer.",
            "close the left drawer.",
        ):
            raise ValueError("Missing final drawer instruction")
        return "stocked"
    if env_id == "libero_classic" and instruction == ORDER:
        return "served"
    if env_id.startswith("libero"):
        from ..harness.adapters.libero_operations import interpret

        if effect := interpret(instruction):
            return effect
    words = instruction.lower().replace(",", " ").replace(".", " ").split()
    if env_id == "dual_franka" and "move" in words:
        return "placed"
    if env_id.startswith("libero") and into_top_drawer(instruction):
        return "inside"
    if all(word in words for word in ("open", "drawer", "keep", "bowl", "plate")):
        return "open_then_place"
    if "drawer" in words and "open" in words:
        return "opened"
    if "close" in words or "shut" in words:
        return "closed"
    if "radio" in instruction.lower():
        return "activated"
    if "bowl" in instruction.lower() or env_id == "robocasa365":
        return "placed"
    raise ValueError("No public goal interpretation")


def regress(goal, specs, available=("image", "proprioception", "instruction"), *, limit=3):
    """Enumerate acyclic producer combinations, sharing satisfied AND prerequisites."""

    def visit(pending, known, stack, plan):
        if not pending:
            yield plan
            return
        need, *rest = pending
        if need in known:
            yield from visit(rest, known, stack, plan)
            return
        if need in stack:
            return
        producers = [s for s in specs.values() if need in s.produces + s.expected_effects]
        for tool in producers[:limit]:
            for prerequisites in visit(tool.requires, known, stack | {need}, ()):
                calls = tuple(dict.fromkeys(plan + prerequisites + (tool.name,)))
                facts = known.union(*(specs[n].produces + specs[n].expected_effects for n in calls))
                yield from visit(rest, facts, stack, calls)

    yield from visit([goal], set(available), set(), ())


def programs(goal, profile, specs, models):
    version = registry_id(specs, models)
    from ..harness.adapters.libero_operations import PATHS

    if goal in kitchen_doors.QUERIES:
        if (
            profile in kitchen_doors.PROFILES[goal]
            and set(kitchen_doors.path(goal)) <= specs.keys()
            and "query?:text" in specs["locate"].inputs
        ):
            yield Program(goal, kitchen_doors.path(goal), profile, version)
        return
    if goal == "microwave_off" and {"locate", "move_to_pose"} <= specs.keys():
        from ..harness.adapters.kitchen_microwave import DEPTH_PATH, RGB_PATH

        if profile in ("robot_rgbd", "benchmark_rgb") and "query?:text" in specs["locate"].inputs:
            path = RGB_PATH if profile == "benchmark_rgb" else DEPTH_PATH
            yield Program(goal, path, profile, version)
        return
    if goal in PATHS and profile in ("benchmark_rgb", "robot_rgbd"):
        if set(PATHS[goal]) <= specs.keys() and "query:text" in specs["locate"].inputs:
            yield Program(goal, PATHS[goal], profile, version)
        return
    if goal == "stocked" and {"carry", "locate", "move_to_pose", "close"} <= specs.keys():
        yield Program(
            goal,
            ("locate", *("carry" for _ in restock_order.route()), "move_to_pose", "close"),
            profile,
            version,
        )
        return
    if goal == "served" and {"carry", "locate", "move_to_pose", "set_gripper"} <= specs.keys():
        yield Program(goal, ("locate", *("carry" for _ in route())), profile, version)
        return
    if goal == "placed" and not models and profile in ("robot_rgbd", "benchmark_rgb"):
        from ..harness.adapters.libero import PLATE_PATH

        if set(PLATE_PATH) <= specs.keys() and "query:text" in specs["locate"].inputs:
            yield Program(goal, PLATE_PATH, profile, version)
            return
    if goal == "inside" and not {"locate", "move_to_pose", "set_gripper"} <= specs.keys():
        return
    if (goal == "inside" and profile in ("benchmark_rgb", "robot_rgbd")) or (
        goal == "open_then_place" and profile == "robot_rgbd"
    ):
        for open_path in regress("opened", specs):
            for carry_path in regress("placed", specs):
                yield Program(goal, open_path + carry_path, profile, version)
    choices = list(regress(goal, specs))
    for path in choices:
        yield Program(goal, path, profile, version)
        if (
            profile == "robot_rgbd"
            and goal == "placed"
            and "segment" in specs
            and "carry" in path
            and any(key.startswith("use_segment") for key in specs["carry"].inputs)
        ):
            yield Program(goal, path, profile, version, use_segment=True)
    if goal == "placed" and "check_placement" in specs and "execute_trajectory" in specs:
        from ..harness.adapters.franka import ATOMIC_PATH

        yield Program(goal, ATOMIC_PATH, profile, version)
    if (
        goal == "opened"
        and {"locate", "move_to_pose", "set_gripper"} <= specs.keys()
        and "query:text" in specs["locate"].inputs
    ):
        from .grounding import DRAWER_PATH

        yield Program(goal, DRAWER_PATH, profile, version)
    if (goal in GOALS.values() or goal in ("inside", "open_then_place")) and "run_policy" in specs:
        yield Program(goal, ("run_policy",), profile, version, retry_limit=0)


def arguments(tool, ctx, program):
    if tool == "carry" and ctx.env_id == "dual_franka":
        from ..harness.adapters.franka import carry_arguments

        return carry_arguments(ctx.obs["instruction"])
    if tool == "run_policy":
        return {"max_steps": min(300, ctx.horizon - ctx.tick)}
    if ctx.env_id.startswith("libero"):
        if tool == "open":
            return {"object": drawer(ctx.obs["instruction"])}
        if program.goal == "inside" and tool == "carry":
            return {"object": "bowl", "target": "open top drawer"}
        if tool == "carry":
            return {"object": "bowl", "target": "plate", "use_segment": program.use_segment}
    return {}
