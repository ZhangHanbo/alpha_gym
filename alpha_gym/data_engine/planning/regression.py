"""Back-chain information requirements. Never encode oracle constants in a program."""

from __future__ import annotations

from ..harness.contracts import Program
from ..harness.registry import GOALS, registry_id


def public_goal(instruction, env_id):
    words = instruction.lower().split()
    if env_id == "dual_franka" and "move" in words:
        return "placed"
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
    if goal == "opened" and {"open", "locate", "move_to_pose", "set_gripper"} <= specs.keys():
        from .grounding import DRAWER_PATH

        yield Program(goal, DRAWER_PATH, profile, version)
    if goal in GOALS.values() and "run_policy" in specs:
        yield Program(goal, ("run_policy",), profile, version, retry_limit=0)


def arguments(tool, ctx, program):
    if tool == "carry" and ctx.env_id == "dual_franka":
        from ..harness.adapters.franka import carry_arguments

        return carry_arguments(ctx.obs["instruction"])
    if tool == "run_policy":
        return {"max_steps": min(300, ctx.horizon - ctx.tick)}
    if ctx.env_id.startswith("libero"):
        if tool == "open":
            return {"object": "middle drawer"}
        if tool == "carry":
            return {"object": "bowl", "target": "plate", "use_segment": program.use_segment}
    return {}
