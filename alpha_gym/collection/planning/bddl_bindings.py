"""Private binding of exact BDDL effects to the geometric Panda solvers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..tasks.upstream import definition
from .goals import ground


@dataclass(frozen=True)
class DishTask:
    goal: str
    cabinet: str = "wooden_cabinet_1"
    level: str = "middle"
    bowl: str = "akita_black_bowl_1_main"
    plate: str = "plate_1_main"


def bind_dish(ref):
    item = definition(ref)
    if not item["environment"].startswith("libero"):
        return None
    goal = ground(item["problem"])
    if goal[0] != "and" or len(goal) != 2:
        return None
    op, *args = goal[1]
    drawer = re.fullmatch(r"((?:wooden|yellow|white)_cabinet_\d+)_(top|middle|bottom)_region", args[-1])
    if drawer and op == "open":
        return DishTask("opened", drawer[1], drawer[2])
    if len(args) != 2 or not re.fullmatch(r"(?:bigger_)?(?:akita_)?black_bowl_\d+", args[0]):
        return None
    if op == "in" and drawer and drawer[2] == "top":
        return DishTask("inside", drawer[1], drawer[2], bowl=args[0] + "_main")
    if op == "on" and re.fullmatch(r"(?:yellow_)?plate_\d+", args[1]):
        return DishTask("placed", bowl=args[0] + "_main", plate=args[1] + "_main")
    return None
