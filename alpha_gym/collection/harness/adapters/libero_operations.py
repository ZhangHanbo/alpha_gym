"""Language-only selection of independent LIBERO manipulation policies.

The public worker may import this registry. It has no BDDL, benchmark
identifiers, geometric witnesses or host observations.
"""

from __future__ import annotations

from . import (
    groceries,
    libero_caddy,
    libero_cookware,
    libero_counter,
    libero_drawers,
    libero_microwave,
    libero_push,
    libero_setting,
    libero_shelf,
    libero_stack,
    libero_stove,
)

PATHS = {
    **libero_cookware.PATHS,
    **libero_drawers.PATHS,
    **libero_microwave.PATHS,
    **libero_push.PATHS,
    **libero_setting.PATHS,
    **libero_shelf.PATHS,
    "counter_transfer": libero_counter.PATH,
    "nest_and_serve": libero_stack.PATH,
    "stove_on": libero_stove.PATH,
    "stove_off": libero_stove.PATH,
    "stow_book": libero_caddy.PATH,
    "stow_vessel": libero_caddy.PATH,
    "basket": ("set_gripper",) + groceries.PATH,
    "double_basket": ("set_gripper",) + groceries.PATH * 2,
    "tray": groceries.PATH,
}


def interpret(instruction):
    if shelf := libero_shelf.requested(instruction):
        return shelf.goal
    if oven := libero_microwave.requested(instruction):
        return oven.goal
    if libero_stack.requested(instruction):
        return "nest_and_serve"
    if cookware := libero_cookware.requested(instruction):
        return cookware.goal
    if drawer := libero_drawers.requested(instruction):
        return drawer.goal
    if push := libero_push.requested(instruction):
        return push
    if effect := libero_stove.requested(instruction):
        return effect
    if libero_caddy.requested(instruction):
        return "stow_book"
    if libero_caddy.vessel(instruction):
        return "stow_vessel"
    if setting := libero_setting.requested(instruction):
        return "set_pair" if len(setting) == 2 else "set_table"
    if libero_counter.requested(instruction):
        return "counter_transfer"
    goods = groceries.requested(instruction)
    if 1 <= len(goods) <= 2 and len(set(goods)) == len(goods):
        if "tray" in instruction.lower():
            return "tray"
        return "basket" if len(goods) == 1 else "double_basket"
    return None


def execute(ctx, program):
    if program.goal != interpret(ctx.obs["instruction"]) or tuple(program.calls) != PATHS.get(program.goal):
        return "unsupported"
    if program.goal in ("stove_on", "stove_off"):
        return libero_stove.turn(ctx, program.goal)
    if program.goal in libero_push.PATHS:
        return libero_push.push(ctx, program.goal)
    if program.goal in libero_drawers.PATHS:
        return libero_drawers.execute(ctx, program.goal)
    if program.goal in libero_microwave.PATHS:
        return libero_microwave.execute(ctx, program.goal)
    if program.goal in libero_shelf.PATHS:
        return libero_shelf.execute(ctx, program.goal)
    if program.goal in libero_cookware.PATHS:
        return libero_cookware.execute(ctx, program.goal)
    if program.goal == "stow_book":
        return libero_caddy.stow(ctx)
    if program.goal == "stow_vessel":
        return libero_caddy.stow_vessel(ctx)
    if program.goal in libero_setting.PATHS:
        return libero_setting.serve(ctx)
    if program.goal == "counter_transfer":
        return libero_counter.place(ctx)
    if program.goal == "nest_and_serve":
        return libero_stack.execute(ctx)
    if program.goal in ("basket", "double_basket", "tray"):
        return groceries.pack(ctx)
    return "unsupported"
