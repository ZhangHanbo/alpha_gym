"""Mobile manipulation tools. Request capabilities by embodiment and sensor profile."""

from __future__ import annotations

from . import mobile_kitchen, mobile_r1pro

KITCHEN_TOOLS = ("close", "carry", "locate", "move_to_pose")
R1PRO_TOOLS = ("press", "locate", "move_to_pose", "move_base")
TOOLS = tuple(dict.fromkeys(KITCHEN_TOOLS + R1PRO_TOOLS))


class Mobile:
    def __init__(self, ctx):
        self.ctx = ctx

    def execute(self, tool: str, **args) -> dict:
        ctx = self.ctx
        if ctx.profile != "robot_rgbd":
            return dict(status="unsupported", reason="calibrated_depth_required")
        if args and tool in ("close", "carry", "press"):
            return dict(status="refused", reason="unexpected_arguments")
        if ctx.env_id == "robocasa365" and tool in KITCHEN_TOOLS:
            if tool == "move_to_pose":
                return mobile_kitchen.servo(ctx, **args)
            if tool == "locate":
                return mobile_kitchen.locate(ctx.obs, **args)
            return mobile_kitchen.perform(ctx, tool)
        if ctx.env_id == "behavior_1k" and tool in R1PRO_TOOLS:
            if tool == "move_base":
                return mobile_r1pro.move_base(ctx, **args)
            if tool == "move_to_pose":
                return mobile_r1pro.servo(ctx, **args)
            if tool == "locate":
                return mobile_r1pro.locate(ctx)
            return mobile_r1pro.press(ctx)
        return dict(status="unsupported", reason="embodiment_missing_capability")
