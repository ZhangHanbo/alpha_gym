"""Mobile manipulation tools. Request capabilities by embodiment and sensor profile."""

from __future__ import annotations

from . import kitchen_counter_door, kitchen_oven_dial, mobile_kitchen, mobile_r1pro
from .kitchen_packing import PackingMap
from .restock_order import ORDER

KITCHEN_TOOLS = ("close", "carry", "locate", "move_to_pose", "move_base")
R1PRO_TOOLS = ("press", "locate", "move_to_pose", "move_base")
TOOLS = tuple(dict.fromkeys(KITCHEN_TOOLS + R1PRO_TOOLS))


class Mobile:
    def __init__(self, ctx):
        from .kitchen_burner import Dial
        from .kitchen_microwave import Panel

        self.ctx = ctx
        self.packing = PackingMap()
        self.panel = Panel()
        self.dial = Dial()
        self._oven_shift = None

    def execute(self, tool: str, **args) -> dict:
        ctx = self.ctx
        # A measured correction can only authorize the immediately following
        # base motion. A failed call or intervening command invalidates it.
        oven_shift, self._oven_shift = self._oven_shift, None
        if ctx.profile == "benchmark_rgb" and ctx.env_id == "robocasa365":
            cameras = getattr(ctx, "obs", {}).get("cameras", {})
            if not cameras or any(set(view) != {"rgb"} for view in cameras.values()):
                return dict(status="unsupported", reason="fixed_stereo_rgb_required")
        elif ctx.env_id == "behavior_1k" and getattr(ctx, "toolset", None) == "r1pro_stereo":
            cameras = getattr(ctx, "obs", {}).get("cameras", {})
            if (
                ctx.profile != "benchmark_rgb"
                or "head" not in cameras
                or any(set(view) != {"rgb"} for view in cameras.values())
            ):
                return dict(status="unsupported", reason="onboard_rgb_required")
        elif ctx.profile != "robot_rgbd":
            return dict(status="unsupported", reason="calibrated_depth_required")
        if ctx.env_id == "robocasa365" and tool == "locate" and "query" in args:
            from . import kitchen_burner, kitchen_doors, kitchen_microwave

            if set(args) == {"query"} and args["query"] in (kitchen_burner.ROW, kitchen_burner.DIAL):
                return self.dial.read(ctx, args["query"])
            if set(args) == {"query"} and args["query"] in kitchen_doors.QUERIES.values():
                result = kitchen_doors.locate(ctx.obs, args["query"], profile=ctx.profile)
                if args["query"] in kitchen_oven_dial.QUERIES.values() and kitchen_oven_dial.valid(result):
                    self._oven_shift = kitchen_oven_dial.translation(result["position"])
                if args["query"] == kitchen_counter_door.QUERY and kitchen_counter_door.valid(result):
                    self._oven_shift = kitchen_counter_door.translation(result["position"])
                return result

            if set(args) == {"query"} and args["query"] in (
                kitchen_microwave.QUERY,
                kitchen_microwave.ESTIMATE,
                kitchen_microwave.WRIST,
            ):
                return self.panel.locate(ctx.obs, args["query"])
        if ctx.env_id == "robocasa365" and (tool == "carry" or "query" in args):
            if ctx.obs.get("instruction", "").startswith(ORDER):
                if tool == "locate" and set(args) == {"query"}:
                    return self.packing.locate(ctx.obs, args["query"])
                if tool == "carry" and set(args) == {"object", "target"}:
                    return self.packing.carry(ctx, **args)
                return dict(status="refused", reason="invalid_packing_request")
            if "query" in args:
                return dict(status="refused", reason="invalid_query")
        if args and tool in ("close", "carry", "press"):
            return dict(status="refused", reason="unexpected_arguments")
        if ctx.env_id == "robocasa365" and tool in KITCHEN_TOOLS:
            if tool == "move_base":
                from . import kitchen_burner, kitchen_doors, kitchen_slide

                goal = kitchen_doors.request(getattr(ctx, "obs", {}).get("instruction", ""))
                if goal in kitchen_oven_dial.QUERIES or goal == kitchen_counter_door.OPEN:
                    return kitchen_oven_dial.reposition(ctx, oven_shift, **args)

                if kitchen_burner.burner(getattr(ctx, "obs", {}).get("instruction", "")):
                    return self.dial.move(ctx, **args)
                return kitchen_slide.retreat(ctx, **args)
            if tool == "move_to_pose":
                return mobile_kitchen.servo(ctx, **args)
            if tool == "locate":
                return mobile_kitchen.locate(ctx.obs, **args)
            return mobile_kitchen.perform(ctx, tool)
        if ctx.env_id == "behavior_1k" and tool in R1PRO_TOOLS:
            if tool == "move_base":
                return mobile_r1pro.move_base(ctx, **args)
            if getattr(ctx, "toolset", None) in {"r1pro_toggle", "r1pro_stereo"}:
                from . import r1pro_toggle

                if tool == "move_to_pose":
                    return r1pro_toggle.servo(ctx, **args)
                if tool == "locate":
                    if ctx.toolset == "r1pro_stereo":
                        from . import r1pro_stereo

                        return r1pro_stereo.locate(ctx, **args)
                    return r1pro_toggle.locate(ctx)
                return r1pro_toggle.press(ctx)
            if tool == "move_to_pose":
                return mobile_r1pro.servo(ctx, **args)
            if tool == "locate":
                return mobile_r1pro.locate(ctx)
            return mobile_r1pro.press(ctx)
        return dict(status="unsupported", reason="embodiment_missing_capability")
