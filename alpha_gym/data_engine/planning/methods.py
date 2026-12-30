"""Host-side task-specific candidate methods. A candidate is not a motion or a native success."""

from __future__ import annotations

from ..tasks.upstream import admission, definition
from .goals import ground, needs, object_groups

# Each tuple describes alternative refinements of a single signed effect.
_TRANSFER = ("pinch lift transport lower release retreat", "side_grasp lift transport lower release retreat")
_METHODS = {
    "on": _TRANSFER,
    "ontop": _TRANSFER,
    "in": _TRANSFER,
    "inside": _TRANSFER,
    "nextto": _TRANSFER,
    "under": _TRANSFER,
    "touching": _TRANSFER,
    "overlaid": ("grasp spread align release",),
    "draped": ("grasp lift drape release",),
    "open": ("grasp_handle pull release", "grasp_handle swing release"),
    "close": ("push retreat", "grasp_handle swing release"),
    "turnon": ("press retreat", "grasp_knob rotate release"),
    "turnoff": ("press retreat", "grasp_knob rotate release"),
    "toggled_on": ("press retreat", "grasp_knob rotate release"),
    "attached": ("grasp align insert release", "grasp align fasten release"),
    "covered": ("dispense spread", "grasp apply wipe release"),
    "filled": ("align_with_source start_flow monitor_level stop_flow", "grasp align pour restore release"),
    "contains": ("grasp align pour restore release", *_TRANSFER),
    "saturated": ("grasp immerse lift release",),
    "folded": ("grasp_edge lift fold align release",),
    "unfolded": ("grasp_edge spread release",),
    "cooked": ("load heat monitor stop_heat",),
    "hot": ("load heat monitor stop_heat",),
    "frozen": ("load cool monitor",),
    "real": ("bind_transition_inputs satisfy_transition_preconditions apply_transition",),
    "broken": ("stabilize apply_force release",),
    "on_fire": ("activate_heat_source monitor",),
}
_INVERSE = {
    "open": _METHODS["close"],
    "close": _METHODS["open"],
    "covered": ("grasp_cleaner wipe release", "rinse drain"),
    "filled": ("grasp tilt empty restore release",),
    "contains": ("extract transfer release", "pour restore"),
    "folded": _METHODS["unfolded"],
    "unfolded": _METHODS["folded"],
    "frozen": ("thaw monitor",),
    "hot": ("cool monitor",),
    "saturated": ("grasp wring release",),
    "attached": ("grasp detach retreat release",),
    "on_fire": ("deactivate_heat_source extinguish monitor",),
    "real": ("bind_consuming_transition apply_transition",),
}


def _method(atom, desired):
    op, *objects = atom
    paths = _METHODS[op] if desired else _INVERSE.get(op, _METHODS[op])
    if not desired and op in {"on", "in", "ontop", "inside", "touching", "nextto", "under"}:
        paths = ("grasp lift move_clear release retreat",)
    return dict(predicate=op, arguments=objects, desired=desired, alternatives=[s.split() for s in paths])


def _kitchen(item):
    """Native success checks are arbitrary Python. Keep their guards separate from candidate skills."""
    name = item["task"]
    conditions = item["verifier"]["dependencies"]
    routes = []
    for prefix, op in (("Open", "open"), ("Close", "close"), ("TurnOn", "turnon"), ("TurnOff", "turnoff")):
        if name.startswith(prefix):
            routes.append(_method((op, name.removeprefix(prefix)), True))
            break
    if name in {"WashLettuce", "StirVegetables", "FillBlenderJug"}:
        action = {"WashLettuce": "rinse", "StirVegetables": "stir", "FillBlenderJug": "fill"}[name]
        routes.append(
            dict(
                predicate="maintain",
                arguments=conditions[0][1:],
                desired=True,
                alternatives=[["align", action, "monitor_duration", "stop"]],
            )
        )
    for check, *args in conditions:
        predicate = {
            "check_obj_in_receptacle": "inside",
            "obj_inside_of": "inside",
            "check_obj_fixture_contact": "ontop",
            "check_rack_contact": "ontop",
            "check_item_in_bowl": "inside",
            "check_contact": "touching",
            "check_obj_any_counter_contact": "ontop",
            "check_obj_under_water": "covered",
            "check_obj_location_on_stove": "ontop",
            "_check_obj_location_on_stove": "ontop",
        }.get(check.split(".")[-1])
        if predicate:
            # A helper can be negated, temporally gated, or part of an OR. Do not
            # treat all referenced relations as a conjunction of positive literals.
            routes.append(
                dict(check=check, arguments=args, alternatives=[s.split() for s in _METHODS[predicate]])
            )
    if not routes:
        routes.append(
            dict(
                check="native",
                arguments=[name],
                alternatives=[["observe_fixture", "select_affordance", "manipulate", "reobserve"]],
            )
        )
    return routes


def compile_methods(ref, *, facts=None, wildcards=None):
    """Ground the current goal frontier. Recompute it after each confirmed transition."""
    item = definition(ref)
    result = dict(
        task=ref,
        version=item["revision"],
        source_sha256=item["sha256"],
        admission=admission(ref),
        status="candidates",
        native_check_required=True,
    )
    if item["environment"] == "robocasa365":
        return dict(**result, methods=_kitchen(item), verifier=item["verifier"])
    problem = item["problem"]
    pending = [
        obj
        for objs in object_groups(problem["objects"]).values()
        for obj in objs
        if obj.endswith("_*") and not (wildcards or {}).get(obj)
    ]
    if pending:
        return {**result, "methods": [], "status": "requires_scene_binding", "wildcards": pending}
    expr = ground(problem, wildcards=wildcards)
    frontier = list(dict.fromkeys(needs(expr, facts or {})))
    return dict(
        **result,
        methods=[_method(atom, value) for atom, value in frontier],
        goal=expr,
        unscored=problem.get("unscored", []),
    )
