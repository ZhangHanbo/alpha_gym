"""Portable training recipes. No runtime imports or executable code in manifests."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache

from alpha_gym.catalog import rows

from ..cases import PILOTS, training_tasks
from ..util import digest

ENVIRONMENTS = ("dual_franka", "libero_classic", "libero_pro", "robocasa365", "behavior_1k")
_GOAL = (
    "drawer",
    "placement",
    "placement",
    "drawer",
    "placement",
    "push",
    "placement",
    "turn",
    "placement",
    "placement",
)
_KITCHEN = (
    "CloseDrawer",
    "PickPlaceCounterToDrawer",
    "TurnOffMicrowave",
    "OpenMicrowave",
    "PickPlaceCounterToMicrowave",
)
_BEHAVIOR = ("turning_on_radio", "boxing_books_up_for_storage", "bringing_water")


def _family(env, row):
    name = row["id"]
    if env.startswith("libero"):
        return _GOAL[int(name.split("/")[1])] if row["suite"] == "goal" else row["suite"]
    if env == "robocasa365":
        if "Drawer" in name:
            return "drawer"
        if name.startswith("PickPlace"):
            return "placement"
        return "appliance" if row["category"] == "atomic" else "composition"
    if env == "behavior_1k":
        return "press" if name == "turning_on_radio" else "mobile"
    return "composition" if "train_pair" in name else "placement"


def _parent(env, row):
    # All translations and perturbations of an upstream task are kept together.
    # Some Pro tasks even have different IDs but identical goals.
    if env.startswith("libero"):
        return f"libero/{row['suite']}/{row['id'].split('/')[1]}"
    return f"{env}/{row['id']}"


def _native(env, row):
    task_id = row["id"]
    index = PILOTS.index((env, task_id)) if (env, task_id) in PILOTS else None
    return dict(
        id=f"{env}/{task_id}",
        environment=env,
        task_id=task_id,
        family=_family(env, row),
        instruction=row.get("instruction", row["label"]),
        parent_task=_parent(env, row),
        pilot_index=index,
        scene_template=row.get("scene", env),
        verifier="native/v1",
        roles={},
        initial=["!native"],
        goal=["native"],
        constraints=[],
        process=[],
        origin="native",
    )


def _compose(base, level):
    """A new ordered task over the existing bowl / plate scene, with a bound cabinet role."""
    # Native /8 terminates on placement, so this adds a prerequisite that must be
    # achieved first. It never changes stepping, horizon, or a BDDL success check.
    return {
        **base,
        "id": f"{base['id']}@open_{level}",
        "family": "composition",
        "verifier": "drawer_then_placement/v1",
        "origin": "generated",
        "pilot_index": None,
        "instruction": f"Open the {level} drawer, keep it open and then put the bowl on the plate.",
        "roles": {"drawer": "articulated_container", "object": "movable", "target": "support"},
        "bindings": {"drawer": level, "object": "bowl", "target": "plate"},
        "initial": ["!open(drawer)", "!native"],
        "goal": ["open(drawer)", "native"],
        "constraints": ["intact(object)", "safe"],
        "process": ["open(drawer)", "native"],
    }


@lru_cache(maxsize=len(ENVIRONMENTS))
def _catalog(environment):
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Unknown training environment {environment!r}")
    result = {}
    eligible = set(training_tasks().get(environment, ()))
    for row in rows(environment):
        if environment in ("dual_franka", "robocasa365") and row["id"] not in eligible:
            continue
        base = _native(environment, row)
        result[base["id"]] = base
        if base["id"] == "libero_classic/libero_goal/8":
            from .service import recipe

            service = recipe(base)
            result[service["id"]] = service
        if environment.startswith("libero") and row["id"] in {"libero_goal/8", "libero_goal_swap/8"}:
            for level in ("top", "middle", "bottom"):
                child = _compose(base, level)
                result[child["id"]] = child
                if environment == "libero_classic" and level == "middle":
                    from .scenes import CLEAR_DRAWER

                    ref = child["id"] + "_clear"
                    template = "drawer_clear/v1"
                    result[ref] = dict(
                        child,
                        id=ref,
                        scene_template=template,
                        layout=dict(version=template, regions=deepcopy(CLEAR_DRAWER)),
                    )
    return result


def registered(task_ref):
    if not isinstance(task_ref, str):
        raise ValueError("Expected a training task reference")
    if task_ref.endswith("@language"):
        from .language import CORRECTIONS, SUFFIX, recipe

        source = task_ref.removesuffix(SUFFIX)
        if source not in CORRECTIONS:
            raise ValueError(f"Unknown training task {task_ref!r}")
        return recipe(registered(source))
    if task_ref == "robocasa365/CloseDrawer@restock":
        from .restock import recipe

        return recipe(registered("robocasa365/CloseDrawer"))
    if task_ref.endswith("@paired"):
        from .pairs import paired_task

        return paired_task(task_ref)
    env = task_ref.partition("/")[0]
    try:
        return deepcopy(_catalog(env)[task_ref])
    except KeyError:
        raise ValueError(f"Unknown training task {task_ref!r}") from None


def check_task(task):
    if not isinstance(task, dict) or digest(task) != digest(registered(task.get("id"))):
        raise ValueError("Unregistered or changed task recipe")
    return task


def _starter(task):
    env = task["environment"]
    native = task["task_id"]
    if env.startswith("libero"):
        return native.startswith(("libero_goal/", "libero_goal_swap/"))
    if env == "dual_franka":
        return task["pilot_index"] is not None
    return native in (_KITCHEN if env == "robocasa365" else _BEHAVIOR)


def generate_tasks(environment, families=None):
    """Select the starter matrix, exact IDs, families or ['all'] from eligible training assets."""
    specs = _catalog(environment)
    if families is None:
        selected = [task for task in specs.values() if _starter(task)]
    else:
        requested = {families} if isinstance(families, str) else set(families)
        known = {"all"}
        selected = []
        if environment == "libero_pro":
            from .language import CORRECTIONS, SUFFIX

            for ref in CORRECTIONS:
                names = {ref + SUFFIX, ref.partition("/")[2] + SUFFIX}
                known.update(names)
                if requested & names:
                    selected.append(registered(ref + SUFFIX))
        if environment == "robocasa365":
            names = {"restock", "CloseDrawer@restock", "robocasa365/CloseDrawer@restock"}
            known.update(names)
            if requested & names:
                selected.append(registered("robocasa365/CloseDrawer@restock"))
        for task in specs.values():
            keys = {task["family"], task["id"], task["id"].partition("/")[2]}
            known.update(keys)
            if "all" in requested or requested & keys:
                selected.append(task)
        if not requested or requested - known:
            raise ValueError(f"Unknown task selection {requested - known} for {environment}")
    return deepcopy(sorted(selected, key=lambda t: (t["pilot_index"] is None, t["pilot_index"], t["id"])))
