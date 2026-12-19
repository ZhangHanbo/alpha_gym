"""Private, outcome-blind reset inventory for research releases."""

from __future__ import annotations

from ..cases import ROLES, example, validate
from ..util import digest, read


def split_inventory(paths):
    """Read reset audits only. Do not open outcomes or student observations."""
    inventory = {}
    for path in paths:
        row = read(path / "metadata.json")["row"]
        validate(row)
        if row["role"] not in {"search", "validation", "research_test"}:
            continue
        audit = read(path / "audit.json")
        layout = audit["fingerprint"]
        if audit["safe"] is not True or not isinstance(layout, str) or not layout:
            raise ValueError("Invalid split audit")
        if inventory.setdefault(row["id"], layout) != layout:
            raise ValueError("Inconsistent reset for one split case")
    return inventory


def check_inventory(inventory, tasks, layouts):
    if not tasks:
        raise ValueError("No eligible episodes for audited release")
    required = {
        example(task, ordinal)["id"]
        for task in tasks
        for role in ("search", "validation", "research_test")
        for ordinal in ROLES[role]
    }
    missing = required - inventory.keys()
    if missing:
        raise ValueError(f"Incomplete split inventory: {len(missing)} missing resets")
    if len(set(inventory.values())) != len(inventory):
        raise ValueError("Repeated layout in split inventory")
    if layouts.intersection(inventory.values()):
        raise ValueError("Training layout overlaps split inventory")
    return digest(inventory)


def reset_inventory(task, output, managed=None):
    """Collect private split identities without dispatching a policy."""
    from ..execution.host import open_case
    from ..privileged.state import audit, state
    from ..util import write

    output.mkdir(parents=True, exist_ok=False)
    for role in ("search", "validation", "research_test"):
        for ordinal in ROLES[role]:
            row = example(task, ordinal)
            case = validate(row)
            with open_case(case, managed) as env:
                obs, info = env.reset()
                if info.get("control_step", 0) != 0 or info.get("success"):
                    raise ValueError("Invalid initial observation")
                check = audit(env, obs, state(env, info))
            folder = output / row["id"]
            write(folder / "audit.json", check)
            write(folder / "metadata.json", dict(schema="alpha_gym.tamp.reset/v1", row=row))
    inventory = split_inventory(output.iterdir())
    return dict(resets=len(inventory), split_inventory_digest=check_inventory(inventory, {task}, set()))
