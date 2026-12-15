"""Build Alpha Gym's portable RoboCasa365 task index from both pinned registries."""

import argparse
import json
import re
from pathlib import Path

from alpha_gym.benchmarks.robocasa365.adapter import _registry, _tasks, runtime_identity

OUTPUT = Path(__file__).resolve().parents[1] / "alpha_gym/catalog/data/robocasa365.json"


def collect():
    identity = runtime_identity()
    registry = _registry()
    from robosuite.environments.base import REGISTERED_ENVS

    root = Path(identity["robocasa"]["source_root"])
    metadata = root / "docs/composite_tasks/task_attributes.json"
    attributes = json.loads(metadata.read_text(encoding="utf-8"))["tasks"]
    by_id = {item["name"]: item for item in attributes}
    datasets = _tasks(registry)
    groups = registry.TASK_SET_REGISTRY
    if len(attributes) != 365 or len(by_id) != 365 or len(datasets) != 317:
        raise ValueError("The pinned RoboCasa365 catalogs have changed")
    if not set(datasets) <= by_id.keys() <= REGISTERED_ENVS.keys():
        raise ValueError("RoboCasa365 metadata, dataset and registered task names disagree")
    for name, members in groups.items():
        if len(set(members)) != len(members) or set(members) - datasets.keys():
            raise ValueError(f"Unexpected RoboCasa365 task set: {name}")

    rows = []
    for task in [*datasets, *sorted(by_id.keys() - datasets.keys())]:
        item = by_id[task]
        cls = REGISTERED_ENVS[task]
        positions = {name: members.index(task) for name, members in groups.items() if task in members}
        rows.append(
            {
                "id": task,
                "label": re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", task),
                "category": "atomic" if item["activity"] == "Atomic" else "composite",
                "activity": item["activity"],
                "task_sets": list(positions),
                "task_set_positions": list(positions.values()),
                "horizon": datasets[task]["horizon"] if task in datasets else None,
                "exclude_layouts": sorted(set(map(int, cls.EXCLUDE_LAYOUTS))),
                "exclude_styles": sorted(set(map(int, cls.EXCLUDE_STYLES))),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed catalog differs")
    args = parser.parse_args()
    content = json.dumps(collect(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if content != OUTPUT.read_text(encoding="utf-8"):
            raise SystemExit("RoboCasa365 catalog is out of date. Regenerate in the pinned runtime.")
    else:
        OUTPUT.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
