"""Extract only public identifiers from installed or zipped simulator assets."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


def activities(challenge, tasks):
    if challenge.is_dir():
        files = (
            str(p.relative_to(challenge))
            for root in ("scenes", "scene_test/public")
            for p in (challenge / root).glob("*/json/*_instances/*-tro_state.json")
        )
    else:
        with ZipFile(challenge) as archive:
            files = archive.namelist()
    index = defaultdict(list)
    for name in files:
        match = re.search(r"_(\d+)_template-tro_state.json$", name)
        if match:
            index[name.rsplit("/", 1)[0]].append(int(match[1]))
    result = []
    for activity in json.loads(tasks.read_text())["tasks"]:
        scene, name = activity["scene_model"], activity["id"]
        directory = f"{scene}/json/{scene}_task_{name}_instances"
        train = sorted(index[f"scenes/{directory}"])
        public = sorted(index[f"scene_test/public/{directory}"])
        if (
            len(train) != 300
            or train != list(range(train[0], train[0] + 300))
            or public != list(range(301, 321))
        ):
            raise ValueError(f"Unexpected instance population for {name}")
        result.append(
            dict(
                id=name,
                label=activity["name"],
                instruction=activity.get("instruction", activity["name"]),
                scene=scene,
                rooms=activity["rooms"],
                train_start=train[0],
            )
        )
    if len(result) != 100:
        raise ValueError("Incomplete challenge directory")
    return sorted(result, key=lambda item: item["id"])


def mobile_layouts(mobile):
    from alpha_gym.catalog.mobile import from_manifest

    return from_manifest(mobile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--mobile", type=Path)
    args = parser.parse_args()
    if args.mobile:
        print(json.dumps(mobile_layouts(args.mobile), ensure_ascii=False, indent=2))
    elif args.challenge and args.tasks:
        print(json.dumps(activities(args.challenge, args.tasks), ensure_ascii=False, indent=2))
    else:
        parser.error("Expected --mobile MANIFEST or --challenge DIRECTORY_OR_ZIP --tasks TASK_JSON")
