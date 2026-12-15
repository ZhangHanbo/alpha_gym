"""Update the shared environment table in the repository README."""

import argparse
from pathlib import Path

from alpha_gym import list_envs, list_tasks
from alpha_gym.catalog import ALIASES, COMPOSE, EXTERNAL
from alpha_gym.catalog.native import DISPLAY

README = Path(__file__).resolve().parents[1] / "README.md"
START = "<!-- alpha-gym:environments -->"
END = "<!-- alpha-gym:end -->"


def table():
    yield "| Environment | Robot | Playground | Benchmark |"
    yield "| --- | --- | --- | --- |"
    for name in list_envs():
        robot = DISPLAY[ALIASES[name]][2].split(" (")[0]
        if name == "dual_franka":
            presets = f"Free play, block transfer, {len(list_tasks(name)) - 2} historical programs"
            protocol = f"`{COMPOSE}` · {len(list_tasks(COMPOSE))} programs"
        elif name in EXTERNAL:
            presets = {
                "libero_pro": "Seeded reset",
                "robocasa365": "Custom kitchens and 48 exploration tasks",
                "behavior_1k": "Train and public development",
            }.get(name, "—")
            benchmark = EXTERNAL[name]
            protocol = f"`{benchmark}` · {len(list_tasks(benchmark))} tasks"
        else:
            presets = ", ".join(t.replace("_", " ") for t in list_tasks(name))
            protocol = "—"
        yield f"| `{name}` | {robot} | {presets} | {protocol} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original = README.read_text(encoding="utf-8")
    before, section = original.split(START)
    _, after = section.split(END)
    updated = "\n".join((before + START, *table(), END + after))
    if updated != original:
        if args.check:
            parser.exit(1, "Refresh the environment table with python -m tools.support_matrix\n")
        README.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
