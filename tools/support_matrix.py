"""Update the shared environment table in the repository README."""

import argparse
from pathlib import Path

from alpha_gym import list_envs, list_tasks
from alpha_gym.envs.catalog import BEHAVIOR, CLASSIC_LIBERO, DISPLAY, LIBERO, ROBOCASA, agent_capability

README = Path(__file__).resolve().parents[1] / "README.md"
START = "<!-- alpha-gym:environments -->"
END = "<!-- alpha-gym:end -->"


def table():
    yield "| 环境 ID | 机器人 | 任务 | 指令录制 |"
    yield "|---|---|---|---|"
    for env_id in list_envs():
        if env_id in (CLASSIC_LIBERO, LIBERO, ROBOCASA):
            tasks = []
            summary = "由独立运行环境发现"
        elif env_id == BEHAVIOR:
            tasks = []
            summary = f"{len(list_tasks(env_id))} 个官方任务"
        else:
            tasks = list_tasks(env_id)
            summary = "、".join(f"`{task}`" for task in tasks)
        agents = []
        for task in tasks:
            if capability := agent_capability(env_id, task):
                mode = capability.get("when", {}).get("value")
                agents.append(f"`{task}`" + (f" ({mode})" if mode else ""))
        yield f"| `{env_id}` | {DISPLAY[env_id][2]} | {summary} | {'、'.join(agents) or '仅手动'} |"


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
