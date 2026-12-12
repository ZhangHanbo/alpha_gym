"""Check pinned planner revisions and apply the packaged safety patch idempotently."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def prepare(checkout: Path, *, build: bool = False) -> dict[str, str]:
    checkout = checkout.resolve()
    resources = Path(__file__).with_name("pddl")
    lock = json.loads((resources / "pddlstream.lock.json").read_text())
    revisions = {}
    for name, path, expected in (
        ("pddlstream", checkout, lock["commit"]),
        ("downward", checkout / "downward", lock["downward"]["commit"]),
    ):
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, found {actual}; checkout is not modified")
        revisions[name] = actual
    patch = str(resources / lock["required_patch"])
    command = ["git", "-C", str(checkout), "apply"]
    already = subprocess.run([*command, "--reverse", "--check", patch], capture_output=True).returncode == 0
    if not already:
        subprocess.run([*command, "--check", patch], check=True)
        subprocess.run([*command, patch], check=True)
    subprocess.run([*command, "--reverse", "--check", patch], check=True)
    if build:
        subprocess.run([sys.executable, "build.py", "release"], cwd=checkout / "downward", check=True)
    return {**revisions, "patch": "verified", "checkout": str(checkout)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("third_party/pddlstream"))
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.checkout, build=args.build), indent=2))


if __name__ == "__main__":
    main()
