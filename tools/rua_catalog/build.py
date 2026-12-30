"""Extract portable goals and verifier dependencies from pinned, unmodified simulator sources.

Run from the Alpha Gym root. No env construction, import of upstream Python or saved state deserialization.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

from alpha_gym.benchmarks.robocasa365.adapter import ROBOCASA_REVISION
from alpha_gym.catalog import rows
from alpha_gym.data_engine.util import digest, encode
from alpha_gym.simulations.isaac.behavior_challenge import REVISION

OUTPUT = Path("alpha_gym/data_engine/tasks/data")
LIBERO = ("libero_classic", "libero_pro")


def parse(text):
    """Read parenthesized BDDL as data. Preserve arity, ordered children, scopes and case."""
    stack: list[list] = [[]]
    for value in re.findall(r"[()]|[^\s()]+", re.sub(r";[^\n]*", "", text)):
        if value == "(":
            new: list = []
            stack[-1].append(new)
            stack.append(new)
        elif value == ")":
            if len(stack) <= 1:
                raise ValueError("Unexpected closing bracket")
            stack.pop()
        else:
            stack[-1].append(value)
    if len(stack) != 1 or len(stack[0]) != 1 or stack[0][0][0] != "define":
        raise ValueError("Invalid BDDL structure")
    parts = stack[0][0][1:]
    sections = {p[0]: p[1:] for p in parts}
    if len(sections) != len(parts):
        raise ValueError("Duplicate BDDL section")
    # bddl.parsing.parse_problem uses group[1]. Preserve any further clauses
    # separately so a requested authored effect never changes native scoring.
    goal, *extra = sections[":goal"]
    problem = dict(
        objects=sections[":objects"],
        fixtures=sections.get(":fixtures", []),
        initial=sections[":init"],
        goal=goal,
    )
    if extra:
        problem["unscored"] = extra
    return problem


def _verified(path, revision, folder):
    git = ["git", "--no-optional-locks", "-C", str(path)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError(f"Unexpected revision at {path}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", folder], check=True)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def libero(env, root):
    sources = root / "libero/libero/bddl_files"
    indexed = {_sha(f): f for f in sources.rglob("*.bddl")}
    for row in rows(env):
        file = indexed[row["bddl_sha256"]]
        yield dict(
            environment=env,
            task=row["id"],
            sha256=row["bddl_sha256"],
            revision=row["revision"],
            scenes=[row["scene"]],
            problem=parse(file.read_text()),
        )


def behavior(root, mapping):
    source = root / "bddl3/bddl/activity_definitions"
    knowledge = json.loads(mapping.read_text())
    catalog = {r["id"]: r["scene"] for r in rows("behavior_1k")}
    files = sorted(source.glob("*/problem0.bddl"))
    if {p.parent.name + "-0" for p in files} != set(knowledge["matches"]) or not catalog.keys() <= {
        p.parent.name for p in files
    }:
        raise ValueError("Knowledge base and activity definitions differ")
    for path in files:
        name = path.parent.name
        scenes = knowledge["matches"][name + "-0"]
        if not set(scenes) <= set(knowledge["scenes"]):
            raise ValueError("Unknown scene")
        problem = parse(path.read_text())
        goal = problem["goal"]
        conditions = goal[1:] if goal[0] == "and" else [goal]
        if digest(conditions) != knowledge["goals"][name + "-0"]:
            raise ValueError(f"BDDL parser disagreement for {name}")
        yield dict(
            environment="behavior_1k",
            task=name,
            sha256=_sha(path),
            revision=REVISION,
            scenes=scenes,
            challenge_scene=catalog.get(name),
            problem=problem,
        )


def _predicate_calls(method):
    """Candidate conditions only. The simulator's _check_success remains authoritative."""
    calls = []
    for node in ast.walk(method):
        if isinstance(node, ast.Compare):
            calls.append(["compare", ast.unparse(node)])
            continue
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if not name.startswith(("OU.", "self.", "check_", "MU.", "T.")):
            continue
        calls.append(
            [
                name,
                *(ast.unparse(v) for v in node.args if not isinstance(v, ast.Name) or v.id != "self"),
                *(ast.unparse(k) for k in node.keywords if k.arg != "env"),
            ]
        )
    return calls


def kitchen(root):
    location = "robocasa/environments/kitchen"
    _verified(root, ROBOCASA_REVISION, location)
    classes = {}
    for file in sorted((root / location).rglob("*.py")):
        for obj in ast.parse(file.read_text()).body:
            if isinstance(obj, ast.ClassDef):
                classes[obj.name] = (obj, file)
    for entry in rows("robocasa365"):
        name = entry["id"]
        cls, path = classes[name]
        chain = []
        while cls.name not in chain:
            chain.append(cls.name)
            verifier = next(
                (f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "_check_success"), None
            )
            if verifier:
                break
            cls, _ = classes[ast.unparse(cls.bases[0])]
        if verifier is None:
            raise ValueError(f"Missing native verifier for {name}")
        calls = _predicate_calls(verifier)
        owner, base_file = classes[cls.name]
        fixtures = sorted(
            {
                attr.attr
                for obj in (classes[name][0], owner)
                for attr in ast.walk(obj)
                if isinstance(attr, ast.Attribute)
                and isinstance(attr.value, ast.Name)
                and attr.value.id == "self"
                and not attr.attr.startswith("_")
            }
        )
        yield dict(
            environment="robocasa365",
            task=name,
            sha256=_sha(path),
            revision=ROBOCASA_REVISION,
            scenes=dict(exclude_layouts=entry["exclude_layouts"], exclude_styles=entry["exclude_styles"]),
            verifier=dict(owner=cls.name, sha256=_sha(base_file), dependencies=calls, attributes=fixtures),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*LIBERO, "robocasa", "behavior", "knowledge"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    results = []
    for env in LIBERO:
        results.extend(libero(env, getattr(args, env)))
    results.extend(kitchen(args.robocasa))
    results.extend(behavior(args.behavior, args.knowledge))
    if len(results) != 1671 or len({(r["environment"], r["task"]) for r in results}) != len(results):
        raise ValueError("Unexpected upstream task set")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "upstream.jsonl").write_text("".join(encode(r) + "\n" for r in results), encoding="utf8")
    licenses = {
        "LIBERO Classic and LIBERO-Pro": args.libero_classic / "LICENSE",
        "RoboCasa": args.robocasa / "LICENSE",
        "BEHAVIOR BDDL": args.behavior / "bddl3/LICENSE",
    }
    (OUTPUT / "UPSTREAM_LICENSES.txt").write_text(
        "\n\n".join(
            name + "\n" + "\n".join(line.rstrip() for line in file.read_text().strip().splitlines())
            for name, file in licenses.items()
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
