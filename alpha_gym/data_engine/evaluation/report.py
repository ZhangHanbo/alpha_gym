"""Coverage reports keep unavailable, inconclusive and failed trials in the denominator."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from ..cases import build_manifest, validate
from ..datasets.verify import partial, quality, verify
from ..util import read, rows


def discover(roots, *, include_resets=False):
    paths = set()
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        for f in root.rglob("metadata.json"):
            record = read(f)
            if record.get("schema") == "alpha_gym.tamp/v1" or (
                include_resets and record.get("schema") == "alpha_gym.tamp.reset/v1"
            ):
                paths.add(f.parent.resolve())
    return sorted(paths)


def report(paths, role="pilot", profile="robot_rgbd"):
    index = defaultdict(list)
    layouts = defaultdict(set)
    scopes = defaultdict(set)
    for path in sorted({Path(p).resolve() for p in paths}):
        meta = read(path / "metadata.json")
        row = meta["row"]
        validate(row)
        if (path / "audit.json").exists():
            audit = read(path / "audit.json")
            if audit["safe"]:
                layouts[audit["fingerprint"]].add(row["id"])
                scopes[row["parent_task"]].add(row["role"])
        if row["role"] != role or profile != meta["profile"]:
            continue
        trial = dict(path=str(path), phase=meta["phase"])
        if (path / "failure.json").exists():
            failure = read(path / "failure.json")
            trial.update(
                status="busy" if failure["reason"].startswith("Busy") else "error",
                reason=failure["reason"],
                prefix=partial(path),
            )
        elif not (path / "result.json").exists():
            trial.update(partial(path))
        else:
            r = verify(path)
            eligible = r["qualified"] and quality(path)
            status = (
                "success" if r["success"] and eligible else "unqualified" if r["success"] else r["status"]
            )
            if status in {"episode_boundary", "success"} and not r["success"]:
                status = "native_failure"
            receipts = list(rows(path / "public/receipts.jsonl"))
            trial.update(
                status=status,
                steps=r["steps"],
                success=r["success"],
                digest=r["digest"],
                public_only=r.get("public_only", False),
                program=r["program"],
                calls=r["calls"],
                reason=receipts[-1]["result"].get("reason") if receipts and not r["success"] else None,
            )
        index[row["id"]].append(trial)
    cases = []
    for row in build_manifest(role)["records"]:
        trials = index[row["id"]]
        cases.append(
            dict(
                id=row["id"],
                task=row["case"]["task_id"],
                role=role,
                parent_task=row["parent_task"],
                goal=row["goal_family"],
                template=row["scene_template"],
                attempts=trials,
                status=(
                    "multiple_attempts" if len(trials) > 1 else trials[0]["status"] if trials else "missing"
                ),
            )
        )
    overlaps = sorted(sorted(ids) for ids in layouts.values() if len(ids) > 1)
    return dict(
        schema="alpha_gym.tamp.report/v1",
        profile=profile,
        role=role,
        counts=dict(Counter(c["status"] for c in cases)),
        cases=cases,
        attempt_counts=dict(Counter(t["status"] for c in cases for t in c["attempts"])),
        multi_attempt_cases=[c["id"] for c in cases if len(c["attempts"]) > 1],
        repeated_layouts=overlaps,
        parent_roles={p: sorted(s) for p, s in scopes.items()},
    )
