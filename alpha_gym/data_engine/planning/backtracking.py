"""Offline search. Every branch gets a fresh simulator, its own trace and the same reset."""

from __future__ import annotations

import ast
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from ..cases import PILOTS, ROLES, example, validate
from ..execution.host import attempt
from ..harness.registry import registry
from ..util import digest, read, rows, write
from .optimization import rank
from .tamp import normal_choices


def implementation(index):
    """Bind shared execution code and the actual platform adapter to the program."""
    env = PILOTS[index][0]
    platform = {
        "dual_franka": {"franka", "franka_vision"},
        "libero_classic": {"libero", "libero_vision", "libero_rgb", "libero_weights"},
        "libero_pro": {"libero", "libero_vision", "libero_rgb", "libero_weights"},
        "robocasa365": {"mobile", "mobile_kitchen"},
        "behavior_1k": {"mobile", "mobile_r1pro"},
    }[env]
    root = Path(__file__).resolve().parents[1]
    files = [
        *root.glob("harness/**/*.py"),
        root / "execution/public.py",
        root / "execution/observations.py",
        root / "planning/regression.py",
        root / "planning/grounding.py",
    ]
    return digest(
        {
            str(p.relative_to(root)): ast.dump(ast.parse(p.read_text()))
            for p in files
            if p.parent.name != "adapters" or p.stem in platform or p.stem == "__init__"
        }
    )


def _evidence(folder, result, row):
    from ..datasets.verify import quality

    audit = read(folder / "audit.json")
    calls = list(rows(folder / "public/calls.jsonl"))
    return dict(
        case=row["id"],
        parent=row["parent_task"],
        robot=row["case"]["env_id"],
        group=row["scene_template"],
        layout=audit["fingerprint"],
        reset=result["reset"],
        success=result["success"] and quality(folder),
        qualified=result["qualified"],
        receipt=result["digest"],
        calls=result["calls"],
        steps=result["steps"],
        inferences=sum(x["caller"] == "provider" for x in calls),
        recovered=result["success"] and any(x["tool"] == "reobserve" for x in calls),
    )


def _compare(job):
    index, ordinal, root, active, options, initial = job
    row = example(index, ordinal)
    reference = None
    completed = {}
    for i, (key, program) in enumerate(active.items()):
        path = root / "episodes" / row["id"] / f"{i:02d}"
        result = (
            initial
            if i == 0 and initial is not None
            else attempt(row, path, frozen=program, phase=row["role"], expected_reset=reference, **options)
        )
        if "digest" not in result or result["program"] != key or not result["qualified"]:
            raise ValueError(f"Unpaired or invalid trial {path}: {result.get('reason')}")
        reference = result["reset"]
        completed[key] = _evidence(path, result, row)
    return completed


def search(index, directory, *, profile="robot_rgbd", models=None, managed=None, budget=8, workers=1):
    if not 1 <= budget <= 8 or workers < 1 or (index == 9 and workers != 1):
        raise ValueError("Invalid branch budget or worker count")
    if index == 9:
        raise ValueError("Radio supports qualification only. No frozen press capability yet.")
    root = Path(directory)
    options = dict(profile=profile, models=models or {}, managed=managed)
    root.mkdir(parents=True, exist_ok=False)
    code = implementation(index)
    first = example(index, 4)
    path = root / "episodes" / first["id"] / "00"
    initial = attempt(first, path, phase="search", **options)
    if "digest" not in initial:
        raise ValueError(f"Discovery failed: {initial.get('reason')}")
    teacher = read(path / "private/privileged_plan.json")
    if not teacher["alternatives"]:
        raise ValueError("No geometric teacher plan")
    tools = registry(validate(first).env_id, profile, models)
    candidates: dict = {}
    for choice in normal_choices(teacher, profile, tools, models or {}):
        program = asdict(choice)
        candidates[digest(program)] = program
        if len(candidates) >= budget:
            break
    write(root / "candidates.json", candidates)
    trials: dict = {k: [] for k in candidates}
    active = candidates
    for phase in ("search", "validation"):
        if phase == "validation":
            active = {k: v for k, v in candidates.items() if any(t["success"] for t in trials[k])}
            if not active:
                return dict(status="rejected", reason="no_screen_success")
        jobs = [(index, j, root, active, options, initial if j == 4 else None) for j in ROLES[phase]]
        # Compare different programs for a scene sequentially, parallelize independent scenes.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            batches = pool.map(_compare, jobs) if workers > 1 else map(_compare, jobs)
            for batch in batches:
                for key, trial in batch.items():
                    trials[key].append(trial)
                write(root / "trials.json", trials)
    if code != implementation(index):
        raise ValueError("Implementation changed during search")
    paired = {k: trials[k][4:] for k in active}
    ranking = rank(paired)
    write(root / "ranking.json", ranking)
    if not ranking:
        return dict(status="rejected", reason="no_validation_success")
    winner = ranking[0]["id"]
    evidence = trials[winner]
    if len({x["layout"] for x in evidence}) != 20:
        raise ValueError("Need 20 independent layouts")
    frozen = dict(
        schema="alpha_gym.tamp.frozen/v1",
        code=code,
        task=index,
        program=candidates[winner],
        evidence=evidence,
        ranking=ranking,
    )
    frozen["digest"] = digest(frozen)
    write(root / "frozen.json", frozen)
    return dict(status="frozen", summary=ranking[0], digest=frozen["digest"])


def load_frozen(path, index, profile, *, transfer=False):
    data = read(path)
    if data.pop("digest") != digest(data):
        raise ValueError("Frozen identity mismatch")
    validate_frozen(data, index, profile, transfer=transfer)
    if data["code"] != implementation(data["task"]):
        raise ValueError("Frozen identity mismatch")
    return data


def validate_frozen(data, index, profile, *, transfer=False):
    """Check archived evidence independently of the installed simulator revision."""
    if transfer:
        source = data["task"]
        if (
            type(source) is not int
            or source not in range(len(PILOTS))
            or source == index
            or PILOTS[index][0] != PILOTS[source][0]
        ):
            raise ValueError("Transfer requires a different parent task on the same platform")
        index = source
    if (
        data["schema"] != "alpha_gym.tamp.frozen/v1"
        or not data.get("code")
        or data["task"] != index
        or data["program"]["profile"] != profile
        or digest(data["program"]) != data["ranking"][0]["id"]
    ):
        raise ValueError("Frozen identity mismatch")
    evidence = data["evidence"]
    if (
        [t["case"] for t in evidence] != [example(index, i)["id"] for i in range(4, 24)]
        or len({t["layout"] for t in evidence}) != 20
        or data["ranking"][0]["wins"] != sum(t["success"] for t in evidence[4:])
        or data["ranking"][0]["trials"] != len(evidence[4:])
        or not all(t["qualified"] for t in evidence)
        or not all(any(t["success"] for t in group) for group in (evidence[:4], evidence[4:]))
    ):
        raise ValueError("Invalid screening evidence")
