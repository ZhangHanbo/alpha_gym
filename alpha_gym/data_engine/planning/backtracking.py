"""Offline search. Every branch gets a fresh simulator, its own trace and the same reset."""

from __future__ import annotations

import ast
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from alpha_gym.simulations.pool.threads import configure_worker

from ..cases import PILOTS, ROLES, example, validate
from ..execution.isolation import screen
from ..harness.registry import R1PRO_PROFILES, registry
from ..tasks import generate_cases, registered, related_parents
from ..tasks.kitchen_screen import attempts, first_trial, reserve, screened_row, with_losses
from ..util import digest, read, rows, write
from .optimization import rank
from .tamp import normal_choices


def _row(index, ordinal):
    if isinstance(index, str):
        return generate_cases([registered(index)], ordinal + 1)["records"][ordinal]
    return example(index, ordinal)


def implementation(index):
    """Bind shared execution code and the actual platform adapter to the program."""
    env = registered(index)["environment"] if isinstance(index, str) else PILOTS[index][0]
    # Include every family member. A newly factored perception or motion
    # module must not silently fall outside the frozen policy identity.
    families: tuple[str, ...]
    if env.startswith("libero"):
        families = ("libero", "groceries", "grocery_", "service_order")
        if isinstance(index, str) and index.endswith("@service"):
            families += ("service_",)
    else:
        families = {
            "dual_franka": ("franka",),
            "robocasa365": ("mobile_kitchen", "kitchen_", "restock_"),
            "behavior_1k": ("mobile_r1pro", "r1pro_"),
        }[env]
    shared = {"__init__", "mobile"} if env in ("robocasa365", "behavior_1k") else {"__init__"}
    root = Path(__file__).resolve().parents[1]
    files = [
        *root.glob("harness/**/*.py"),
        root / "execution/host.py",
        root / "execution/divergence.py",
        root.parent / "simulations/runtime/__init__.py",
        root.parent / "simulations/state/__init__.py",
        root / "execution/isolation.py",
        root / "execution/public.py",
        root / "privileged/state.py",
        root / "execution/observations.py",
        root / "execution/decisions.py",
        root / "tasks/bindings.py",
        *root.glob("verification/*.py"),
        root / "planning/regression.py",
        root / "planning/grounding.py",
    ]
    if env in ("libero_pro", "libero_classic"):
        files.extend([root.parent / "benchmarks" / name for name in ("libero_reset.py", f"{env}/adapter.py")])
    if env in ("robocasa365", "behavior_1k"):
        files.append(root.parent / "benchmarks" / env / "adapter.py")
    if env == "robocasa365":
        files.append(root / "tasks/kitchen_screen.py")
    if env == "behavior_1k":
        files.extend((root.parent / "simulations/isaac/behavior_challenge").glob("*.py"))
    if isinstance(index, str) and registered(index)["origin"] == "generated":
        files.extend([root / "tasks/scenes.py", root / "planning/ordered.py"])
    if isinstance(index, str) and index.endswith("@language"):
        files.append(root / "tasks/language.py")
    if isinstance(index, str) and index.endswith("@service"):
        files.extend([root / "tasks/service.py", root / "tasks/handoffs.py"])
    if isinstance(index, str) and index.endswith("@restock"):
        files.extend(
            [
                root / "tasks/restock.py",
                root / "tasks/handoffs.py",
                root.parent / "benchmarks/robocasa365/adapter.py",
            ]
        )
    if isinstance(index, str) and index.endswith("@paired"):
        files.extend(
            [
                root / "tasks/pairs.py",
                root / "tasks/paired_scenes.py",
                root / "planning/conditional.py",
                root / "execution/host.py",
                root / "recording/segments.py",
            ]
        )
    sources = {
        str(p.relative_to(root) if root in p.parents else p.relative_to(root.parent)): ast.dump(
            ast.parse(p.read_text())
        )
        for p in files
        if p.parent.name != "adapters" or p.stem in shared or p.stem.startswith(families)
    }
    if env.startswith("libero") or env == "robocasa365":
        from hashlib import sha256

        weights = (
            ("stop_key.npz", "appliances.npz", "mechanisms.npz", "contours.npz", "toaster_oven.npz")
            if env == "robocasa365"
            else ("goods_rgb.npz", "landmarks.npz")
        )
        for filename in weights:
            resource = root / "harness/adapters/data" / filename
            sources[str(resource.relative_to(root))] = sha256(resource.read_bytes()).hexdigest()
    return digest(sources)


def _evidence(folder, result, row):
    from ..datasets.verify import quality
    from ..failures import recoveries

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
        recovered=result["success"] and bool(recoveries(folder, result)),
    )


def _compare(job):
    index, ordinal, root, active, options, initial = job
    row = _row(index, ordinal)
    from alpha_gym.simulations.pool import SimulatorPool

    with SimulatorPool() as pool:
        return _paired(row, root, active, options, initial, pool)


def _paired(row, root, active, options, initial, pool):
    reference = None
    completed = {}
    for i, (key, program) in enumerate(active.items()):
        if i == 0:
            row, result, losses = (
                initial
                if initial is not None
                else first_trial(row, root, screen, pool=pool, frozen=program, **options)
            )
        path = root / "episodes" / row["id"] / f"{i:02d}"
        if i:
            result = screen(
                row, path, pool=pool, frozen=program, phase=row["role"], expected_reset=reference, **options
            )
        if result.get("error_type") == "PhysicsClockError" and row.get("task_ref"):
            from ..execution.divergence import failed_screen

            item = failed_screen(path, row, key, options["profile"], options["toolset"])
            if reference is not None and item["reset"] != reference:
                raise ValueError("Clock failure belongs to a different reset")
            reference = item["reset"]
            completed[key] = with_losses(item, losses)
            continue
        if "digest" not in result or result["program"] != key or not result["qualified"]:
            raise ValueError(f"Unpaired or invalid trial {path}: {result.get('reason')}")
        if row.get("task_ref") and row["case"]["env_id"].startswith("libero"):
            if not read(path / "audit.json").get("cross_edition_checked"):
                raise ValueError("Registered search requires both LIBERO archives")
        reference = result["reset"]
        completed[key] = with_losses(_evidence(path, result, row), losses)
    return completed


def search(
    index,
    directory,
    *,
    profile="robot_rgbd",
    models=None,
    managed=None,
    budget=8,
    workers=1,
    toolset="skills",
    qualification=None,
    resume=False,
):
    if not 1 <= budget <= 8 or workers < 1 or (index == 9 and workers != 1):
        raise ValueError("Invalid branch budget or worker count")
    approved = None
    if isinstance(index, str):
        task = registered(index)
        if task["origin"] == "generated":
            if not qualification:
                raise ValueError("Authored task requires verifier tests and physical qualification")
            signed = read(qualification)
            if digest({k: v for k, v in signed.items() if k != "sha256"}) != signed.get("sha256"):
                raise ValueError("Qualification digest mismatch")
            checks = {
                r["id"]: r for r in signed["records"] if r["task_ref"] == index and r["status"] == "valid"
            }
            if not any(c["teacher_solved"] and c.get("verifier_tests") for c in checks.values()) or not all(
                checks.get(_row(index, i)["id"], {}).get("verifier_valid")
                and checks[_row(index, i)["id"]]["role"] == _row(index, i)["role"]
                for i in range(4, 24)
            ):
                raise ValueError("Missing independent verification evidence")
            approved = signed["sha256"]
    if index == 9 or (
        isinstance(index, str)
        and task["environment"] == "behavior_1k"
        and not (
            index == "behavior_1k/turning_on_radio"
            and R1PRO_PROFILES.get(toolset) == profile
            and managed
            and not models
            and workers == 1
        )
    ):
        raise ValueError("Legacy radio supports qualification only. Use a managed R1Pro training run")
    root = Path(directory)
    options = dict(profile=profile, models=models or {}, managed=managed, toolset=toolset)
    root.mkdir(parents=True, exist_ok=resume)
    code = implementation(index)
    signature = dict(
        code=code,
        index=index,
        profile=profile,
        models=digest(models or {}),
        budget=budget,
        toolset=toolset,
        approved=approved,
    )
    header = root / "screening.json"
    if header.exists():
        if read(header) != signature:
            raise ValueError("Screening implementation or inputs changed")
    elif any(root.iterdir()):
        raise ValueError("Unidentified screening directory")
    else:
        write(header, signature)
    # A particular kitchen can be unsolvable for the geometric sampler.
    # Try the other training resets for discovery, but keep *every* screen
    # in the paired evaluation of any program that is found.
    for ordinal in ROLES["search"]:
        first = _row(index, ordinal)
        target = root / "discovery" / first["id"]
        if target.exists():
            failure = read(target / "failure.json")
            recorded = read(target / "metadata.json")["row"]
            expected = reserve(first, recorded["kitchen_draw"]) if "kitchen_draw" in recorded else first
            if (
                recorded != expected
                or failure["case"] != expected["id"]
                or failure["reason"] != "Teacher found no geometric witness"
            ):
                raise ValueError("Invalid discovery receipt")
            continue
        initial = first_trial(first, root, screen, **options)
        first, result, _ = initial
        path = root / "episodes" / first["id"] / "00"
        if "digest" in result or (first.get("task_ref") and result.get("error_type") == "PhysicsClockError"):
            teacher = read(path / "private/privileged_plan.json")
            break
        if result.get("reason") != "Teacher found no geometric witness":
            raise ValueError(f"Discovery failed: {result.get('reason')}")
        target.parent.mkdir(exist_ok=True)
        path.rename(target)
    else:
        return dict(status="rejected", reason="no_geometric_witness_on_search_scenes")
    tools = registry(validate(first).env_id, profile, models, toolset=toolset)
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
        jobs = [(index, j, root, active, options, initial if j == ordinal else None) for j in ROLES[phase]]
        # Compare different programs for a scene sequentially, parallelize independent scenes.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
        ) as pool:
            batches = pool.map(_compare, jobs) if workers > 1 else map(_compare, jobs)
            for batch in batches:
                for key, trial in batch.items():
                    trials[key].append(trial)
                write(root / "trials.json", trials)
    if code != implementation(index):
        raise ValueError("Implementation changed during search")
    paired = {k: list(attempts(trials[k][4:])) for k in active}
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
    if isinstance(index, str):
        frozen.update(schema="alpha_gym.tamp.frozen/v2", task_digest=digest(task), approved=approved)
    frozen["toolset"] = toolset
    frozen["digest"] = digest(frozen)
    write(root / "frozen.json", frozen)
    return dict(status="frozen", summary=ranking[0], digest=frozen["digest"])


def load_frozen(path, index, profile, *, transfer=False):
    data = read(path)
    expected_digest = data.pop("digest")
    return validate_frozen(data, index, profile, expected_digest, transfer=transfer)


def validate_frozen(data, index, profile, expected_digest, *, transfer=False, archived=False):
    """Verify sealed evidence. Only offline inspection can accept a different code revision."""
    if expected_digest != digest(data):
        raise ValueError("Frozen identity mismatch")
    if transfer:
        source = data["task"]
        if isinstance(index, str) and isinstance(source, str):
            src, dest = registered(source), registered(index)
            if src["environment"] != dest["environment"] or dest["parent_task"] in related_parents(
                src["parent_task"]
            ):
                raise ValueError("Transfer requires a different parent task on the same platform")
            index = source
        elif isinstance(index, str) or isinstance(source, str):
            raise ValueError("Use matching manifest versions")
        else:
            index = _legacy_transfer(source, index)
    expected_schema = "alpha_gym.tamp.frozen/v1"
    if isinstance(index, str):
        expected_schema = "alpha_gym.tamp.frozen/v2"
        task = registered(index)
        if data.get("task_digest") != digest(task) or (
            task["origin"] == "generated" and not data.get("approved")
        ):
            raise ValueError("Training task or verifier has changed")
    if (
        data["schema"] != expected_schema
        or not data.get("code")
        or (not archived and data["code"] != implementation(index))
        or data["task"] != index
        or data["program"]["profile"] != profile
        or digest(data["program"]) != data["ranking"][0]["id"]
    ):
        raise ValueError("Frozen identity mismatch")
    evidence = data["evidence"]
    if (
        len(evidence) != 20
        or len({t["layout"] for t in evidence}) != 20
        or data["ranking"][0]["wins"] != sum(t["success"] for t in evidence[4:])
        or data["ranking"][0]["trials"] != sum(1 for _ in attempts(evidence[4:]))
        or not all(t["qualified"] for t in evidence)
        or any(t.get("failure") and t["success"] for t in evidence)
        or not all(any(t["success"] for t in group) for group in (evidence[:4], evidence[4:]))
    ):
        raise ValueError("Invalid screening evidence")
    for i, trial in enumerate(evidence, start=4):
        screened_row(_row(index, i), trial)
    return data


def _legacy_transfer(source, index):
    if (
        type(source) is not int
        or type(index) is not int
        or index not in range(len(PILOTS))
        or source not in range(len(PILOTS))
        or source == index
        or PILOTS[index][0] != PILOTS[source][0]
    ):
        raise ValueError("Transfer requires a different parent task on the same platform")
    return source
