"""Atomic, matched RGB training views. Publish only the learner/ subtree."""

from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..execution.observations import CAMERAS
from ..recording import arrays, sha
from ..recording.frames import STORE
from ..util import append, digest, read, rows, write
from . import decisions
from .cohort import checked
from .verify import frame_data, quality, verify

SCHEMA = "alpha_gym.tamp.paired-rgb/v1"


def _files(root):
    checksums = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Indirect or special files are forbidden in a release")
        if path.is_file() and path != root / "manifest.json":
            checksums[path.relative_to(root).as_posix()] = sha(path)
    return checksums


def verify_bundle(release, *, expected_digest):
    """Verify the exact learner artifact against the independently archived digest."""
    root = Path(release)
    if root.is_symlink() or (root / "manifest.json").is_symlink():
        raise ValueError("Indirect release")
    manifest = read(root / "manifest.json")
    body = {k: v for k, v in manifest.items() if k != "digest"}
    if (
        body.get("schema") != SCHEMA
        or manifest.get("digest") != expected_digest
        or digest(body) != expected_digest
        or body["files"] != _files(root)
        or not {"actions.jsonl", "decisions.jsonl"} <= body["files"].keys()
        or not 0 < body["episodes"] <= min(body["actions"], body["decisions"])
        or body["support"] != _support(root)
    ):
        raise ValueError("Release digest or file inventory mismatch")
    expected = {f"sample-{i:06d}" for i in range(body["episodes"])}
    for view in ("actions", "decisions"):
        counts: Counter[str] = Counter()
        for row in rows(root / f"{view}.jsonl"):
            token, obs = row["assets"], row["observation"]
            frame = obs["frame"]
            if (
                token not in expected
                or frame["file"] != f"rgb-{obs['step']:06d}.npz"
                or body["files"].get(f"{token}/{frame['file']}") != frame["sha256"]
                or (view == "actions" and obs["step"] != counts[token])
                or (view == "decisions" and len(row["history"]) != counts[token])
            ):
                raise ValueError("Invalid paired sample reference")
            counts[token] += 1
        if set(counts) != expected or sum(counts.values()) != body[view]:
            raise ValueError("Unpaired or missing sample rows")
    return manifest


def _write_views(public, root, token):
    """Project to supervised inputs and targets. Keep no future journal or teacher program."""
    dest = root / token
    dest.mkdir()
    action_count = decision_count = 0
    frames: dict[str, str] = {}
    cache: dict = {}

    def project_frame(obs):
        # Keep the pinned study format. Copy only the requested RGB frame, never a
        # whole v2 block which could expose future observations to the learner.
        frame = obs["frame"]
        name = f"rgb-{obs['step']:06d}.npz"
        if frame["file"] == STORE:
            if name not in frames:
                with frame_data(public, frame, cache=cache) as images:
                    frames[name] = arrays(dest / name, images)["sha256"]
            obs["frame"] = dict(file=name, sha256=frames[name])
        elif frame["file"] != name or frames.get(name, frame["sha256"]) != frame["sha256"]:
            raise ValueError("Conflicting RGB references")
        elif name not in frames:
            shutil.copyfile(public / name, dest / name)
            frames[name] = frame["sha256"]

    observations = rows(public / "observations.jsonl")
    for action in rows(public / "actions.jsonl"):
        obs = next(observations)
        obs.pop("time_ns")
        project_frame(obs)
        target = {k: action[k] for k in ("action", "contract", "dtype")}
        append(root / "actions.jsonl", dict(assets=token, observation=obs, target=target))
        action_count += 1
    roots = (c for c in rows(public / "calls.jsonl") if c["parent_call_id"] is None)
    targets: list[dict] = []
    for decision in decisions(public):
        obs = decision["observation"]
        project_frame(obs)
        # The original RGB study defines exactly one call per decision. Never
        # manufacture extra observation boundaries by splitting an open-loop turn.
        target = decision["target"]
        if "calls" in target:
            if len(target["calls"]) != 1:
                raise ValueError("Paired RGB study requires single-call decisions")
            target = dict(target["calls"][0], version=next(roots)["version"])
        # Retain the past root feedback only. Model tensors, source IDs and clocks stay private.
        history = [
            dict(action=action, status=h["receipt"]["status"])
            for action, h in zip(targets, decision["history"], strict=True)
        ]
        targets.append(target)
        append(
            root / "decisions.jsonl",
            dict(assets=token, observation=obs, history=history, target=target),
        )
        decision_count += 1
    if not action_count or not decision_count:
        raise ValueError("Both paired views must be nonempty for each episode")
    if any(sha(dest / name) != pin for name, pin in frames.items()):
        raise ValueError("RGB asset changed during export")
    return dict(actions=action_count, decisions=decision_count)


def _adjudicate(paths, cohort):
    scheduled = set(cohort["scheduled"])
    if not cohort["freezes"]:
        raise ValueError("Unfrozen census cannot authorize training")
    index = {}
    for path in sorted({Path(p).resolve() for p in paths}):
        row = read(path / "metadata.json")["row"]
        key = row["id"]
        if key not in scheduled or row["role"] != "production":
            raise ValueError(f"Unscheduled training case {key}")
        if key in index:
            raise ValueError(f"Ambiguous retry {key}")
        index[key] = path
    if missing := scheduled - index.keys():
        raise ValueError(f"Incomplete production cohort: {len(missing)} missing, first {min(missing)}")
    for key in cohort["scheduled"]:
        folder = index[key]
        if (folder / "failure.json").exists() or not (folder / "result.json").exists():
            raise ValueError(f"Unresolved production attempt {key}")
        result = verify(folder)
        reset = cohort["inventory"][key]
        audit = read(folder / "audit.json")
        if (
            result["phase"] != "collection"
            or result["profile"] != cohort["profile"]
            or result["freeze_digest"] != cohort["freezes"][str(int(key[:2]))]
            or result["reset"] != reset["reset"]
            or audit["fingerprint"] != reset["fingerprint"]
            or digest(read(folder / "metadata.json")["row"]) != reset["assignment"]
            or digest(next(rows(folder / "private/world.jsonl"))["world"]) != reset["reset"]
        ):
            raise ValueError(f"Attempt differs from locked cohort {key}")
        status = "included"
        if not result["qualified"] or not quality(folder):
            status = "unqualified"
        elif not result["success"]:
            status = "native_failure"
        yield (
            folder,
            dict(
                case=key,
                status=status,
                episode=result["digest"],
                steps=result["steps"],
                success=result["success"],
            ),
        )


def _replay_checks(ledger, replays, inventory):
    """Bind all native and camera replay reports to the exact production attempts."""
    index = {entry["case"]: entry for entry in ledger}
    checked_cases = {}
    for path in replays:
        audit = read(path)
        key = audit["case"]
        if key in checked_cases or key not in index:
            raise ValueError("Duplicate or unscheduled replay")
        entry = index[key]
        frames = (entry["steps"] + 1) * len(CAMERAS[inventory[key]["env"]])
        if (
            audit["schema"] != "alpha_gym.tamp.replay-audit/v1"
            or audit["episode_digest"] != entry["episode"]
            or audit["matched"] is not True
            or audit["divergence"] is not None
            or audit["world_comparison"] != "exact_digest"
            or audit.get("rgb_comparison") != "exact"
            or audit.get("rgb_frames_checked") != frames
            or audit["rgb_divergence"] is not None
            or audit["reset_metadata"] is not True
            or audit["numeric_atol"] != 1e-4
            or not 0 <= audit["max_error"] <= 1e-4
            or audit["recorded_steps"] != entry["steps"]
            or audit["replayed_steps"] != entry["steps"]
            or audit["recorded_success"] is not entry["success"]
            or audit["replayed_success"] is not entry["success"]
        ):
            raise ValueError(f"Replay mismatch for {key}")
        checked_cases[key] = digest(audit)
    if index.keys() != checked_cases.keys():
        raise ValueError("Missing required replay evidence")
    return checked_cases


def _support(root):
    """An in-sample shortcut diagnostic. It measures no out-of-sample performance."""
    targets: Counter[str] = Counter()
    by_instruction: dict[str, Counter[str]] = defaultdict(Counter)
    by_position: dict[tuple, Counter[str]] = defaultdict(Counter)
    names: dict[tuple, Counter[str]] = defaultdict(Counter)
    for row in rows(root / "decisions.jsonl"):
        target = row["target"]
        # A different transient handle is not a different physical decision.
        target["arguments"].pop("plan_id", None)
        label = digest(target)
        instruction = row["observation"]["instruction"]
        position = instruction, len(row["history"])
        targets[label] += 1
        by_instruction[instruction][label] += 1
        by_position[position][label] += 1
        names[position][target["tool"]] += 1
    return dict(
        unique_targets=len(targets),
        unique_instructions=len(by_instruction),
        instruction_lookup_hits=sum(max(group.values()) for group in by_instruction.values()),
        instruction_position_hits=sum(max(group.values()) for group in by_position.values()),
        scripted_tool_hits=sum(max(group.values()) for group in names.values()),
        decisions=sum(targets.values()),
    )


def bundle(paths, output, cohort, *, expected_digest, replays=(), within_layout=False):
    """Check every scheduled attempt, then atomically publish the two matched projections."""
    checked(cohort, expected_digest)
    if cohort["scope"] == "within_layout" and not within_layout:
        raise ValueError("Geometry overlap requires explicit --within-layout for feasibility only")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger = []
    included = 0
    with TemporaryDirectory(dir=output.parent, prefix=".paired-") as stage:
        pending = Path(stage) / "release"
        root = pending / "learner"
        root.mkdir(parents=True)
        for folder, entry in _adjudicate(paths, cohort):
            if entry["status"] == "included":
                token = f"sample-{included:06d}"
                entry.update(assets=token, **_write_views(folder / "public", root, token))
                included += 1
            ledger.append(entry)
        if not included:
            raise ValueError("No eligible matched episodes")
        witnesses = _replay_checks(ledger, replays, cohort["inventory"])
        support = _support(root)
        represented = {int(e["case"][:2]) for e in ledger if e["status"] == "included"}
        if represented != set(cohort["tasks"]):
            raise ValueError("A scheduled task supplied no eligible trajectories")
        body = dict(
            schema=SCHEMA,
            replay_digest=digest(witnesses),
            support=support,
            scope=cohort["scope"],
            profile=cohort["profile"],
            cohort_digest=expected_digest,
            ledger_digest=digest(ledger),
            episodes=included,
            actions=sum(t.get("actions", 0) for t in ledger),
            decisions=sum(t.get("decisions", 0) for t in ledger),
            files=_files(root),
        )
        pin = digest(body)
        write(root / "manifest.json", dict(body, digest=pin))
        summary = dict(
            release_digest=pin,
            cohort_digest=expected_digest,
            scope=body["scope"],
            scheduled=len(ledger),
            counts=dict(Counter(t["status"] for t in ledger)),
            actions=body["actions"],
            decisions=body["decisions"],
            attempted_steps=sum(t["steps"] for t in ledger),
            selection_steps=sum(t["steps"] for t in cohort["acquisition"].values()),
            support=support,
            replays=len(witnesses),
        )
        write(pending / "private.json", dict(summary, attempts=ledger, replay_pins=witnesses))
        verify_bundle(root, expected_digest=pin)
        pending.rename(output)
    return summary
