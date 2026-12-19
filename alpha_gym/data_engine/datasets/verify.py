"""Host-side integrity and lineage checks. Never called by the student loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..cases import validate
from ..harness.contracts import PROFILES, STATUSES
from ..recording import sha
from ..util import digest, read, rows


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    return list(rows(path, partial=True)) if path.exists() else []


def partial(folder):
    """Only the confirmed prefix is readable after interruption. Never retry a pending action."""
    path = Path(folder)
    sent = _read(path / "private/dispatch.jsonl")
    confirmed = _read(path / "public/actions.jsonl")
    effects = _read(path / "private/effects.jsonl")
    observations = _read(path / "public/observations.jsonl")
    steps = min(len(confirmed), len(effects), max(0, len(observations) - 1))
    return dict(
        status="partial",
        confirmed=steps,
        uncertain_step=steps if len(sent) > steps else None,
        pending_calls=len(_read(path / "public/calls.jsonl")) - len(_read(path / "public/receipts.jsonl")),
    )


def _artifact(folder, ref):
    name = ref["file"]
    require(name == Path(name).name and name.endswith(".npz"), "Invalid artifact path")
    path = folder / name
    require(not path.is_symlink() and sha(path) == ref["sha256"], f"Corrupt artifact {name}")
    return path


def verify(directory):
    path = Path(directory)
    public = path / "public"
    private = path / "private"
    require((path / "result.json").is_file(), "Unsealed episode")
    result = read(path / "result.json")
    checksum = result.pop("digest")
    require(digest(result) == checksum, "Corrupt result")
    result["digest"] = checksum
    actual = {}
    for file in path.rglob("*"):
        require(not file.is_symlink(), "Indirect paths forbidden")
        if file.is_file() and file.suffix in {".json", ".jsonl"} and file != path / "result.json":
            actual[str(file.relative_to(path))] = sha(file)
    require(actual == result["checksums"], "Episode checksum mismatch")
    metadata = read(path / "metadata.json")
    row = metadata["row"]
    case = validate(row)
    profile = metadata["profile"]
    audit = read(path / "audit.json")
    require(
        profile in PROFILES
        and result["profile"] == profile
        and result["case"] == row["id"]
        and result["reset"] == audit["physical_digest"]
        and (not result["qualified"] or audit["safe"]),
        "Unverified case identity",
    )
    program = read(public / "program.json")
    phase = result["phase"]
    frozen_roles = {
        "collection": {"pilot", "production"},
        "transfer": {"pilot", "research_test"},
        "test": {"research_test"},
        "stress": {"pilot"},
    }
    frozen = private / "frozen.json"
    if phase in frozen_roles or result.get("freeze_digest") or frozen.exists():
        from ..planning.backtracking import validate_frozen

        require(
            row["role"] in frozen_roles.get(phase, ())
            and result.get("public_only")
            and phase == metadata["phase"],
            "Invalid collection phase",
        )
        require(frozen.is_file() and result.get("freeze_digest"), "Missing frozen evidence")
        lock = read(frozen)
        require(
            result["freeze_digest"] == digest(lock) and lock["program"] == program,
            "Frozen program mismatch",
        )
        validate_frozen(lock, int(row["id"].split("-")[0]), profile, transfer=phase == "transfer")
        require(
            audit["fingerprint"] not in {t["layout"] for t in lock["evidence"]},
            "Frozen scene mismatch",
        )
    if result["phase"] == "stress":
        require(not result["qualified"], "Perturbed trace cannot be qualified")
        for measurement in rows(private / "perturbations.jsonl"):
            _artifact(private, measurement["original"])
    catalog = read(public / "tools.json")
    tools = {t["name"]: t for t in catalog["tools"]}
    require(
        program["profile"] == profile
        and digest(program) == result["program"]
        and digest({k: catalog[k] for k in ("tools", "providers")}) == program["registry_digest"],
        "Inconsistent public program",
    )
    actions = _read(public / "actions.jsonl")
    effects = _read(private / "effects.jsonl")
    steps = result["steps"]
    require(
        len(actions) == len(effects) == steps and _read(private / "dispatch.jsonl") == actions,
        "Mismatch between requested and confirmed actions",
    )
    frames = _read(public / "observations.jsonl")
    require(len(frames) == steps + 1, "Expected T+1 frames")
    n = 0
    for world in rows(private / "world.jsonl"):
        require(world["step"] == n, "World clock gap")
        n += 1
    require(n == steps + 1, "Incomplete private states")
    from ..execution.observations import CAMERAS, proprioception

    cameras = set(CAMERAS[case.env_id])
    for i, obs in enumerate(frames):
        require(
            obs["step"] == i and set(obs) == {"step", "time_ns", "frame", "proprioception", "instruction"},
            "Invalid public observation",
        )
        with np.load(_artifact(public, obs["frame"]), allow_pickle=False) as images:
            names = set(images.files)
            prop = obs["proprioception"]
            require(digest(proprioception(case.env_id, prop)) == digest(prop), "Nonpolicy measurements")
            for data in images.values():
                require(data.dtype == np.uint8 and data.ndim == 3 and data.shape[-1] == 3, "Invalid RGB")
            require(names and cameras == names, "Missing policy camera")
    folder = public if profile == "robot_rgbd" else private
    if profile == "benchmark_rgb":
        require(
            not list(public.glob("depth-*")) and not (public / "calibration.jsonl").exists(),
            "Depth crossed the public RGB boundary",
        )
    boundaries = set()
    for item in rows(folder / "calibration.jsonl"):
        with np.load(_artifact(folder, item["artifact"]), allow_pickle=False) as extra:
            if profile == "robot_rgbd":
                require(
                    all(
                        f"{camera}/{k}" in extra.files
                        for camera in cameras
                        for k in ("depth", "intrinsics", "extrinsics")
                    ),
                    "Incomplete calibration",
                )
        require(0 <= item["step"] <= steps and item["step"] not in boundaries, "Invalid calibration step")
        boundaries.add(item["step"])
    calls = _read(public / "calls.jsonl")
    receipts = list(rows(public / "receipts.jsonl"))
    ends = {r["call_id"]: r for r in receipts}
    require(len(receipts) == len(ends), "Duplicate receipt")
    sibling_end = {}
    require(len(calls) == len(ends) == result["calls"], "Unmatched calls")
    seen: dict = {}
    for call in calls:
        ref = call["call_id"]
        parent = call["parent_call_id"]
        start = call["start_step"]
        require(ref in ends, "Missing receipt")
        receipt = ends[ref]
        end = receipt["end_step"]
        require(
            ref not in seen and call["tool"] in tools and (parent is None) == (call["caller"] == "agent"),
            "Invalid call owner",
        )
        require(start >= sibling_end.get(parent, 0), "Overlapping or out-of-order sibling calls")
        sibling_end[parent] = end
        if parent is not None:
            require(
                parent in seen and seen[parent]["start_step"] <= start <= end <= ends[parent]["end_step"],
                "Parent scope mismatch",
            )
        require(
            start == call["observation_step"]
            and 0 <= start <= end <= steps
            and {start, end} <= boundaries
            and receipt.get("observation_ref", end) == end
            and receipt["steps_executed"] == end - start
            and receipt["result"]["status"] in STATUSES,
            "Invalid receipt",
        )
        if "model_io" in receipt["result"]:
            _artifact(public, receipt["result"]["model_io"])
        seen[ref] = call
    predictions = {}
    for ref, call in seen.items():
        if call["tool"] != "predict_chunk" or ends[ref]["result"]["status"] != "success":
            continue
        model_path = _artifact(public, ends[ref]["result"]["model_io"])
        with np.load(model_path, allow_pickle=False) as model:
            chunk = model["actions"]
        require(chunk.shape == (10, 7) and np.isfinite(chunk).all(), "Invalid model prediction")
        parent = call["parent_call_id"]
        start = call["start_step"]
        if parent and seen[parent]["tool"] == "run_policy":
            for j in range(min(5, ends[parent]["end_step"] - start)):
                require(start + j not in predictions, "Overlapping policy chunks")
                predictions[start + j] = (ref, j, chunk[j])
    for i, (action, effect) in enumerate(zip(actions, effects)):
        owner = action["call_id"]
        payload = np.asarray(action["action"])
        if seen[owner]["tool"] == "run_policy":
            require(i in predictions, "Missing policy chunk")
            ref, index, raw = predictions[i]
            require(
                seen[ref]["parent_call_id"] == owner
                and np.allclose(np.clip(raw, -1, 1), action["requested"], rtol=0, atol=1e-7)
                and ("prediction" not in action or action["prediction"] == dict(call_id=ref, index=index)),
                "Policy prefix mismatch",
            )
        else:
            require("prediction" not in action, "Non-policy prediction")
        dimension = {
            "dual_franka": 18,
            "libero_classic": 7,
            "libero_pro": 7,
            "robocasa365": 12,
            "behavior_1k": 23,
        }
        require(
            payload.size == dimension[case.env_id]
            and np.isfinite(payload).all()
            and seen[owner]["start_step"] <= i < ends[owner]["end_step"]
            and action["step"] == effect["step"] == i
            and action["contract"] == catalog["contract"],
            "Invalid native action",
        )
        require(i == steps - 1 or not (effect["terminated"] or effect["truncated"]), "Motion past terminal")
    require(result["success"] == bool(effects and effects[-1]["success"]), "Native verdict mismatch")
    return result


def quality(directory, threshold=0.5):
    """Reject low-IoU selected masks offline. Never feed a better index back to a tool."""
    path = Path(directory)
    calls = {c["call_id"]: c for c in rows(path / "public/calls.jsonl")}
    receipts = {r["call_id"]: r["result"] for r in rows(path / "public/receipts.jsonl")}
    scores = []
    for item in _read(path / "private/mask_quality.jsonl"):
        parent = calls[item["call_id"]]["parent_call_id"]
        index = receipts.get(parent, {}).get("selected_mask")
        if index is None or not 0 <= index < len(item["iou"]):
            return False
        scores.append(item["iou"][index])
    return all(x >= threshold for x in scores) and len(scores) == sum(
        c["tool"] == "segment" for c in calls.values()
    )
