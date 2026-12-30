"""Host-side integrity and lineage checks. Never called by the student loader."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..cases import validate
from ..harness.contracts import PROFILES, STATUSES
from ..recording import sha
from ..recording.depth import load_depth
from ..recording.frames import STORE, load_frame
from ..recording.frames import metadata as array_metadata
from ..recording.segments import STREAM, validate_segments
from ..recording.trace import SCHEMA
from ..util import digest, read, rows
from .parameters import public_parameters as public_parameters

FROZEN_PHASES = {"collection", "transfer", "test", "stress"}
PHASE_ROLES = {
    "pilot": {"pilot"},
    "diagnostic": {"pilot", "search", "validation"},
    "search": {"search"},
    "validation": {"validation"},
    "collection": {"pilot", "production"},
    "transfer": {"pilot", "research_test"},
    "test": {"research_test"},
    "stress": {"pilot"},
}
TRACE_PHASE_ROLES = {
    **PHASE_ROLES,
    "branch": {"pilot", "search", "validation"},
    "test": {"research_test", "test_scene"},
    "transfer": {"pilot", "research_test", "test_task", "test_transfer"},
}


def phase_roles(metadata):
    return TRACE_PHASE_ROLES if metadata.get("schema") == SCHEMA else PHASE_ROLES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path, *, interrupted=False):
    return list(rows(path, partial=interrupted)) if path.exists() else []


def partial(folder):
    """Only the confirmed prefix is readable after interruption. Never retry a pending action."""
    path = Path(folder)

    from ..recording.blocks import prefix

    def count(name):
        return len(_read(path / name, interrupted=True))

    sent = count("private/dispatch.jsonl")
    steps = min(
        count("public/actions.jsonl"),
        count("private/effects.jsonl"),
        max(0, sum(1 for _ in prefix(path / "public")) - 1),
    )
    return dict(
        status="partial",
        confirmed=steps,
        uncertain_step=steps if sent > steps else None,
        pending_calls=count("public/calls.jsonl") - count("public/receipts.jsonl"),
    )


def _artifact(folder, ref):
    name = ref["file"]
    require(name == Path(name).name and name.endswith(".npz"), "Invalid artifact path")
    path = folder / name
    require(not path.is_symlink() and sha(path) == ref["sha256"], f"Corrupt artifact {name}")
    return path


@contextmanager
def frame_data(public, ref, *, cache=None):
    if ref["file"] == STORE:
        yield load_frame(public, ref, cache=cache)
    else:
        with np.load(_artifact(public, ref), allow_pickle=False) as frame:
            yield frame


def _verify_provider(public, observation, call, result, providers, artifact):
    """Reconstruct exactly what a learned provider could have seen at this boundary."""
    from ..harness.providers.inference import policy_input

    with np.load(artifact, allow_pickle=False) as model, frame_data(public, observation["frame"]) as rgb:
        args = call["arguments"]
        if call["tool"] == "predict_chunk":
            require(result["model"]["checkpoint_sha256"] == providers["policy"], "Unpinned policy")
            obs = dict(
                observation,
                proprioception={k: np.asarray(v) for k, v in observation["proprioception"].items()},
                cameras={k: {"rgb": v} for k, v in rgb.items()},
            )
            expected = policy_input(obs)
            outputs = {"actions"}
        elif call["tool"] == "segment":
            require(result["model_digest"] == providers["segment"], "Unpinned segmentation")
            expected = {"image": rgb[args["camera"]], "prompt": args["prompt"]}
            outputs = {f"mask_{i}" for i in range(len(result["scores"]))}
            require(
                all(
                    model[k].shape == expected["image"].shape[:2] and model[k].dtype == np.bool_
                    for k in outputs
                ),
                "Invalid mask dimensions",
            )
        else:
            raise ValueError("Unrecognized model provider")
        require(
            set(model.files) == set(expected) | outputs
            and all(np.array_equal(model[k], v) for k, v in expected.items()),
            "Model input does not match the public observation",
        )


def _native_verdict(private, result, effects, *, v2, passive):
    """Action i and effect i correspond to the *next* observed world i+1."""
    n = 0
    physical = None
    if passive and result["success"]:
        from ..privileged.passive import HOLD_STEPS, confirmed

    for world in rows(private / "world.jsonl"):
        require(type(world["step"]) is int and world["step"] == n <= len(effects), "World clock gap")
        if v2 and world.get("physics_step") is not None:
            require(physical is None or world["physics_step"] > physical, "Nonmonotonic physics clock")
            physical = world["physics_step"]
        if passive and result["success"] and n in (HOLD_STEPS - 1, HOLD_STEPS):
            require(confirmed(passive, world["world"]), "Unsettled grocery in recorded state")
        if n == 0:
            # Diagnostic v2 traces may deliberately start with an already satisfied predicate.
            if not v2 or result["phase"] != "diagnostic":
                require(world["success"] is None or world["success"] is False, "Invalid reset verdict")
        else:
            effect = effects[n - 1]
            require(
                type(effect["success"]) is bool and effect["success"] is world["success"],
                "Native world verdict mismatch",
            )
            require(
                type(effect["terminated"]) is bool and type(effect["truncated"]) is bool,
                "Invalid native termination",
            )
            require(
                n == len(effects) or not (effect["terminated"] or effect["truncated"]), "Motion past terminal"
            )
        n += 1
    require(n == len(effects) + 1, "Incomplete private states")
    require(result["success"] is bool(effects and effects[-1]["success"]), "Native verdict mismatch")
    # Frozen v1 records require both flags. In v2 the effects journal is authoritative.
    if (not v2 and result["phase"] in FROZEN_PHASES) or "terminated" in result or "truncated" in result:
        for flag in ("terminated", "truncated"):
            require(result.get(flag) is bool(effects and effects[-1][flag]), "Native termination mismatch")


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
    v2 = metadata.get("schema") == SCHEMA
    require(v2 or metadata.get("schema", "alpha_gym.tamp/v1") == "alpha_gym.tamp/v1", "Unknown trace")
    if v2:
        require(result["phase"] == metadata["phase"], "Inconsistent trace phase")
        require(metadata.get("producer") in {"human", "policy", "agent"}, "Unknown producer")
        require(not (private / "uncertain.json").exists(), "Unconfirmed physical step")
        if result["phase"] == "branch":
            lineage = read(private / "branch.json")
            require(
                lineage["verified"]
                and lineage == read(private / "runtime.json")["lineage"]
                and not result["qualified"]
                and not result.get("freeze_digest")
                and result["steps"] <= lineage["max_steps"] <= lineage["remaining_steps"]
                and result["decisions"] <= lineage["max_decisions"],
                "Untrusted branch",
            )
        if result.get("freeze_digest"):
            require(
                (private / "frozen.json").is_file() and not (private / "privileged_plan.json").exists(),
                "Frozen execution must exclude the teacher",
            )
    case = validate(row)
    profile = metadata["profile"]
    audit = read(path / "audit.json")
    if audit.get("unstable_reset"):
        require(
            case.env_id.startswith("libero")
            and result["status"] == "layout_rejected"
            and not result["success"]
            and result["steps"] == result["calls"] == result["decisions"] == 0
            and (not result["qualified"] or result["phase"] in ("search", "validation")),
            "Unstable reset cannot supply actions or training data",
        )
    require(
        profile in PROFILES
        and result["profile"] == profile
        and result["case"] == row["id"]
        and result["reset"] == audit["physical_digest"]
        and type(result["qualified"]) is bool
        and type(result.get("public_only", False)) is bool
        and type(audit["safe"]) is bool
        and (not result["qualified"] or audit["safe"])
        and isinstance(result["reset"], str)
        and result["reset"],
        "Unverified case identity",
    )
    program = read(public / "program.json")
    phase = result["phase"]
    if "schema" not in metadata and "phase" not in metadata:
        # Legacy mining traces used their role as the phase. Never accept a lock here.
        require(phase == row["role"] and phase not in FROZEN_PHASES, "Invalid legacy phase")
    else:
        require(
            metadata.get("schema") in {"alpha_gym.tamp/v1", SCHEMA}
            and phase == metadata.get("phase")
            and row["role"] in phase_roles(metadata).get(phase, ()),
            "Invalid episode phase",
        )
    frozen = private / "frozen.json"
    # A diagnostic sensor outage can replay a declared program without a production lock.
    replay = v2 and phase == "stress" and metadata.get("stress_source")
    if (phase in FROZEN_PHASES and not replay) or result.get("freeze_digest") or frozen.exists():
        from ..planning.backtracking import validate_frozen

        require(isinstance(audit.get("fingerprint"), str) and audit["fingerprint"], "Missing frozen layout")

        require(
            phase in FROZEN_PHASES and result.get("public_only") is True,
            "Invalid collection phase",
        )
        require(frozen.is_file() and result.get("freeze_digest"), "Missing frozen evidence")
        lock = read(frozen)
        require(
            result["freeze_digest"] == digest(lock) and lock["program"] == program,
            "Frozen program mismatch",
        )
        if row.get("pair_id"):
            from ..planning.paired import LOCK

            require(
                v2
                and lock.get("schema") == LOCK
                and lock["digest"] == digest({k: v for k, v in lock.items() if k != "digest"})
                and lock["task"] == row["task_ref"]
                and lock["toolset"] == metadata["toolset"] == "skills"
                and lock["arm"] == metadata["arm"]
                and lock["resets"][row["id"]] == result["reset"]
                and (result["phase"], row["role"]) in {("collection", "production"), ("test", "test_scene")}
                and "controller_segments" in result,
                "Paired episode differs from the frozen experiment",
            )
        else:
            index = row.get("task_ref") or int(row["id"].split("-")[0])
            validate_frozen(
                lock, index, profile, result["freeze_digest"], transfer=phase == "transfer", archived=True
            )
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
    require(type(steps) is int and type(result["calls"]) is int, "Invalid episode counts")
    require(
        len(actions) == len(effects) == steps and _read(private / "dispatch.jsonl") == actions,
        "Mismatch between requested and confirmed actions",
    )
    frames = _read(public / "observations.jsonl")
    require(len(frames) == steps + 1, "Expected T+1 frames")
    passive = audit.get("passive_drop")
    if passive and result["success"]:
        from ..privileged.passive import HOLD_STEPS

        require(
            case.env_id == "libero_pro" and steps > HOLD_STEPS,
            "Missing stationary observation for a falling grocery",
        )
    _native_verdict(private, result, effects, v2=v2, passive=passive)
    from ..execution.observations import CAMERAS, public_measurements

    cameras = set(CAMERAS[case.env_id])
    frame_cache: dict = {}
    blocks: dict = {}
    for i, obs in enumerate(frames):
        require(
            type(obs["step"]) is int
            and obs["step"] == i
            and set(obs) == {"step", "time_ns", "frame", "proprioception", "instruction"},
            "Invalid public observation",
        )
        require(
            (v2 or obs["frame"]["file"] == f"rgb-{i:06d}.npz")
            and type(obs["time_ns"]) is int
            and (not i or obs["time_ns"] >= frames[i - 1]["time_ns"]),
            "Invalid RGB frame identity or clock",
        )
        if v2:
            frame = obs["frame"]
            require(frame.get("index") == i and frame["file"] == STORE, "Unexpected frame address")
            if i == 0:
                require(read(public / STORE / ".zgroup") == {"zarr_format": 2}, "Invalid Zarr group")
                shapes = {k: v["shape"] for k, v in frame["cameras"].items()}
                blocks = {k: v.get("block", 1) for k, v in frame["cameras"].items()}
                encodings = {k: v.get("codec") for k, v in frame["cameras"].items()}
                require(set(shapes) == cameras, "Unexpected camera set")
                if (public / "hardware.json").is_file():
                    from alpha_gym.simulations.capabilities import validate_hardware

                    validate_hardware(
                        read(public / "hardware.json"), case.env_id, catalog["contract"], shapes, profile
                    )
                require(
                    all(
                        read(public / STORE / name / ".zarray")
                        == array_metadata(shapes[name], steps + 1, blocks[name], encoding=encodings[name])
                        for name in cameras
                    ),
                    "Invalid Zarr metadata",
                )
            require({k: v["shape"] for k, v in frame["cameras"].items()} == shapes, "Frame shape changed")
            require(
                {k: v.get("codec") for k, v in frame["cameras"].items()} == encodings, "RGB codec changed"
            )
            require(
                {k: v.get("block", 1) for k, v in frame["cameras"].items()} == blocks, "RGB blocking changed"
            )
        with frame_data(public, obs["frame"], cache=frame_cache) as images:
            names = set(images.files)
            prop = obs["proprioception"]
            public_measurements(case.env_id, prop)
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
        step = item["step"]
        require(type(step) is int and 0 <= step <= steps and step not in boundaries, "Invalid depth step")
        extra = load_depth(folder, item["artifact"], step, streams=shapes if v2 else None)
        if profile == "robot_rgbd":
            if case.env_id in ("robocasa365", "behavior_1k"):
                require(
                    all(
                        f"{camera}/frame" in extra.files
                        and str(extra[f"{camera}/frame"].item()) in ("base", "robot_base")
                        for camera in cameras
                    ),
                    "World camera calibration in mobile observation",
                )
            require(
                all(
                    f"{camera}/{k}" in extra.files
                    for camera in cameras
                    for k in ("depth", "intrinsics", "extrinsics")
                ),
                "Incomplete calibration",
            )
        boundaries.add(item["step"])
    calls = _read(public / "calls.jsonl")
    receipts = list(rows(public / "receipts.jsonl"))
    ends = {r["call_id"]: r for r in receipts}
    require(len(receipts) == len(ends), "Duplicate receipt")
    sibling_end: dict[str | None, int] = {}
    require(len(calls) == len(ends) == result["calls"], "Unmatched calls")
    if passive and result["success"]:
        require(
            bool(calls)
            and program["goal"] in ("basket", "double_basket")
            and calls[0]["start_step"] == 0
            and calls[0]["tool"] == "set_gripper"
            and calls[0]["arguments"] == {"grip": "open", "max_steps": HOLD_STEPS}
            and ends[calls[0]["call_id"]]["end_step"] == HOLD_STEPS
            and ends[calls[0]["call_id"]]["result"]["status"] == "success"
            and all(
                a["call_id"] == calls[0]["call_id"] and a["action"][-1] == -1 for a in actions[:HOLD_STEPS]
            ),
            "Missing verified pre-grasp hold",
        )
    if v2:
        from .turns import aligned

        turns = [t for t, _ in aligned(public, producer=metadata["producer"])]
        require(
            len(turns) == result["decisions"] and (turns[-1]["end_step"] if turns else 0) == steps,
            "Decision count mismatch",
        )
        require(
            list(rows(private / "intents.jsonl"))
            == [{**{k: v for k, v in t.items() if k != "end_step"}, "executed": []} for t in turns],
            "Intent journal mismatch",
        )
    seen: dict = {}
    for call in calls:
        ref = call["call_id"]
        parent = call["parent_call_id"]
        start = call["start_step"]
        require(ref in ends, "Missing receipt")
        receipt = ends[ref]
        end = receipt["end_step"]
        require(
            ref not in seen
            and call["tool"] in tools
            and (parent is None) == (call["caller"] == metadata.get("producer", "agent")),
            "Invalid call owner",
        )
        require(type(start) is int and type(end) is int, "Invalid call boundary")
        require(start >= sibling_end.get(parent, 0), "Overlapping or out-of-order sibling calls")
        sibling_end[parent] = end
        if parent is not None:
            if v2:
                require(
                    parent in seen and call["decision_id"] == seen[parent]["decision_id"],
                    "Child outside turn",
                )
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
            model_path = _artifact(public, receipt["result"]["model_io"])
            if v2:
                _verify_provider(
                    public, frames[start], call, receipt["result"], catalog["providers"], model_path
                )
        seen[ref] = call
    if (
        "controller_segments" in result
        or (public / STREAM).exists()
        or any("segment_id" in a for a in actions)
    ):
        segments = list(rows(public / STREAM))
        require(v2 and len(segments) == result.get("controller_segments"), "Invalid segment count")
        intents = list(rows(private / "controller_intents.jsonl"))
        validate_segments(segments, intents, seen, ends, actions)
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
        require(owner in seen, "Unknown action owner")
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
            and payload.dtype.kind in "fiu"
            and np.isfinite(payload).all()
            and type(action["step"]) is int
            and type(effect["step"]) is int
            and seen[owner]["start_step"] <= i < ends[owner]["end_step"]
            and action["step"] == effect["step"] == i
            and action["contract"] == catalog["contract"],
            "Invalid native action",
        )
    return result


def quality(directory, threshold=0.5):
    """Check process constraints and selected masks offline, after public execution."""
    path = Path(directory)
    metadata = path / "metadata.json"
    if metadata.is_file() and read(metadata)["row"].get("task_ref") == "robocasa365/AdjustWaterTemperature":
        stream = iter(rows(path / "private/world.jsonl"))
        reset = next(stream, None)
        if not reset or reset["step"] != 0 or reset["world"].get("water_on") is not True:
            return False
        if not all(r["world"].get("water_on") is True for r in stream):
            return False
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
