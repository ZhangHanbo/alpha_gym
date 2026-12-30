"""Compare a paired training corpus to the original host journals using the public training API.

Run on the trusted collection host. No new archives are written. The two clocks
are verified separately, including zero-duration turns and the final observation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from alpha_gym.data_engine import datasets
from alpha_gym.data_engine.datasets.verify import frame_data, require
from alpha_gym.data_engine.execution.observations import public_measurements
from alpha_gym.data_engine.recording.segments import STREAM
from alpha_gym.data_engine.rua import context
from alpha_gym.data_engine.rua.corpus import _sources, verify_corpus
from alpha_gym.data_engine.rua.dataset import Dataset
from alpha_gym.data_engine.rua.private_store import TeacherDataset
from alpha_gym.data_engine.rua.teacher import _samples
from alpha_gym.data_engine.util import digest, read, rows


def _same(a, b, name):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), f"Changed {name}")


def _boundary(public, ref, step):
    if hasattr(datasets, "load_depth"):
        return datasets.load_depth(public, ref, step)
    # Earlier frozen installations read NPZ calibration through the
    # checksum-verified array reader. Keep their policy identity intact.
    require(ref["file"] == f"depth-{step:06d}.npz", "Unknown depth format for this installation")
    with frame_data(public, ref) as data:
        return dict(data)


def _observations(public, episode):
    calibration = public / "calibration.jsonl"
    depth = {r["step"]: r["artifact"] for r in rows(calibration)} if calibration.exists() else {}
    require(bool(depth) == (episode.profile == "robot_rgbd"), "Unexpected depth profile")
    cache: dict = {}
    count = 0
    for step, r in enumerate(rows(public / "observations.jsonl")):
        out = episode.observation(step)
        require(
            r["step"] == out["step"] == step
            and r["instruction"] == out["instruction"]
            and digest(public_measurements(episode.robot, r["proprioception"]))
            == digest(out["proprioception"]),
            "Observation clock, instruction or proprioception changed",
        )
        cams = out["cameras"]
        extra = _boundary(public, depth[step], step) if step in depth else {}
        with frame_data(public, r["frame"], cache=cache) as frames:
            require(set(frames.files) == set(cams), "Camera set changed")
            fields = {f"{c}/{k}" for c, data in cams.items() for k in data if k != "rgb"}
            require(fields == set(extra), "Unexpected or missing calibration")
            for cam, data in cams.items():
                _same(frames[cam], data["rgb"], "RGB pixels")
                for key in data.keys() - {"rgb"}:
                    _same(extra[f"{cam}/{key}"], data[key], key)
        count += 1
    require(count == len(episode) + 1, "Missing terminal observation")
    return count


def _input_at(episode, observed, step):
    """Check the observation actually delivered to the learner, including its sensor set."""
    reference = episode.observation(step)
    require(
        observed.keys() == reference.keys()
        and observed["step"] == step
        and observed["instruction"] == reference["instruction"]
        and observed["proprioception"] == reference["proprioception"]
        and observed["cameras"].keys() == reference["cameras"].keys(),
        "Changed model observation",
    )
    for cam, fields in reference["cameras"].items():
        actual = observed["cameras"][cam]
        require(actual.keys() == fields.keys(), "Changed model sensors")
        for key, value in fields.items():
            _same(value, actual[key], "model sensor " + key)


def _matches(target, instruction, calls, previous):
    # This checker also runs against earlier, immutable collector installations.
    if hasattr(context, "matches_annotation"):
        return context.matches_annotation(target, instruction, calls, previous)
    return target == context.annotate(instruction, calls, previous, version=target.get("source"))


def _decisions(public, episode):
    receipts = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
    tools = read(public / "tools.json")["tools"]
    history: list[dict] = []
    for turn, sample in zip(rows(public / "decisions.jsonl"), episode.decisions(), strict=True):
        model = sample["input"]
        step = turn["observation_step"]
        require(
            set(model) == {"observation", "history", "tools"}
            and model["observation"]["step"] == step
            and model["tools"] == tools
            and model["history"] == history
            and turn["decision_id"] == sample["decision_id"]
            and _matches(
                sample["target"],
                model["observation"]["instruction"],
                turn["calls"],
                history[-1] if history else None,
            ),
            "Changed tool request, observation clock or causal history",
        )
        _input_at(episode, model["observation"], step)
        for i, ref in enumerate(turn["executed"]):
            result = {k: v for k, v in receipts[ref]["result"].items() if k != "model_io"}
            history.append(dict(action=turn["calls"][i], receipt=result))
    for raw, actual in zip(
        rows(public / "calls.jsonl"), episode.tool_calls(include_results=True), strict=True
    ):
        outcome = actual.pop("outcome")
        end = receipts[raw["call_id"]]
        expected = {k: v for k, v in end["result"].items() if k != "model_io"}
        require(
            all(raw[key] == value for key, value in actual.items())
            and outcome["result"] == expected
            and outcome["end_step"] == end["end_step"],
            "Changed call or receipt",
        )


def _actions(public, episode):
    raw = iter(rows(public / "actions.jsonl"))
    calls = {row["call_id"]: row for row in rows(public / "calls.jsonl")}
    segments = list(rows(public / STREAM))
    require(segments == list(episode.controller_segments()), "Changed controller boundaries")
    tick = 0
    for window in episode.action_windows(size=13):
        segment = segments[window["segment_id"]]
        call = calls[segment["call_id"]]
        context = window["input"]
        require(
            set(context) == {"observation", "controller", "call"}
            and context["call"] == {k: call[k] for k in ("tool", "arguments")}
            and context["controller"] == {k: segment[k] for k in ("phase", "channels")},
            "Changed action context",
        )
        _input_at(episode, context["observation"], tick)
        stop = tick + len(window["target"])
        require(
            tick == window["step"] == window["input"]["observation"]["step"]
            and segment["start_step"] <= tick < stop <= segment["end_step"]
            and segment["decision_id"] == window["decision_id"],
            "Action window crossed a controller boundary",
        )
        for value in window["target"]:
            row: dict = next(raw, {})
            require(row.get("step") == tick and row["call_id"] == segment["call_id"], "Lost action owner")
            _same(np.asarray(row["action"], dtype=np.dtype(row["dtype"]).newbyteorder("<")), value, "action")
            tick += 1
    require(tick == len(episode) and next(raw, None) is None, "Action stream truncated")


def compare(public, episode):
    observations = _observations(public, episode)
    _decisions(public, episode)
    _actions(public, episode)
    return Counter(
        pairs=1,
        observations=observations,
        decisions=episode.decision_count,
        segments=episode.segment_count,
        public_steps=len(episode),
    )


def _teacher(root, teachers, index):
    steps = 0
    for view in ("context", "actions"):
        output = teachers.samples(view, rank=index, workers=len(teachers))
        for raw, sample in zip(_samples(root, view), output, strict=True):
            require(sample.pop("episode") == index and digest(raw) == digest(sample), "Changed expert trace")
            steps += int(view == "actions")
    return steps


def check(corpus, reports):
    corpus = Path(corpus).resolve(strict=True)
    summary = verify_corpus(corpus)
    require(summary["pairs_only"], "Expected a pairs-only corpus")
    source = _sources(reports, corpus)
    require(source.keys() == summary["groups"].keys(), "Different task groups")
    counts: Counter[str] = Counter()
    for name, group in source.items():
        require(len(group) == summary["groups"][name]["attempts"], "Attempt count changed")
        linked = {
            (task, item["reset"]): (slot / item["rollout"], slot / item["expert"])
            for slot, item, task, _ in group
            if item["accepted"] and item["teacher_success"]
        }
        if not linked:
            require(summary["groups"][name]["paired"] == 0, "Missing source group")
            continue
        public = Dataset(corpus / "public" / name)
        folder = corpus / "private" / name
        teachers = TeacherDataset(folder, public=public.root)
        manifest = read(folder / "manifest.json")
        require(len(linked) == len(public) == len(teachers), "Missing pair")
        for i, record in enumerate(manifest["episodes"]):
            trace, expert = linked.pop((record["task"], record["reset"]))
            with public.open(teachers.public_index(i)) as episode:
                counts.update(compare(trace / "public", episode))
            counts["expert_steps"] += _teacher(expert / "private/teacher", teachers, i)
        require(not linked, "Unconsumed pair")
    require(counts["pairs"] > 0, "Empty corpus")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(check(args.corpus, args.reports), sort_keys=True))
