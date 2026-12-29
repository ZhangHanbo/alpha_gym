"""Run the paired diagnostic experiment without modifying collected episodes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import time
from pathlib import Path

from alpha_gym.collection.datasets.verify import verify

from .collect import PROFILES, probes
from .journal import canonical, digest
from .replay import audit, read_events

CONDITIONS = ("clear", "withheld", "image_reference", "tool_value", "missing_receipt")
ARMS = ("structure", "replay")


def isolated_stream(events: list[dict], fault: str) -> bytes:
    """Emulate mistakes at recording time, before an independent root is sealed."""
    changed = copy.deepcopy(events)
    if fault == "image_reference":
        original = changed[0]["observation"]["images"]
        original["agentview"] = next(
            (
                e["observation"]["images"]["agentview"]
                for e in events[::2]
                if e["step"] > 0 and e["observation"]["images"]["agentview"] != original["agentview"]
            ),
            original["robot0_eye_in_hand"],
        )
    elif fault == "tool_value":
        item = next(
            j
            for j in range(0, len(changed), 2)
            if changed[j]["tool"] == "locate" and changed[j + 1]["status"] == "success"
        )
        changed[item + 1]["result"]["position"][0] += 0.03
    elif fault == "missing_receipt":
        changed.pop()
    else:
        raise ValueError("unknown intervention")
    if changed == events:
        raise ValueError("intervention ineffective")
    previous = "0" * 64
    out = bytearray()
    for event in changed:
        event["prev"] = previous
        previous = digest(event)
        out.extend(canonical(event) + b"\n")
    return bytes(out)


def measure(episode: Path, trace: Path, arm: str, withheld: bool) -> dict:
    """Time independent full reads with native integrity checks in both arms."""
    start = time.perf_counter_ns()
    reason = ""
    try:
        if arm == "structure":
            meta = verify(episode)
            read_events(trace, profile=meta["profile"], steps=meta["steps"])
        elif arm == "replay":
            audit(episode, trace, withhold_fixed_camera=withheld)
        else:
            raise RuntimeError("unregistered arm")
        resolution = "accept"
    except ValueError as exc:
        reason = str(exc)[:140]
        resolution = "reject"
    except Exception as exc:
        resolution = "error"
        reason = type(exc).__name__
    return {"outcome": resolution, "reason": reason, "elapsed_ns": time.perf_counter_ns() - start}


def physical(folder: Path, profile: str, row: dict) -> dict:
    checks = []
    for case in ("clear", "withheld"):
        episode = folder / case
        meta = verify(episode)
        if (
            meta["phase"] != "diagnostic"
            or meta["case"] != row["id"]
            or meta["profile"] != profile
            or meta["freeze_digest"]
        ):
            raise ValueError("unexpected probe")
        stream = folder / (case + ".jsonl")
        data = read_events(stream, profile=profile, steps=meta["steps"])
        tools = [e["tool"] for e in data[::2]]
        checks.append(
            {
                "reset": meta["reset"],
                "episode": meta["digest"],
                "steps": meta["steps"],
                "tool_count": len(tools),
                "tools": tools,
                "final": data[-1]["status"],
                "success": meta["success"],
                "trace": hashlib.sha256(stream.read_bytes()).hexdigest(),
            }
        )
    a, b = checks
    return {
        "scene": row["ordinal"],
        "profile": profile,
        "clear": a,
        "withheld": b,
        "matched": a["reset"] == b["reset"],
        "response": a["steps"] > 0
        and b["steps"] == 0
        and b["final"] == "refused"
        and "observe" in b["tools"],
    }


def run(root: Path, profile: str, output: Path) -> None:
    if profile not in PROFILES or root.resolve() != root.absolute() or output.resolve() != output.absolute():
        raise ValueError("require explicit profile and direct paths")
    root = root.absolute()
    output = output.absolute()
    if output.is_relative_to(root):
        raise ValueError("output must be outside original dataset")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for scene in probes():
        index = scene["ordinal"]
        folder = root / str(index)
        before = physical(folder, profile, scene)
        print("scene", index, profile, before["matched"], before["response"], flush=True)
        source = read_events(folder / "clear.jsonl", profile=profile, steps=before["clear"]["steps"])
        streams = {"clear": folder / "clear.jsonl", "withheld": folder / "withheld.jsonl"}
        for condition in CONDITIONS[2:]:
            path = output / f"{index}-{condition}.jsonl"
            with path.open("xb") as file:
                file.write(isolated_stream(source, condition))
            streams[condition] = path
        for repeat in range(2):
            for offset, condition in enumerate(CONDITIONS):
                arms = ARMS if (index + offset + repeat + PROFILES.index(profile)) % 2 else ARMS[::-1]
                withheld = condition == "withheld"
                episode = folder / ("withheld" if withheld else "clear")
                for arm in arms:
                    stats = measure(episode, streams[condition], arm, withheld)
                    record = dict(
                        scene=index, profile=profile, condition=condition, arm=arm, repeat=repeat, **stats
                    )
                    with (output / "measurements.jsonl").open("ab") as f:
                        f.write(canonical(record) + b"\n")
        if before != physical(folder, profile, scene):
            raise RuntimeError("source changed during measurement")
        with (output / "physical.jsonl").open("ab") as f:
            f.write(canonical(before) + b"\n")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--profile", choices=PROFILES, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    run(args.root, args.profile, args.output)


if __name__ == "__main__":
    main()
