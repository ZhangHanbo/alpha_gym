"""Build a self-contained inspector from a verified local training dataset.

Post-action results and images in this view are for people, not policy inputs.
The writer never opens a network listener or imports a simulation runtime.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from alpha_gym.collection.datasets.verify import frame_data, verify
from alpha_gym.collection.rua import Dataset

from .navigation import index_calls
from .windows import owner_step, view_steps


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _encode(frame: np.ndarray) -> str:
    # JPEG is only the visual preview. Training uses native lossless frames.
    from io import BytesIO

    from PIL import Image

    if (
        frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or not 0 < frame.size <= 1920 * 1080 * 3
    ):
        raise ValueError("expected a bounded HWC RGB frame")
    buf = BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=85, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _preview(steps: int, calls: list[dict], parts: list[dict], actions, observe, *, sample: int):
    # Nested skills overlap their controllers. Only the outer decisions own actions.
    if not calls or steps > 100000 or len(calls) > 10000 or not 2 <= sample <= 128:
        raise ValueError("choose a smaller trace or a bounded preview")
    top = [c for c in calls if c["parent"] is None]
    indices = index_calls([(c["a"], c["b"]) for c in top], steps)
    if len({c["id"] for c in calls}) != len(calls):
        raise ValueError("conflicting call identities")
    positions = {c["id"]: j for j, c in enumerate(calls)}
    for i, c in enumerate(calls):
        if c["parent"] is not None:
            if c["parent"] not in positions:
                raise ValueError("missing parent call")
            parent = positions[c["parent"]]
            if parent >= i or not calls[parent]["a"] <= c["a"] <= c["b"] <= calls[parent]["b"]:
                raise ValueError("invalid nested call")
    picks = {j for c in calls for j in view_steps(steps, c["a"], c["b"], limit=sample)}
    if len(picks) > 3500:
        raise ValueError("preview exceeds 3,500 frames, lower --frames")
    data = np.asarray(actions, dtype=np.float64)
    if steps == 0 and data.shape == (0,):
        data = data.reshape((0, 7))
    if data.shape != (steps, 7) or not np.isfinite(data).all():
        raise ValueError("only finite 7-channel LIBERO actions are supported")
    frames = []
    nbytes = 0
    for k in sorted(picks):
        state, cameras = observe(k)
        payload = {cam: _encode(image) for cam, image in cameras.items()}
        nbytes += sum(map(len, payload.values()))
        if not payload or nbytes > 96 * 1024**2:
            raise ValueError("empty or oversized preview")
        frames.append(
            {"k": k, "pose": state["robot0_eef_pos"], "images": payload, "action": owner_step(steps, k)}
        )
    return dict(
        steps=steps,
        calls=calls,
        controllers=parts,
        actions=data.tolist(),
        frames=frames,
        roots=[positions[t["id"]] for t in top],
        index=indices,
    )


def _call(c: dict, result: dict) -> dict:
    return dict(
        id=c["call_id"],
        parent=c["parent_call_id"],
        tool=c["tool"],
        goal=c["caller"],
        a=c["start_step"],
        b=result["end_step"],
        args=c["arguments"],
        status=result["result"].get("status", "unknown"),
        out=result["result"],
        facts={},
        decision=c["decision_id"],
    )


def archive(folder: Path, episode: int = 0, *, sample: int = 5) -> dict:
    """Inspect one archive member after manifest, checksum and structure verification."""
    ds = Dataset(folder)
    if type(episode) is not int or not 0 <= episode < len(ds):
        raise ValueError("episode index outside dataset")
    with ds.open(episode) as ep:
        ep.verify()
        controls = list(ep.controller_segments())
        calls = [_call(c, c["outcome"]) for c in ep.tool_calls(include_results=True)]
        controls_data = np.concatenate([x["target"] for x in ep.action_windows(128)])

        def observe(k):
            obs = ep.observation(k)
            return obs["proprioception"], {cam: d["rgb"] for cam, d in obs["cameras"].items()}

        data = _preview(len(ep), calls, controls, controls_data, observe, sample=sample)
        info = json.loads((folder / "manifest.json").read_text("utf-8"))["episodes"][episode]
        return dict(
            **data,
            source="archive",
            profile=ds.profile,
            request=ep.observation(0)["instruction"],
            digest=info["sha256"],
            member=info["file"],
            dataset=ds.digest,
            published=ds.published,
        )


def diagnostic(folder: Path, *, trace: Path | None = None, withheld: bool = False, sample: int = 5) -> dict:
    """Read a locally owned raw diagnostic, exporting only public observations and calls."""
    status = verify(folder)
    public = folder / "public"
    states = _read(public / "observations.jsonl")
    actions = [row["action"] for row in _read(public / "actions.jsonl")]
    parts = _read(public / "controller_segments.jsonl")
    if trace is not None:
        from .replay import audit, read_events

        proof = audit(folder, trace, withhold_fixed_camera=withheld)
        events = read_events(trace, profile=proof["profile"], steps=proof["steps"], expected=proof["trace"])
        calls = []
        for i, r in zip(events[::2], events[1::2], strict=True):
            # Parent IDs here are logical dependencies, not nesting intervals.
            calls.append(
                dict(
                    id=i["id"],
                    parent=None,
                    tool=i["tool"],
                    goal=i["goal"],
                    a=i["step"],
                    b=r["step"],
                    args=i["arguments"],
                    out=r["result"],
                    status=r["status"],
                    facts=i["facts"],
                    decision=i["id"],
                    prior=i["prior"],
                )
            )
    else:
        if withheld:
            raise ValueError("camera removal requires a matching intervention trace")
        receipts = {row["call_id"]: row for row in _read(public / "receipts.jsonl")}
        calls = [_call(c, receipts[c["call_id"]]) for c in _read(public / "calls.jsonl")]
    cache: dict = {}

    def observe(k):
        state = states[k]
        with frame_data(public, state["frame"], cache=cache) as rgb:
            return state["proprioception"], {
                cam: a.copy() for cam, a in rgb.items() if not withheld or cam == "robot0_eye_in_hand"
            }

    data = _preview(status["steps"], calls, parts, actions, observe, sample=sample)
    return dict(
        **data,
        source="pilot" if trace else "screen",
        profile=status["profile"],
        request=states[0]["instruction"],
        digest=status["digest"],
        member=folder.name,
        withheld=withheld,
        success=status["success"],
        phase=status["phase"],
        trace=hashlib.sha256(trace.read_bytes()).hexdigest() if trace else None,
    )


def encode(document: dict) -> str:
    """Serialize untrusted text as inert JSON even if it contains an HTML closing tag."""
    return (
        json.dumps(document, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def publish(output: Path, cases: list[dict], *, summary: dict | None = None) -> None:
    from .page import HTML

    if not cases or len(cases) > 64 or output.suffix.lower() != ".html":
        raise ValueError("expected one to sixty-four inspected cases and an .html destination")
    body = encode({"schema": "alpha.gym.inspector/1", "cases": cases, "summary": summary})
    if len(body.encode()) > 120 * 1024**2:
        raise ValueError("export fewer episodes")
    temp = None
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(HTML.replace("__DOCUMENT__", body))
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--episode", type=int, action="append", help="zero-based, repeat for multiple episodes"
    )
    parser.add_argument("--frames", type=int, default=5, choices=range(2, 129), metavar="2..128")
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args(argv)
    indices = opts.episode or [0]
    if len(indices) > 32 or len(set(indices)) != len(indices):
        parser.error("select at most 32 distinct episodes")
    rows = [
        dict(**archive(opts.dataset, j, sample=opts.frames), label=f"Episode {j:04d}", group="RUA")
        for j in indices
    ]
    publish(opts.output, rows)
    print(opts.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
