"""Re-run the frozen long-task program on public observations alone.

The audit host compares the program's outbound events with the archive. Only
observation(t) and, after the last action, the episode-boundary bit flow back.
This is deterministic on-trajectory reproduction, not a rollout of a new policy.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.data_engine.execution.public import worker
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.recording.segments import _description
from alpha_gym.data_engine.rua.dataset import Dataset
from alpha_gym.data_engine.util import digest, encode, file_hash, write


def _same(actual, expected, where):
    if digest(actual) != digest(expected):
        raise ValueError(f"Public policy mismatch at {where}")


def _observation(ep, tick):
    obs = ep.observation(tick)
    if ep.robot == "robocasa365":
        # The native wrapper sends float32 arrays. JSON preserves their values
        # but a list promotes reductions (e.g. jaw aperture) to float64.
        state = obs["proprioception"]
        for key, values in state.items():
            vector = np.asarray(values, dtype=np.float32)
            if not np.array_equal(vector, values):
                raise ValueError("RoboCasa proprioception changed precision")
            state[key] = vector
    return obs


class _NextRequest(Exception):
    """End an offline routing test before the next tool could run."""


def _next_request(policy, roots, index, reply):
    """Vary a single returned value. Do not pass any later reply or a simulator."""
    pos = 0

    def call(name, **args):
        nonlocal pos
        request = dict(tool=name, arguments=args)
        if pos > index:
            raise _NextRequest(request)
        prev = roots[pos]
        _same(request, {k: prev[k] for k in request}, f"routing prefix {pos}")
        pos += 1
        public.tick = prev.get("outcome", {}).get("end_step", public.tick)
        return reply if pos == index + 1 else prev["outcome"]["result"]

    public = SimpleNamespace(call=call, tick=0)
    try:
        policy(public)
    except _NextRequest as requested:
        return requested.args[0]
    if pos != index + 1:
        raise ValueError("Control policy stopped before the intervention")
    return None


def _routing(ep, goal):
    """Analyze the two scripted root policies only. No synthetic events enter a dataset."""
    from alpha_gym.data_engine.harness.adapters.kitchen_packing import pack
    from alpha_gym.data_engine.harness.adapters.libero_service import serve

    policy = serve if goal == "served" else pack
    roots = [c for c in ep.tool_calls(include_results=True) if c["parent_call_id"] is None]
    counts: Counter[str] = Counter()
    for i, (source, following) in enumerate(zip(roots, roots[1:])):
        tool, actual = source["tool"], source["outcome"]["result"]
        expected = {k: following[k] for k in ("tool", "arguments")}
        _same(_next_request(policy, roots, i, actual), expected, f"unmodified routing {i}")
        if goal == "stocked" and tool == "locate" and "viewpoint" in actual:
            # Probe the new conditional branch independently of the much
            # larger set of successful, status-only handoffs.
            counts["scan_hints"] += 1
            absent = {k: v for k, v in actual.items() if k != "viewpoint"}
            counts["scan_without_hint_stops"] += _next_request(policy, roots, i, absent) is None
            point = list(actual["viewpoint"])
            point[0] += 0.002 if point[0] < 0.32 else -0.002
            altered = _next_request(policy, roots, i, dict(actual, viewpoint=point))
            counts["scan_follows_shifted_hint"] += (
                altered is not None
                and altered != expected
                and altered["tool"] == "move_to_pose"
                and altered["arguments"]["position"] == point
            )
            continue
        if goal == "served" and tool == "carry" and actual.get("reason") == "placement_unverified":
            # Only replace the receipt at this boundary. No eventual placement or
            # result of any later measurement can influence the request.
            if actual.get("recoverable") is True:
                counts["visible_source_retries"] += 1
                removed = {k: v for k, v in actual.items() if k != "recoverable"}
                counts["retry_without_confirmation_stops"] += _next_request(policy, roots, i, removed) is None
            elif actual.get("stage") == "transport":
                counts["path_lookups"] += 1
                removed = {k: v for k, v in actual.items() if k != "stage"}
                counts["without_transport_stage_stops"] += _next_request(policy, roots, i, removed) is None
            continue
        if goal == "served" and tool == "locate" and actual.get("method") == "bowl_on_path":
            counts["path_fixes"] += 1
            for key in ("method", "position"):
                missing = {k: v for k, v in actual.items() if k != key}
                counts[f"path_without_{key}_stops"] += _next_request(policy, roots, i, missing) is None
            stale = dict(actual, observation_ref=actual["observation_ref"] - 1)
            counts["path_with_stale_fix_stops"] += _next_request(policy, roots, i, stale) is None
        if actual["status"] != "success" or tool not in {"locate", "carry", "reobserve"}:
            continue
        counts[f"{tool}_tested"] += 1
        stripped = _next_request(policy, roots, i, dict(status="success"))
        counts[f"{tool}_same_without_details"] += stripped == expected
        lost = dict(status="uncertain", reason="evidence_unavailable")
        after = _next_request(policy, roots, i, lost)
        counts[f"{tool}_uncertain_then_" + (after["tool"] if after else "stop")] += 1
        if tool == "carry":
            if goal == "served":
                lost = dict(status="uncertain", reason="placement_unverified")
                dropped = dict(lost, recoverable=False, stage="transport")
                lookup = _next_request(policy, roots, i, dropped)
                counts["carry_transport_loss_then_" + (lookup["tool"] if lookup else "stop")] += 1
            retry = _next_request(policy, roots, i, dict(lost, recoverable=True))
            counts["carry_recoverable_then_" + (retry["tool"] if retry else "stop")] += 1
    return dict(counts)


class _Observer:
    def __init__(self, ep, *, timed_tools=frozenset()):
        self.ep = ep
        self.timed_tools = timed_tools
        self.awaiting_return = False
        self.tick = 0
        self.decisions = iter(ep.decisions(history_limit=0))
        self.calls = iter(ep.tool_calls(include_results=True))
        self.segments = iter(ep.controller_segments())
        self.commands = (a for w in ep.action_windows() for a in w["target"])
        self.segment = None
        self.stack: list[dict] = []
        self.turn = None
        self.n_calls = self.n_decisions = self.n_segments = 0
        self.roots = 0

    def check(self, event):
        op, *data = event
        if self.awaiting_return and op != "end":
            raise ValueError("Expected return immediately after inference timing")
        if op == "decision" and self.turn is None:
            self.turn = next(self.decisions, None)
            if not self.turn or self.tick != self.turn["input"]["observation"]["step"]:
                raise ValueError(f"Wrong decision boundary at {self.tick}")
            _same(data[0], self.turn["target"]["calls"], f"turn {self.n_decisions}")
            self.n_decisions += 1
            self.roots = 0
        elif op == "decision_end" and self.turn and not self.stack:
            if self.roots != len(self.turn["target"]["calls"]):
                raise ValueError("Decision missing its public call")
            self.turn = None
        elif op == "begin" and self.turn:
            expected = next(self.calls, None)
            if not expected or expected.pop("decision_id") != self.turn["decision_id"]:
                raise ValueError("Unexpected call or decision owner")
            if not self.stack:
                self.roots += 1
            self.stack.append(dict(id=expected["call_id"], call=data[0], outcome=expected.pop("outcome")))
            _same({k: data[0][k] for k in expected}, expected, expected["call_id"])
            self.n_calls += 1
        elif op == "inference" and self.stack:
            # Worker wall time is nondeterministic. Validate the protocol, never
            # feed a duration to the policy or count it as another tool call.
            if (
                self.stack[-1]["call"]["tool"] not in self.timed_tools
                or len(data) != 1
                or type(data[0]) is not float
                or not math.isfinite(data[0])
                or data[0] < 0
            ):
                raise ValueError("Invalid inference timing")
            self.awaiting_return = True
        elif op == "end" and self.stack:
            node = self.stack.pop()
            if self.awaiting_return != (node["call"]["tool"] in self.timed_tools):
                raise ValueError("Missing inference timing")
            self.awaiting_return = False
            if data[0]["call_id"] != node["id"] or data[0]["end_step"] != self.tick:
                raise ValueError("Mismatched call return")
            _same({k: data[0][k] for k in ("end_step", "result")}, node["outcome"], node["id"] + " return")
        elif op == "step" and self.turn and self.stack:
            return self._step(*data)
        else:
            raise ValueError(f"Unexpected event {op}")

    def _step(self, owner, requested, control):
        if self.segment is None or self.tick == self.segment["end_step"]:
            self.segment = next(self.segments, None)
            if not self.segment or self.segment["start_step"] != self.tick:
                raise ValueError("Missing controller segment")
            self.n_segments += 1
        if owner != self.segment["call_id"] or owner != self.stack[-1]["id"]:
            raise ValueError("Mismatched command owner")
        # The controller target, including its phase, must be knowable BEFORE dispatch.
        _same(
            _description(self.stack[-1]["call"], control),
            {k: self.segment[k] for k in ("phase", "channels")},
            f"controller at {self.tick}",
        )
        recorded = next(self.commands, None)
        if recorded is None or not np.array_equal(np.asarray(requested, dtype=recorded.dtype), recorded):
            raise ValueError(f"Different native action at {self.tick}")
        self.tick += 1
        return dict(obs=_observation(self.ep, self.tick), end=self.tick == len(self.ep))

    def finish(self):
        if (
            self.stack
            or self.turn
            or self.tick != len(self.ep)
            or not self.tick
            or self.segment is None
            or self.segment["end_step"] != self.tick
        ):
            raise ValueError("Incomplete policy execution")
        for pending in (self.decisions, self.calls, self.segments, self.commands):
            if next(pending, None) is not None:
                raise ValueError("Unconsumed public events")
        return dict(steps=self.tick, decisions=self.n_decisions, calls=self.n_calls, segments=self.n_segments)


def reproduce(ep):
    specs = registry(ep.robot, ep.profile, {})
    timed = {k for k, s in specs.items() if s.implementation == "learned" and k != "run_policy"}
    host = _Observer(ep, timed_tools=timed)
    obs = _observation(ep, 0)
    goal = public_goal(obs["instruction"], ep.robot)
    if goal not in {"served", "stocked"}:
        raise ValueError("Expected a long service or restock instruction")
    # Never reveal the successful trajectory's actual length to the worker.
    config = dict(env_id=ep.robot, profile=ep.profile, models={}, horizon=10**7, record_turns=True)
    (program,) = programs(goal, ep.profile, specs, {})
    context = mp.get_context("spawn")
    reader, writer = context.Pipe()
    proc = context.Process(target=worker, args=(writer, config, obs, program))
    proc.start()
    writer.close()
    try:
        while reader.poll(180):
            event = reader.recv()
            if event == ("finish", "episode_boundary"):
                return dict(goal=goal, **host.finish(), routing_interventions=_routing(ep, goal))
            if event[0] == "error":
                raise RuntimeError(event[1])
            reply = host.check(event)
            if reply is not None:
                reader.send(reply)
        raise TimeoutError("Public worker did not respond")
    finally:
        reader.close()
        proc.join(3)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = Dataset(args.dataset)
    results = []
    for index in range(len(source)):
        with source.open(index) as ep:
            record = dict(index=index, **reproduce(ep))
            print(encode(record), flush=True)
            results.append(record)
    data = dict(
        schema="alpha_gym.rua.public_reproduction/v1",
        checker=file_hash(__file__),
        dataset=source.summary(),
        episodes=results,
    )
    write(args.out, dict(**data, sha256=digest(data)))


if __name__ == "__main__":
    main()
