"""Trusted, fixed program interpreter. Only public observations enter the child process."""

from __future__ import annotations

import time
import traceback

import numpy as np

from ..harness.contracts import STATUSES, EpisodeEnd
from ..harness.providers.inference import LiberoPolicy, segment
from ..harness.registry import NUMERIC, adapter_for, registry, registry_id
from ..harness.services.numerical import back_project, numeric
from ..planning.regression import arguments, programs, public_goal


class Context:
    def __init__(
        self,
        send,
        obs,
        *,
        env_id,
        profile,
        models,
        horizon,
        mobile_spec=None,
        qualification=False,
        toolset="skills",
        producer="agent",
        record_turns=False,
    ):
        self.send, self.obs = send, obs
        self.env_id, self.profile, self.models, self.horizon = env_id, profile, models, horizon
        self.mobile_spec = mobile_spec
        self.toolset = toolset
        self.tick = 0
        self.stack: list[tuple[str, str, int]] = []
        self.history: list[dict] = []
        self.next_id = 0
        self.client: LiberoPolicy | None = None
        self.specs = registry(env_id, profile, models, qualification=qualification, toolset=toolset)
        self.in_turn = False
        self.record_turns = record_turns
        self.producer = producer
        factory, self.tools = adapter_for(env_id)
        self.adapter = factory(self)

    def begin_turn(self, calls):
        if self.in_turn or self.stack:
            raise ValueError("Overlapping turns")
        if self.record_turns:
            self.send(("decision", calls))
        self.in_turn = True

    def end_turn(self):
        if self.record_turns:
            self.send(("decision_end",))
        self.in_turn = False

    def has(self, name):
        return name in self.specs

    def step(self, action, *, control=None):
        if not self.stack or self.tick >= self.horizon:
            raise EpisodeEnd
        if any(self.tick - start >= self.specs[tool].max_steps for _, tool, start in self.stack):
            raise ValueError("Exceeded tool budget")
        event = ("step", self.stack[-1][0], np.asarray(action).copy())
        reply = self.send((*event, control) if self.record_turns else event)
        self.obs = reply["obs"]
        self.tick += 1
        if reply["end"]:
            raise EpisodeEnd
        return self.obs

    def call(self, name, **args):
        if not self.has(name):
            return dict(status="unsupported", reason="unavailable_capability")
        parameters = {
            item.split(":")[0]: item.split(":")[0].endswith("?") for item in self.specs[name].inputs
        }
        allowed = {key.rstrip("?") for key in parameters}
        if args.keys() - allowed or any(
            not optional and key not in args for key, optional in parameters.items()
        ):
            raise ValueError(f"Invalid parameters for {name}")
        own_turn = not self.in_turn
        if own_turn:
            self.begin_turn([dict(tool=name, arguments=args)])
        self.next_id += 1
        ref = f"call_{self.next_id:05d}"
        parent = self.stack[-1][0] if self.stack else None
        caller = (
            self.producer
            if parent is None
            else "provider"
            if name in ("predict_chunk", "segment")
            else ("controller" if self.specs[name].category == "control" else "skill")
        )
        origin = "instruction_and_profile" if caller == "agent" and not self.history else "public_program"
        self.send(
            (
                "begin",
                dict(
                    call_id=ref,
                    parent_call_id=parent,
                    caller=caller,
                    tool=name,
                    arguments=args,
                    version=self.specs[name].version,
                    observation_step=self.tick,
                    start_step=self.tick,
                    sources=dict(origin=origin, observation=self.tick, prior_receipts=len(self.history)),
                ),
            )
        )
        self.stack.append((ref, name, self.tick))
        result = dict(status="failed", reason="tool_error")
        started = time.monotonic()
        try:
            result = self._invoke(name, args)
            if result.get("status") not in STATUSES:
                raise ValueError(f"Invalid status from {name}")
            return result
        except EpisodeEnd:
            result = dict(status="uncertain", reason="episode_boundary")
            raise
        finally:
            _, _, start = self.stack.pop()
            receipt = dict(
                call_id=ref,
                steps_executed=self.tick - start,
                end_step=self.tick,
                observation_ref=self.tick,
                result=result,
            )
            if self.record_turns and self.specs[name].implementation == "learned" and name != "run_policy":
                self.send(("inference", time.monotonic() - started))
            self.send(("end", receipt))
            if own_turn:
                self.end_turn()
            self.history.append(dict(tool=name, status=result.get("status"), call_id=ref, end_step=self.tick))

    def _invoke(self, name, args):
        if name in self.tools:
            return self.adapter.execute(name, **args)
        if name in NUMERIC:
            return numeric(name, args)
        if name == "get_robot_state":
            return dict(status="success", proprioception=self.obs["proprioception"])
        if name == "get_history":
            return dict(status="success", history=self.history.copy())
        if name in ("observe", "reobserve"):
            camera = args.get("camera", next(iter(self.obs["cameras"])))
            if camera not in self.obs["cameras"]:
                raise ValueError("Unknown camera")
            return dict(status="success", camera=camera, observation_ref=self.tick)
        if name == "back_project":
            if self.env_id == "dual_franka" and "wrist" in args["camera"]:
                return dict(status="unsupported", reason="fisheye_projection_required")
            return back_project(self.obs["cameras"][args["camera"]], args["pixel"])
        if name == "segment":
            rgb = self.obs["cameras"][args["camera"]]["rgb"]
            result = segment(rgb, args["prompt"], self.models["segment"])
            result["model_input"] = {"image": rgb, "prompt": args["prompt"]}
            return result
        if name == "native_step":
            self.step(args["action"])
            return dict(status="success")
        if name == "predict_chunk":
            if self.client is None:
                self.client = LiberoPolicy(self.models["policy"])
            return self.client.predict(self.obs, self.tick)
        if name == "run_policy":
            start = self.tick
            while self.tick - start < args["max_steps"]:
                chunk = self.call("predict_chunk")["actions"]
                for action in chunk[: min(5, args["max_steps"] - self.tick + start)]:
                    self.step(np.clip(action, -1, 1))
            return dict(status="uncertain", reason="policy_budget")
        raise ValueError("Unbound tool")

    def run(self, program):
        from ..planning.conditional import ConditionalProgram, run

        if isinstance(program, ConditionalProgram):
            return run(self, program)
        goal = public_goal(self.obs["instruction"], self.env_id)
        if registry_id(self.specs, self.models) != program.registry_digest or program not in programs(
            goal, self.profile, self.specs, self.models
        ):
            raise ValueError("Program not grounded in this public instruction and capability set")
        if program.goal == "stocked":
            from ..harness.adapters.kitchen_packing import pack

            return pack(self)
        if self.env_id == "robocasa365":
            from ..harness.adapters import kitchen_doors

            if program.goal in kitchen_doors.QUERIES:
                return kitchen_doors.close(self, program.goal)
        if program.goal == "microwave_off" and self.env_id == "robocasa365":
            from ..harness.adapters.kitchen_microwave import press

            return press(self)
        if self.env_id == "dual_franka":
            from ..harness.adapters.franka import ATOMIC_PATH

            if program.calls == ATOMIC_PATH:
                return self.adapter.run_atomic()
        if self.env_id.startswith("libero"):
            from ..harness.adapters.libero import PLATE_PATH
            from ..planning.grounding import DRAWER_PATH, open_drawer

            if program.goal == "placed" and program.calls == PLATE_PATH:
                return self.adapter.place_bowl()["status"]
            if program.goal == "served":
                from ..harness.adapters.libero_service import serve

                return serve(self)
            from ..harness.adapters import libero_operations

            if program.goal in libero_operations.PATHS:
                return libero_operations.execute(self, program)
            if program.calls == DRAWER_PATH:
                return open_drawer(self)
        retries = 0
        for tool in program.calls:
            while True:
                result = self.call(tool, **arguments(tool, self, program))
                if result["status"] == "success":
                    break
                if not result.get("recoverable") or retries >= program.retry_limit:
                    return result["status"]
                retries += 1
                self.call("reobserve")
        return "success"


def worker(pipe, config, obs, program, producer_fn=None):
    def send(event):
        pipe.send(event)
        if event[0] == "step":
            return pipe.recv()

    ctx = None
    try:
        ctx = Context(send, obs, **config)
        if producer_fn is None:
            status = ctx.run(program)
        else:
            from .decisions import PublicSession

            session = PublicSession(ctx)
            producer_fn(session)
            status = "finished" if session.finished else "returned"
        send(("finish", status))
    except EpisodeEnd:
        send(("finish", "episode_boundary"))
    except Exception:
        try:
            send(("error", traceback.format_exc(limit=5)))
        except (BrokenPipeError, ConnectionResetError, EOFError):
            # The host already aborted and journaled the pending dispatch.
            # No channel remains for a second error receipt.
            return
    finally:
        if ctx and ctx.client:
            ctx.client.close()
        pipe.close()
