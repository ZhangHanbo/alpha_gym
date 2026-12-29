"""Public ordered calls. References are resolved only against completed calls in this turn."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import asdict

from ..harness.contracts import EpisodeEnd
from ..util import encode


def bind(value, previous, tick):
    if isinstance(value, list):
        return [bind(v, previous, tick) for v in value]
    if isinstance(value, dict):
        return {k: bind(v, previous, tick) for k, v in value.items()}
    if not isinstance(value, str) or not value.startswith("$"):
        return value
    if not re.fullmatch(r"\$[0-9]+\.result(?:\.[A-Za-z0-9_]+)+", value):
        raise ValueError("Malformed result reference")
    index, _, *keys = value[1:].split(".")
    if int(index) >= len(previous):
        raise ValueError("Forward result reference")
    start, result = previous[int(index)]
    if tick != start or result["status"] != "success":
        raise ValueError("Stale or unconfirmed result")
    if hasattr(result, "tolist"):
        result = result.tolist()
    for k in keys:
        if hasattr(result, "tolist"):
            result = result.tolist()
        if k in ("model_input", "masks", "actions"):
            raise ValueError("Raw model buffers cannot be used as references")
        if isinstance(result, dict) and k in result:
            result = result[k]
        elif isinstance(result, (tuple, list)) and k.isdecimal() and int(k) < len(result):
            result = result[int(k)]
        else:
            raise ValueError("Unknown result field")
    return deepcopy(result.tolist() if hasattr(result, "tolist") else result)


class PublicSession:
    """Passed to trusted producer code in the observation-only worker process."""

    def __init__(self, ctx):
        self._ctx = ctx
        self.finished = False

    def describe(self):
        return dict(
            profile=self._ctx.profile,
            horizon=self._ctx.horizon,
            tools=[asdict(spec) for spec in self._ctx.specs.values()],
        )

    def observe(self):
        return deepcopy(self._ctx.obs)

    def act(self, calls):
        if self.finished:
            raise EpisodeEnd
        if not isinstance(calls, list) or not 1 <= len(calls) <= 32:
            raise ValueError("Expected 1 to 32 ordered calls")
        ctx = self._ctx
        encode(calls)
        for call in calls:
            if (
                not isinstance(call, dict)
                or set(call) != {"tool", "arguments"}
                or not ctx.has(call["tool"])
                or not isinstance(call["arguments"], dict)
            ):
                raise ValueError("Invalid or unavailable tool")
        results: list = []
        ctx.begin_turn(calls)
        try:
            for call in calls:
                args = bind(call["arguments"], results, ctx.tick)
                receipt = ctx.call(call["tool"], **args)
                results.append((ctx.tick, receipt))
                if receipt["status"] != "success":
                    break
        except EpisodeEnd:
            self.finished = True
            raise
        finally:
            ctx.end_turn()
        return [r for _, r in results]

    def finish(self):
        self.finished = True
