"""Per-direction success predicates.

A `TaskSpec.success.name` resolves to one of the callables here. Predicates
take the latest ``(obs, info, extras)`` triple and return a bool. They are
side-effect-free and pure-Python so they can be evaluated either inside the
sim step or after the fact on a recorded `Episode`.

Each predicate signature:
    predicate(obs: dict, info: dict, extras: dict) -> bool

`extras` carries the ``SuccessSpec.extras`` dict (per-task thresholds,
target zones, etc.). `obs` is whatever the sim backend returns; `info` is
the gymnasium info dict.

Malformed predicate wiring is an evaluation error, not a task failure. Missing
inputs and predicate bugs therefore carry distinct exception types so result
aggregation cannot silently turn infrastructure faults into zero success.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

Predicate = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], bool]

REGISTRY: dict[str, Predicate] = {}


class SuccessEvaluationError(RuntimeError):
    """Base class for success-criterion infrastructure failures."""


class UnknownSuccessPredicateError(SuccessEvaluationError):
    """The task references an unregistered predicate."""


class MissingSuccessInputError(SuccessEvaluationError):
    """A registered predicate did not receive its required projected state."""


class SuccessPredicateError(SuccessEvaluationError):
    """A predicate implementation raised unexpectedly."""


def register(name: str, predicate: Predicate) -> None:
    if name in REGISTRY:
        raise ValueError(f"success predicate already registered: {name}")
    REGISTRY[name] = predicate


def get(name: str) -> Predicate:
    if name not in REGISTRY:
        raise UnknownSuccessPredicateError(
            f"unknown success predicate {name!r}; known: {sorted(REGISTRY)}"
        )
    return REGISTRY[name]


def evaluate(name: str, obs: dict[str, Any], info: dict[str, Any], extras: dict[str, Any]) -> bool:
    """Look up and invoke a predicate without swallowing implementation bugs."""
    predicate = get(name)
    try:
        return bool(predicate(obs, info, extras))
    except SuccessEvaluationError:
        raise
    except Exception as exc:
        raise SuccessPredicateError(
            f"success predicate {name!r} raised {type(exc).__name__}: {exc}"
        ) from exc


def evaluate_step(
    success_spec: Any,
    obs: Any,
    info: Any,
    *,
    reward: float,
    terminated: bool,
) -> bool:
    """Canonical per-step success decision, shared by demo generators and
    the eval runner (one definition of success across the framework).

    Ordering:
      1. ``success_spec`` given → its inline ``predicate`` if set, else the
         registry predicate named by ``success_spec.name``;
      2. ``info["success"]`` present → that flag;
      3. legacy last resort: ``terminated and reward > 0``. This is the ONLY
         place the old reward heuristic survives.
    """
    obs_d = obs if isinstance(obs, dict) else {}
    info_d = info if isinstance(info, dict) else {}
    if success_spec is not None:
        predicate = getattr(success_spec, "predicate", None)
        if predicate is not None:
            try:
                return bool(predicate(obs_d, info_d, success_spec.extras or {}))
            except SuccessEvaluationError:
                raise
            except Exception as exc:
                raise SuccessPredicateError(
                    f"inline success predicate raised {type(exc).__name__}: {exc}"
                ) from exc
        return evaluate(success_spec.name, obs_d, info_d, success_spec.extras or {})
    if "success" in info_d:
        val = info_d["success"]
        if hasattr(val, "item") and getattr(val, "ndim", 1) == 0:
            val = val.item()
        try:
            return bool(np.asarray(val).reshape(-1)[0])
        except (TypeError, ValueError, IndexError) as exc:
            raise MissingSuccessInputError("info['success'] is not scalar-like") from exc
    return bool(terminated) and float(reward) > 0


def native_success(obs, info, extras) -> bool:
    """Use the explicit success flag supplied by the retained runtime."""
    if "success" not in info:
        raise MissingSuccessInputError("required success input 'success' is missing")
    value = np.asarray(info["success"])
    if value.size != 1:
        raise MissingSuccessInputError("info['success'] must contain one boolean")
    return bool(value.reshape(-1)[0])


register("native_success", native_success)

__all__ = [
    "MissingSuccessInputError", "Predicate", "REGISTRY", "SuccessEvaluationError",
    "SuccessPredicateError", "UnknownSuccessPredicateError", "evaluate", "evaluate_step",
    "get", "register",
]
