"""Eval matrix runner: (sim × robot × task × split × perturb) → CSV + JSON.

Walks the task registry and runs N episodes per cell. Success uses
``success_registry.evaluate_step`` — the SAME decision demo generation
uses. Splits come from ``splits.py`` (seed partitions; unimplemented
novel_* names ERROR instead of silently reporting train numbers). The
COLOSSEUM perturbation suite is applied live through each backend's DR
handlers; per-cell applied/skipped axes are recorded in the results.

Policies:
    --policy zero                 : per-task zero-action baseline (smoke)
    --policy scripted:<name>      : scripted policy registered in scripted_policies
    --policy bc:<ckpt.pt>         : v2 BC checkpoint produced by `train_bc`
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.benchmarks.evaluation.splits import Split, UnsupportedSplitError, get_split
from alpha_gym.simulations.obs_utils import backend_qpos, zero_policy_for
from alpha_gym.simulations.obs_utils import obs_to_qpos as _obs_qpos
from alpha_gym.simulations.obs_utils import scalarize as _scalar

# ─────────────────────────────────────────────────────────────────────
# Result schema
# ─────────────────────────────────────────────────────────────────────


@dataclass
class EvalResult:
    """One row in the eval matrix."""

    task_id: str
    sim: str
    robot: str
    episodes: int
    success_rate: float
    wall_clock_s: float
    mean_episode_steps: float = 0.0
    horizon: int = 0
    policy: str = ""
    # contact / control quality (force-critical tasks)
    mean_contact_force: float | None = None
    max_contact_force: float | None = None
    # long-horizon (populated only when the env/projection supplies
    # info["subtasks_completed"])
    subtask_completion_rates: list[float] | None = None
    progress_score: float | None = None
    # perturbation / split
    split: str = "train"
    seed_lo: int = 0
    seed_hi: int = 0
    perturb_label: str = "nominal"
    dr_axes_applied: str | None = None
    dr_axes_skipped: str | None = None
    # status
    status: str = "ok"
    reason: str = ""
    failure_kind: str | None = None
    exception_type: str | None = None
    degraded_features: list[str] | None = None
    diagnostics: dict[str, Any] | None = None


# ─────────────────────────────────────────────────────────────────────
# Policy plumbing
# ─────────────────────────────────────────────────────────────────────


Policy = Callable[[dict[str, Any]], np.ndarray]
PolicyFactory = Callable[[Any], Policy]  # TaskSpec -> Policy


def load_policy(spec_str: str) -> tuple[PolicyFactory, str]:
    """Parse `--policy` into a per-task policy factory. Returns (factory, label).

    The zero policy is task-dependent (action width comes from the task's
    embodiment); scripted/BC policies are task-independent callables.
    """
    if spec_str == "zero":
        return (lambda task_spec: zero_policy_for(task_spec)), "zero"
    if spec_str.startswith("scripted:"):
        name = spec_str[len("scripted:") :]
        policy = _load_scripted(name)
        return (lambda task_spec: policy), f"scripted:{name}"
    if spec_str.startswith("bc:"):
        ckpt = Path(spec_str[len("bc:") :])
        policy = _load_bc(ckpt)
        return (lambda task_spec: policy), f"bc:{ckpt.name}"
    raise ValueError(f"unknown policy spec {spec_str!r}")


def _load_bc(ckpt: Path) -> Policy:
    """Load a v2 BC checkpoint produced by `alpha_gym.baselines.train_bc`.

    v2 checkpoints embed their normalization constants, so evaluation
    needs no dataset access: observations are normalized in, predicted
    actions denormalized out.
    """
    import torch

    blob = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    if blob.get("format_version", 1) < 2 or "norm" not in blob:
        raise ValueError(
            f"checkpoint {ckpt} is pre-v2 (no embedded normalization); "
            "retrain with alpha_gym.baselines.train_bc"
        )
    in_dim = blob["in_dim"]
    out_dim = blob["out_dim"]
    norm = blob["norm"]
    eps = float(norm.get("eps", 1e-6))
    q_mean = np.asarray(norm["qpos_mean"], dtype=np.float32)
    q_std = np.asarray(norm["qpos_std"], dtype=np.float32) + eps
    a_mean = np.asarray(norm["action_mean"], dtype=np.float32)
    a_std = np.asarray(norm["action_std"], dtype=np.float32) + eps

    from alpha_gym.baselines.train_bc import build_mlp

    model = build_mlp(in_dim, out_dim, hidden=int(blob.get("hidden", 256)))
    model.load_state_dict(blob["state_dict"])
    model.eval()

    time_feature = bool(norm.get("time_feature", False))
    time_scale = float(norm.get("time_scale", 100.0))

    class _BCPolicy:
        """Stateful wrapper: reproduces the training-time TIME feature with
        a per-episode step counter (reset via the runner's bind hook)."""

        def __init__(self) -> None:
            self._t = 0
            self._backend = None

        def bind(self, backend, spec) -> None:  # noqa: ARG002 — episode reset
            self._t = 0
            self._backend = backend

        def __call__(self, obs: dict[str, Any]) -> np.ndarray:
            qpos = backend_qpos(self._backend, obs) if self._backend is not None else _obs_qpos(obs)
            if qpos.size == 0 and self._backend is not None:
                # state-mode obs is a flat tensor; the middleware state API
                # gives the exact qpos the demos recorded.
                qpos = np.asarray(self._backend.get_robot_qpos(), dtype=np.float32)
            base_dim = in_dim - 1 if time_feature else in_dim
            if qpos.shape[0] != base_dim:
                tmp = np.zeros(base_dim, dtype=np.float32)
                tmp[: min(base_dim, qpos.shape[0])] = qpos[:base_dim]
                qpos = tmp
            if time_feature:
                qpos = np.concatenate([qpos, [self._t / time_scale]]).astype(np.float32)
            self._t += 1
            with torch.no_grad():
                x = torch.from_numpy((qpos - q_mean) / q_std).float().unsqueeze(0)
                y = model(x).squeeze(0).numpy()
            return (y * a_std + a_mean).astype(np.float32)

    return _BCPolicy()


_SCRIPTED_POLICIES: dict[str, Policy] = {}


def register_scripted_policy(name: str, policy: Policy) -> None:
    if name in _SCRIPTED_POLICIES:
        raise ValueError(f"scripted policy {name!r} already registered")
    _SCRIPTED_POLICIES[name] = policy


def _load_scripted(name: str) -> Policy:
    if name not in _SCRIPTED_POLICIES:
        raise KeyError(f"unknown scripted policy {name!r}; registered: {sorted(_SCRIPTED_POLICIES)}")
    return _SCRIPTED_POLICIES[name]


# ─────────────────────────────────────────────────────────────────────
# Task filtering
# ─────────────────────────────────────────────────────────────────────


_FILTER_KEYS = (
    "direction",
    "tier",
    "contact_richness",
    "prehensile",
    "language_conditioned",
    "mobile_base",
    "bimanual",
    "embodiment_name",
    "sim_backend",
    "implementation_status",
    "generalization_axes",
)


def filter_tasks(task_ids: list[str], filter_str: str | None) -> list[str]:
    """AND-filter task ids by TaskSpec taxonomy fields.

    Syntax: ``"tier=long_horizon,mobile_base=wheeled"``. For the sequence
    field ``generalization_axes`` the match is membership.
    """
    if not filter_str:
        return task_ids
    from alpha_gym.benchmarks import get

    clauses: list[tuple[str, str]] = []
    for part in filter_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad filter clause {part!r}; expected key=value")
        key, value = (s.strip() for s in part.split("=", 1))
        if key not in _FILTER_KEYS:
            raise ValueError(f"unknown filter key {key!r}; valid keys: {_FILTER_KEYS}")
        clauses.append((key, value))

    out: list[str] = []
    for tid in task_ids:
        spec = get(tid)
        ok = True
        for key, value in clauses:
            actual = getattr(spec, key)
            if key == "generalization_axes":
                ok = value in tuple(actual or ())
            else:
                ok = str(actual) == value
            if not ok:
                break
        if ok:
            out.append(tid)
    return out


# ─────────────────────────────────────────────────────────────────────
# Per-cell runner
# ─────────────────────────────────────────────────────────────────────


def run_one(
    task_id: str,
    *,
    episodes: int,
    policy_factory: PolicyFactory,
    policy_label: str = "",
    split: Split | None = None,
    perturb_label: str = "nominal",
    perturb_spec: dict[str, Any] | None = None,
    seed_base: int = 0,
    state_obs: bool = False,
    backend: str | None = None,
) -> EvalResult:
    from alpha_gym.benchmarks import get, make, success_registry
    from alpha_gym.scenes.support import UnsupportedRobotError, UnsupportedSceneError
    from alpha_gym.simulations.runtime_registry import UnsupportedRuntimeBackendError

    spec = get(task_id)
    task_id = spec.task_id
    split = split or get_split(task_id, "train")
    backend_name = backend or spec.sim_backend
    # Runtime V2 returns state observations; state_obs remains a compatible CLI flag.
    del state_obs
    seed0 = split.seed_lo + (spec.reset.seed or 0) + seed_base
    if episodes <= 0 or seed0 < split.seed_lo or seed0 + episodes > split.seed_hi:
        raise ValueError(
            f"episode seeds [{seed0}, {seed0 + episodes}) exceed split {split.name!r} "
            f"[{split.seed_lo}, {split.seed_hi}) or episodes is not positive"
        )
    sim_kwargs_override: dict[str, Any] = {"seed": seed0}

    def _cell(**overrides: Any) -> EvalResult:
        base: dict[str, Any] = dict(
            task_id=task_id,
            sim=backend_name,
            robot=spec.embodiment_name,
            episodes=0,
            success_rate=0.0,
            wall_clock_s=0.0,
            horizon=spec.horizon,
            policy=policy_label,
            split=split.name,
            seed_lo=seed0,
            seed_hi=seed0 + episodes,
            perturb_label=perturb_label,
        )
        base.update(overrides)
        return EvalResult(**base)

    if spec.metadata.get("evaluation_ready") is False:
        return _cell(
            status="unsupported",
            failure_kind="unsupported",
            reason="task is not ready for formal evaluation",
        )

    try:
        spec, backend_instance = make(
            task_id,
            backend=backend,
            sim_kwargs_override=sim_kwargs_override,
        )
    except (UnsupportedRobotError, UnsupportedSceneError, UnsupportedRuntimeBackendError) as exc:
        return _cell(
            status="unsupported",
            failure_kind="unsupported",
            exception_type=type(exc).__name__,
            reason=f"{type(exc).__name__}: {exc}"[:200],
        )
    except Exception as exc:  # noqa: BLE001
        return _cell(
            status="configuration_error",
            failure_kind="configuration_error",
            exception_type=type(exc).__name__,
            reason=f"{type(exc).__name__}: {exc}"[:200],
        )

    dr_applied: str | None = None
    dr_skipped: str | None = None
    if perturb_spec:
        try:
            report = backend_instance.apply_dr(perturb_spec, allow_partial=True)
        except NotImplementedError as exc:
            backend_instance.close()
            return _cell(
                status="unsupported",
                failure_kind="unsupported",
                exception_type=type(exc).__name__,
                reason=f"DR unsupported: {exc}"[:200],
            )
        if report is not None:
            dr_applied, dr_skipped = report.as_labels()
            # A single-axis cell whose only axis was skipped must NOT report
            # a nominal success rate under a perturbed label.
            if len(perturb_spec) == 1 and not report.applied:
                axis, why = report.skipped[0]
                backend_instance.close()
                return _cell(
                    status="skipped",
                    failure_kind="unsupported",
                    reason=f"DR axis {axis} skipped: {why}"[:200],
                    dr_axes_applied=dr_applied,
                    dr_axes_skipped=dr_skipped,
                    degraded_features=[axis],
                )

    try:
        policy = policy_factory(spec)
    except Exception as exc:  # noqa: BLE001
        backend_instance.close()
        return _cell(
            status="policy_error",
            failure_kind="policy_error",
            exception_type=type(exc).__name__,
            reason=f"{type(exc).__name__}: {exc}"[:200],
        )
    successes = 0
    step_counts: list[int] = []
    contact_forces: list[float] = []
    final_subtasks: list[np.ndarray] = []
    started = time.time()
    phase = "reset"
    try:
        for ep in range(episodes):
            phase = "reset"
            if ep:
                # SceneSpec is immutable: each seed gets its own runtime instance.
                backend_instance.close()
                _, backend_instance = make(task_id, backend=backend, sim_kwargs_override={"seed": seed0 + ep})
                if perturb_spec:
                    backend_instance.apply_dr(perturb_spec, allow_partial=True)
            reset_options = dict(split.reset_options) or None
            obs = backend_instance.reset(seed=seed0 + ep, options=reset_options)
            if hasattr(policy, "bind"):
                # Planned experts re-bind per episode (fresh phase machine).
                policy.bind(backend_instance, spec)
            ep_success = False
            ep_steps = 0
            ep_max_force = 0.0
            ep_subtasks: np.ndarray | None = None
            for _step in range(spec.horizon):
                phase = "policy"
                action = policy(obs)
                phase = "runtime"
                obs, reward, terminated, truncated, info = backend_instance.step(action)
                ep_steps += 1
                # Contact force (state projection writes it into info)
                mcf = info.get("max_contact_force_N") if isinstance(info, dict) else None
                if mcf is None and isinstance(obs, dict):
                    mcf = obs.get("max_contact_force_N")
                if mcf is not None:
                    ep_max_force = max(ep_max_force, float(_scalar(mcf)))
                # Long-horizon progress
                if isinstance(info, dict) and "subtasks_completed" in info:
                    sc = np.asarray(info["subtasks_completed"]).reshape(-1)
                    if sc.size:
                        ep_subtasks = sc.astype(float)
                done_t = bool(_scalar(terminated))
                done_tr = bool(_scalar(truncated))
                phase = "success"
                if not ep_success and success_registry.evaluate_step(
                    spec.success,
                    obs,
                    info,
                    reward=float(_scalar(reward)),
                    terminated=done_t,
                ):
                    ep_success = True
                phase = "runtime"
                if done_t or done_tr:
                    break
            if ep_success:
                successes += 1
            step_counts.append(ep_steps)
            contact_forces.append(ep_max_force)
            if ep_subtasks is not None:
                final_subtasks.append(ep_subtasks)
    except Exception as exc:  # noqa: BLE001
        elapsed = time.time() - started
        backend_instance.close()
        if phase == "policy":
            failure_kind = "policy_error"
        elif isinstance(exc, success_registry.SuccessPredicateError):
            failure_kind = "configuration_error"
        else:
            failure_kind = "runtime_error"
        return _cell(
            status=failure_kind,
            failure_kind=failure_kind,
            exception_type=type(exc).__name__,
            reason=f"{type(exc).__name__}: {exc}"[:200],
            wall_clock_s=round(elapsed, 2),
            dr_axes_applied=dr_applied,
            dr_axes_skipped=dr_skipped,
        )
    elapsed = time.time() - started
    backend_instance.close()

    subtask_rates: list[float] | None = None
    progress: float | None = None
    if final_subtasks:
        width = max(len(s) for s in final_subtasks)
        padded = np.zeros((len(final_subtasks), width))
        for i, s in enumerate(final_subtasks):
            padded[i, : len(s)] = s
        subtask_rates = [float(x) for x in padded.mean(axis=0)]
        progress = float(padded.mean())

    return _cell(
        episodes=episodes,
        success_rate=successes / max(1, episodes),
        wall_clock_s=round(elapsed, 2),
        mean_episode_steps=float(np.mean(step_counts)) if step_counts else 0.0,
        mean_contact_force=float(np.mean(contact_forces)) if any(contact_forces) else None,
        max_contact_force=float(max(contact_forces)) if any(contact_forces) else None,
        subtask_completion_rates=subtask_rates,
        progress_score=progress,
        dr_axes_applied=dr_applied,
        dr_axes_skipped=dr_skipped,
        degraded_features=([item.split(":", 1)[0] for item in dr_skipped.split(";")] if dr_skipped else None),
        status="ok",
        reason="",
    )


# ─────────────────────────────────────────────────────────────────────
# Perturbation-label parsing + report
# ─────────────────────────────────────────────────────────────────────


def parse_perturb_label(label: str) -> tuple[str, str | None, int | None]:
    """ "nominal" → ("nominal", None, None);
    "single:<axis>:level<n>" → ("single", axis, n);
    "multi:level<n>" → ("multi", None, n)."""
    if label == "nominal":
        return "nominal", None, None
    parts = label.split(":")
    if parts[0] == "single" and len(parts) == 3:
        level = int(parts[2].removeprefix("level")) if parts[2].startswith("level") else None
        return "single", parts[1], level
    if parts[0] == "multi" and len(parts) == 2:
        level = int(parts[1].removeprefix("level")) if parts[1].startswith("level") else None
        return "multi", None, level
    return parts[0], None, None


def _resolve_perturb(mode: str) -> list[tuple[str, dict[str, Any] | None]]:
    from alpha_gym.benchmarks.evaluation.perturbations import (
        multi_axis_combined,
        single_axis_sweep,
    )

    if mode == "none":
        return [("nominal", None)]
    if mode == "single":
        return [("nominal", None)] + [(label, spec) for label, spec in single_axis_sweep()]
    if mode == "multi":
        return [("nominal", None), multi_axis_combined(1), multi_axis_combined(2)]
    raise ValueError(f"unknown --perturb mode {mode!r}; choose: none|single|multi")


def _provenance(argv: list[str]) -> dict[str, Any]:
    """Everything needed to reproduce the reported numbers."""
    try:
        git_sha = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or "unknown"
        )
    except Exception:  # noqa: BLE001
        git_sha = "unknown"
    try:
        import alpha_gym

        pkg_version = getattr(alpha_gym, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        pkg_version = "unknown"
    from importlib.metadata import PackageNotFoundError, version

    try:
        sim_version = version("pybullet")
    except PackageNotFoundError:
        sim_version = "not-installed"
    return {
        "git_sha": git_sha,
        "alpha_gym_version": pkg_version,
        "pybullet_version": sim_version,
        "python": sys.version.split()[0],
        "argv": list(argv),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _build_report(
    rows: list[EvalResult], *, policy_label: str, split: str, perturb_mode: str, argv: list[str] | None = None
) -> dict[str, Any]:
    """Aggregate per cell / per task (nominal-only) / per perturb axis.

    ``per_task`` and ``headline`` use NOMINAL cells only — averaging
    nominal with perturbed conditions produces a number that describes
    neither. Perturbed aggregates are reported separately.
    """

    def _agg(rs: list[EvalResult]) -> dict[str, Any]:
        oks = [r for r in rs if r.status == "ok"]
        if not oks:
            return {"n": 0, "mean_sr": 0.0, "n_skipped": len(rs)}
        srs = [r.success_rate for r in oks]
        return {
            "n": len(oks),
            "n_skipped": len(rs) - len(oks),
            "mean_sr": float(np.mean(srs)),
            "std_sr": float(np.std(srs)),
            "min_sr": float(np.min(srs)),
            "max_sr": float(np.max(srs)),
        }

    by_cell: dict[str, list[EvalResult]] = {}
    by_task_nominal: dict[str, list[EvalResult]] = {}
    by_axis: dict[str, list[EvalResult]] = {}
    nominal_rows: list[EvalResult] = []
    perturbed_rows: list[EvalResult] = []
    for r in rows:
        cell_key = f"{r.task_id}|{r.split}|{r.perturb_label}"
        by_cell.setdefault(cell_key, []).append(r)
        mode, axis, _level = parse_perturb_label(r.perturb_label)
        if mode == "nominal":
            nominal_rows.append(r)
            by_task_nominal.setdefault(r.task_id, []).append(r)
        else:
            perturbed_rows.append(r)
            by_axis.setdefault(axis or mode, []).append(r)

    report: dict[str, Any] = {
        "policy": policy_label,
        "split": split,
        "perturb_mode": perturb_mode,
        "n_rows": len(rows),
        "per_cell": {k: _agg(v) for k, v in sorted(by_cell.items())},
        "per_task": {tid: _agg(rs) for tid, rs in sorted(by_task_nominal.items())},
        "per_axis": {axis: _agg(rs) for axis, rs in sorted(by_axis.items())},
        "headline": _agg(nominal_rows),
        "perturbed_headline": _agg(perturbed_rows),
        "cells": {
            f"{r.task_id}|{r.split}|{r.perturb_label}#{i}": {
                "seed_lo": r.seed_lo,
                "seed_hi": r.seed_hi,
                "horizon": r.horizon,
                "status": r.status,
                "success_rate": r.success_rate,
                "dr_axes_applied": r.dr_axes_applied,
                "dr_axes_skipped": r.dr_axes_skipped,
                "failure_kind": r.failure_kind,
                "exception_type": r.exception_type,
                "degraded_features": r.degraded_features,
            }
            for i, r in enumerate(rows)
        },
        "provenance": _provenance(argv or sys.argv),
    }
    return report


# ─────────────────────────────────────────────────────────────────────
# Top-level CLI
# ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="alpha_gym eval matrix runner")
    parser.add_argument("--tasks", default="all", help="comma-separated task ids, or 'all'")
    parser.add_argument(
        "--filter",
        default=None,
        help='AND filter over taxonomy fields, e.g. "tier=long_horizon,mobile_base=wheeled"',
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("eval_out"), help="directory for results.csv + report.json"
    )
    parser.add_argument("--out", type=Path, default=None, help="explicit CSV path (overrides --out-dir)")
    parser.add_argument(
        "--out-report", type=Path, default=None, help="explicit JSON report path (overrides --out-dir)"
    )
    parser.add_argument("--policy", default="zero", help="zero | scripted:<name> | bc:<path>")
    parser.add_argument(
        "--split",
        default="train",
        help="train | test | novel_* (novel_* must be registered per task; otherwise this errors)",
    )
    parser.add_argument(
        "--perturb",
        default="none",
        choices=("none", "single", "multi"),
        help="COLOSSEUM-style perturbation mode",
    )
    parser.add_argument("--seeds", type=int, default=1, help="evaluation seeds (≥3 for stats)")
    parser.add_argument(
        "--backend",
        default=None,
        choices=("pybullet",),
        help="physics backend for both retained dual-arm runtimes",
    )
    parser.add_argument(
        "--state-obs",
        action="store_true",
        help="compatibility flag; Runtime V2 already returns state observations",
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.seeds <= 0:
        parser.error("--episodes and --seeds must be positive")

    from alpha_gym.benchmarks import get, list_tasks

    if args.tasks == "all":
        tasks = list_tasks()
    else:
        tasks = [get(t.strip()).task_id for t in args.tasks.split(",") if t.strip()]
    tasks = filter_tasks(tasks, args.filter)
    if not tasks:
        raise SystemExit("no tasks matched --tasks/--filter")

    # Resolve the split per task UP FRONT — unsupported names must abort,
    # never silently produce train-distribution numbers.
    try:
        task_splits = {t: get_split(t, args.split) for t in tasks}
    except UnsupportedSplitError as exc:
        raise SystemExit(f"--split {args.split!r}: {exc}")

    for task, split in task_splits.items():
        lo = split.seed_lo + (get(task).reset.seed or 0)
        if lo < split.seed_lo or lo + args.seeds * args.episodes > split.seed_hi:
            parser.error(f"requested episode seeds exceed {task}'s {split.name} split")
    policy_factory, policy_label = load_policy(args.policy)
    perturb_cells = _resolve_perturb(args.perturb)

    rows: list[EvalResult] = []
    for task in tasks:
        for label, p_spec in perturb_cells:
            for s in range(args.seeds):
                rows.append(
                    run_one(
                        task,
                        episodes=args.episodes,
                        policy_factory=policy_factory,
                        policy_label=policy_label,
                        split=task_splits[task],
                        perturb_label=label,
                        perturb_spec=p_spec,
                        seed_base=s * args.episodes,
                        state_obs=args.state_obs,
                        backend=args.backend,
                    )
                )

    out_csv = args.out or (args.out_dir / "results.csv")
    out_report = args.out_report or (args.out_dir / "report.json")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(asdict(rows[0]).keys())
        if rows
        else list(
            asdict(
                EvalResult(task_id="", sim="", robot="", episodes=0, success_rate=0.0, wall_clock_s=0.0)
            ).keys()
        )
    )
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            row = asdict(r)
            # CSV doesn't store lists nicely — flatten
            if isinstance(row.get("subtask_completion_rates"), list):
                row["subtask_completion_rates"] = ",".join(
                    f"{x:.3f}" for x in row["subtask_completion_rates"]
                )
            writer.writerow(row)

    print(f"[eval] wrote {len(rows)} rows to {out_csv}")
    for r in rows:
        print(
            f"  {r.task_id:35s} {r.perturb_label:30s} succ={r.success_rate:.2f}  "
            f"steps={r.mean_episode_steps:.0f}  status={r.status}  {r.reason}"
        )

    report = _build_report(rows, policy_label=policy_label, split=args.split, perturb_mode=args.perturb)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"[eval] wrote JSON report to {out_report}")


if __name__ == "__main__":
    main()
