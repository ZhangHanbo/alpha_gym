"""Eval matrix runner: (sim × robot × task × split × perturb) → CSV + JSON.

Walks the task registry and runs N episodes per cell. Per-direction success
predicates come from ``alpha_gym.benchmarks.success_registry``; the COLOSSEUM-style
perturbation suite comes from ``alpha_gym.benchmarks.evaluation.perturbations``.

Policies:
    --policy zero                 : zero-action baseline (smoke)
    --policy scripted:<name>      : scripted policy registered in scripted_policies
    --policy bc:<ckpt.pt>         : BC checkpoint produced by `train_bc`
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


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
    # contact / control quality (force-critical tasks)
    mean_contact_force: Optional[float] = None
    max_contact_force: Optional[float] = None
    # long-horizon
    subtask_completion_rates: Optional[List[float]] = None
    progress_score: Optional[float] = None
    # perturbation / split
    split: str = "train"
    perturb_label: str = "nominal"
    # status
    status: str = "ok"
    reason: str = ""
    # paraphrase robustness
    instruction_paraphrase_sr: Optional[float] = None


# ─────────────────────────────────────────────────────────────────────
# Policy plumbing
# ─────────────────────────────────────────────────────────────────────


Policy = Callable[[Dict[str, Any]], np.ndarray]


def zero_policy(obs: Dict[str, Any]) -> np.ndarray:
    return np.zeros(8, dtype=np.float32)


def load_policy(spec: str) -> Tuple[Policy, str]:
    """Parse `--policy` argument into a callable. Returns (policy, label)."""
    if spec == "zero":
        return zero_policy, "zero"
    if spec.startswith("scripted:"):
        name = spec[len("scripted:"):]
        return _load_scripted(name), f"scripted:{name}"
    if spec.startswith("bc:"):
        ckpt = Path(spec[len("bc:"):])
        return _load_bc(ckpt), f"bc:{ckpt.name}"
    raise ValueError(f"unknown policy spec {spec!r}")


def _load_bc(ckpt: Path) -> Policy:
    """Load a v2 BC checkpoint produced by `alpha_gym.baselines.train_bc`.

    v2 checkpoints embed their normalization constants, so evaluation
    needs no dataset access: observations are normalized in, predicted
    actions denormalized out.
    """
    import torch  # type: ignore

    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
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

    def _bc(obs: Dict[str, Any]) -> np.ndarray:
        qpos = _obs_qpos(obs)
        if qpos.shape[0] != in_dim:
            # right-pad / clip to match training
            tmp = np.zeros(in_dim, dtype=np.float32)
            tmp[: min(in_dim, qpos.shape[0])] = qpos[:in_dim]
            qpos = tmp
        with torch.no_grad():
            x = torch.from_numpy((qpos - q_mean) / q_std).float().unsqueeze(0)
            y = model(x).squeeze(0).numpy()
        return (y * a_std + a_mean).astype(np.float32)

    return _bc


_SCRIPTED_POLICIES: Dict[str, Policy] = {}


def register_scripted_policy(name: str, policy: Policy) -> None:
    if name in _SCRIPTED_POLICIES:
        raise ValueError(f"scripted policy {name!r} already registered")
    _SCRIPTED_POLICIES[name] = policy


def _load_scripted(name: str) -> Policy:
    if name not in _SCRIPTED_POLICIES:
        raise KeyError(f"unknown scripted policy {name!r}; registered: {sorted(_SCRIPTED_POLICIES)}")
    return _SCRIPTED_POLICIES[name]


# ─────────────────────────────────────────────────────────────────────
# Per-cell runner
# ─────────────────────────────────────────────────────────────────────


def run_one(
    task_id: str,
    *,
    episodes: int,
    policy: Policy,
    split: str = "train",
    perturb_label: str = "nominal",
    perturb_spec: Optional[Dict[str, Any]] = None,
    seed_base: int = 0,
) -> EvalResult:
    from alpha_gym.benchmarks import get, make
    from alpha_gym.benchmarks import success_registry

    spec = get(task_id)
    try:
        spec, backend = make(task_id)
    except Exception as exc:  # noqa: BLE001
        return EvalResult(
            task_id=task_id, sim=spec.sim_backend, robot=spec.embodiment_name,
            episodes=0, success_rate=0.0, wall_clock_s=0.0,
            split=split, perturb_label=perturb_label,
            status="skipped", reason=f"{type(exc).__name__}: {exc}"[:200],
        )

    # Apply perturbation if requested
    if perturb_spec:
        try:
            backend.apply_dr(perturb_spec)
        except NotImplementedError as exc:
            backend.close()
            return EvalResult(
                task_id=task_id, sim=spec.sim_backend, robot=spec.embodiment_name,
                episodes=0, success_rate=0.0, wall_clock_s=0.0,
                split=split, perturb_label=perturb_label,
                status="skipped", reason=f"DR unsupported: {exc}"[:200],
            )

    pred_name = spec.success.name if spec.success else None
    pred_extras = (spec.success.extras if spec.success else {}) or {}

    successes = 0
    step_counts: List[int] = []
    contact_forces: List[float] = []
    subtask_done_counts: List[float] = []
    started = time.time()
    try:
        for ep in range(episodes):
            obs = backend.reset(seed=seed_base + ep)
            ep_success = False
            ep_steps = 0
            ep_max_force = 0.0
            ep_subtask_progress = 0.0
            for step in range(spec.horizon):
                action = policy(obs)
                obs, reward, terminated, truncated, info = backend.step(action)
                ep_steps += 1
                # Aggregate contact force if present (the state-projection
                # layer writes it into info; obs kept for compatibility)
                mcf = info.get("max_contact_force_N") if isinstance(info, dict) else None
                if mcf is None and isinstance(obs, dict):
                    mcf = obs.get("max_contact_force_N")
                if mcf is not None:
                    ep_max_force = max(ep_max_force, float(_scalar(mcf)))
                # Long-horizon progress
                if isinstance(info, dict) and "subtasks_completed" in info:
                    sc = np.asarray(info["subtasks_completed"]).reshape(-1)
                    if sc.size:
                        ep_subtask_progress = float(sc.mean())
                # Success predicate
                done_t = bool(_scalar(terminated))
                done_tr = bool(_scalar(truncated))
                if pred_name is not None and success_registry.evaluate(
                    pred_name, obs if isinstance(obs, dict) else {}, info or {}, pred_extras
                ):
                    ep_success = True
                if done_t or done_tr:
                    if not ep_success and pred_name is None:
                        # legacy heuristic — `reward > 0` at terminal step
                        ep_success = float(_scalar(reward)) > 0
                    break
            if ep_success:
                successes += 1
            step_counts.append(ep_steps)
            contact_forces.append(ep_max_force)
            subtask_done_counts.append(ep_subtask_progress)
    except Exception as exc:  # noqa: BLE001
        elapsed = time.time() - started
        backend.close()
        return EvalResult(
            task_id=task_id, sim=spec.sim_backend, robot=spec.embodiment_name,
            episodes=0, success_rate=0.0, wall_clock_s=round(elapsed, 2),
            split=split, perturb_label=perturb_label,
            status="error", reason=f"{type(exc).__name__}: {exc}"[:200],
        )
    elapsed = time.time() - started
    backend.close()

    return EvalResult(
        task_id=task_id, sim=spec.sim_backend, robot=spec.embodiment_name,
        episodes=episodes, success_rate=successes / max(1, episodes),
        wall_clock_s=round(elapsed, 2),
        mean_episode_steps=float(np.mean(step_counts)) if step_counts else 0.0,
        mean_contact_force=float(np.mean(contact_forces)) if any(contact_forces) else None,
        max_contact_force=float(max(contact_forces)) if any(contact_forces) else None,
        progress_score=float(np.mean(subtask_done_counts)) if any(subtask_done_counts) else None,
        split=split, perturb_label=perturb_label,
        status="ok", reason="",
    )


def _scalar(x) -> float:
    if hasattr(x, "item"):
        try:
            return float(x.item())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(x, np.ndarray):
        return float(x.reshape(-1)[0])
    return float(x)


def _obs_qpos(obs: Dict[str, Any]) -> np.ndarray:
    if "qpos" in obs:
        v = obs["qpos"]
    elif "observation.state" in obs:
        v = obs["observation.state"]
    elif "agent" in obs and isinstance(obs["agent"], dict) and "qpos" in obs["agent"]:
        v = obs["agent"]["qpos"]
    else:
        return np.zeros(0, dtype=np.float32)
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float32).reshape(-1)


# ─────────────────────────────────────────────────────────────────────
# Top-level CLI
# ─────────────────────────────────────────────────────────────────────


def _resolve_perturb(mode: str) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
    from alpha_gym.benchmarks.evaluation.perturbations import (
        multi_axis_combined,
        nominal_spec,
        single_axis_sweep,
    )
    if mode == "none":
        return [("nominal", None)]
    if mode == "single":
        return [("nominal", None)] + [(label, spec) for label, spec in single_axis_sweep()]
    if mode == "multi":
        nlabel, nspec = nominal_spec()
        ml1 = multi_axis_combined(1)
        ml2 = multi_axis_combined(2)
        return [("nominal", None), ml1, ml2]
    raise ValueError(f"unknown --perturb mode {mode!r}; choose: none|single|multi")


def main() -> None:
    parser = argparse.ArgumentParser(description="alpha_gym eval matrix runner")
    parser.add_argument("--tasks", default="all",
                        help="comma-separated task ids, or 'all'")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("/tmp/alpha_gym_results.csv"))
    parser.add_argument("--out-report", type=Path, default=None,
                        help="optional path for a JSON report with aggregates.")
    parser.add_argument("--policy", default="zero",
                        help="zero | scripted:<name> | bc:<path>")
    parser.add_argument("--split", default="train",
                        help="train | novel_object | novel_instance | novel_scene | novel_instruction | novel_embodiment")
    parser.add_argument("--perturb", default="none", choices=("none", "single", "multi"),
                        help="COLOSSEUM-style perturbation mode")
    parser.add_argument("--seeds", type=int, default=1, help="evaluation seeds (≥3 for stats)")
    args = parser.parse_args()

    from alpha_gym.benchmarks import list_tasks

    if args.tasks == "all":
        tasks = list_tasks()
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    policy_fn, policy_label = load_policy(args.policy)
    perturb_cells = _resolve_perturb(args.perturb)

    rows: List[EvalResult] = []
    for task in tasks:
        for label, p_spec in perturb_cells:
            for s in range(args.seeds):
                rows.append(run_one(
                    task, episodes=args.episodes, policy=policy_fn,
                    split=args.split, perturb_label=label, perturb_spec=p_spec,
                    seed_base=s * 1000,
                ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys()) if rows else list(asdict(EvalResult(
        task_id="", sim="", robot="", episodes=0, success_rate=0.0, wall_clock_s=0.0)).keys())
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            row = asdict(r)
            # CSV doesn't store lists nicely — flatten
            if isinstance(row.get("subtask_completion_rates"), list):
                row["subtask_completion_rates"] = ",".join(f"{x:.3f}" for x in row["subtask_completion_rates"])
            writer.writerow(row)

    print(f"[eval] wrote {len(rows)} rows to {args.out}")
    for r in rows:
        print(f"  {r.task_id:35s} {r.perturb_label:30s} succ={r.success_rate:.2f}  "
              f"steps={r.mean_episode_steps:.0f}  status={r.status}  {r.reason}")

    if args.out_report:
        report = _build_report(rows, policy_label=policy_label,
                               split=args.split, perturb_mode=args.perturb)
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(report, indent=2, sort_keys=True))
        print(f"[eval] wrote JSON report to {args.out_report}")


def _build_report(rows: List[EvalResult], *, policy_label: str,
                  split: str, perturb_mode: str) -> Dict[str, Any]:
    """Aggregate per-task / per-direction / per-perturb-axis."""
    by_task: Dict[str, List[EvalResult]] = {}
    by_axis: Dict[str, List[EvalResult]] = {}
    for r in rows:
        by_task.setdefault(r.task_id, []).append(r)
        # axis = part before ':' in perturb_label
        axis = r.perturb_label.split(":", 1)[1].split(":")[0] if ":" in r.perturb_label else r.perturb_label
        by_axis.setdefault(axis, []).append(r)

    def _agg(rs):
        oks = [r for r in rs if r.status == "ok"]
        if not oks:
            return {"n": 0, "mean_sr": 0.0, "n_skipped": len(rs)}
        srs = [r.success_rate for r in oks]
        return {
            "n": len(oks), "n_skipped": len(rs) - len(oks),
            "mean_sr": float(np.mean(srs)),
            "std_sr": float(np.std(srs)),
            "min_sr": float(np.min(srs)),
            "max_sr": float(np.max(srs)),
        }

    return {
        "policy": policy_label,
        "split": split,
        "perturb_mode": perturb_mode,
        "n_rows": len(rows),
        "per_task": {tid: _agg(rs) for tid, rs in by_task.items()},
        "per_axis": {axis: _agg(rs) for axis, rs in by_axis.items()},
        "headline": _agg(rows),
    }


if __name__ == "__main__":
    main()
