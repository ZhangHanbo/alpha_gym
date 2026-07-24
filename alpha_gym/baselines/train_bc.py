"""Behaviour cloning reference.

Trains a tiny MLP to imitate qpos→action mappings from an `AlphaGymDataset`.
Intentionally minimal architecture (the point is a correct, reproducible
reference for the eval matrix and dataset I/O — replace with diffusion /
ACT / VLA policies for real research), but with the training hygiene a
reference must have:

- fully seeded (episode split, shuffling, weight init);
- normalized inputs/outputs using the dataset's ``meta/stats.json``
  (pure std + `NORM_EPS` at use);
- episode-level train/val split (no intra-trajectory leakage) with the
  best-val checkpoint saved;
- checkpoint v2 embeds the normalization constants + training metadata, so
  evaluation needs NO dataset access; a ``.last.pt`` sibling carries
  optimizer state for ``--resume``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CKPT_FORMAT_VERSION = 2


def _import_torch():
    import torch  # noqa: WPS433
    import torch.nn as nn  # noqa: WPS433
    return torch, nn


def build_mlp(in_dim: int, out_dim: int, hidden: int = 256):
    torch, nn = _import_torch()
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_dim),
    )


def _stack_split(episodes, indices) -> Tuple[np.ndarray, np.ndarray]:
    qpos = np.concatenate([episodes[i].qpos for i in indices], axis=0).astype(np.float32)
    act = np.concatenate([episodes[i].action for i in indices], axis=0).astype(np.float32)
    return qpos, act


def _norm_constants(ds, qpos: np.ndarray, actions: np.ndarray) -> Dict[str, List[float]]:
    """Normalization constants from meta/stats.json, else from the arrays."""
    from alpha_gym.baselines.dataset_io import load_stats

    try:
        stats = load_stats(ds.root)
        return {
            "qpos_mean": stats["observation.state"]["mean"],
            "qpos_std": stats["observation.state"]["std"],
            "action_mean": stats["action"]["mean"],
            "action_std": stats["action"]["std"],
        }
    except (FileNotFoundError, KeyError):
        print("[bc] warning: no meta/stats.json — computing stats from loaded episodes")
        return {
            "qpos_mean": qpos.mean(axis=0).tolist(),
            "qpos_std": qpos.std(axis=0).tolist(),
            "action_mean": actions.mean(axis=0).tolist(),
            "action_std": actions.std(axis=0).tolist(),
        }


def train(
    dataset_root: Path,
    *,
    epochs: int = 1,
    batch_size: int = 256,
    lr: float = 3e-4,
    seed: int = 0,
    val_fraction: float = 0.1,
    out_path: Optional[Path] = None,
    device: str = "cpu",
    resume: bool = False,
) -> Path:
    torch, _ = _import_torch()
    from alpha_gym.baselines.dataset_io import NORM_EPS, AlphaGymDataset, CODEBASE_VERSION

    dataset_root = Path(dataset_root)
    ds = AlphaGymDataset.load(dataset_root)
    if not ds.episodes:
        raise RuntimeError(f"empty dataset at {dataset_root}")

    if out_path is None:
        out_path = Path("checkpoints") / f"bc_{dataset_root.name}.pt"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = out_path.with_suffix(".last.pt")

    # ── Seeding ────────────────────────────────────────────────────────
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    # ── Episode-level split (no intra-trajectory leakage) ─────────────
    n_eps = len(ds.episodes)
    n_val = max(1, round(val_fraction * n_eps)) if (n_eps >= 2 and val_fraction > 0) else 0
    ep_perm = torch.randperm(n_eps, generator=gen).tolist()
    val_eps, train_eps = ep_perm[:n_val], ep_perm[n_val:]

    qpos_tr, act_tr = _stack_split(ds.episodes, train_eps)
    in_dim, out_dim = qpos_tr.shape[1], act_tr.shape[1]

    # ── Normalization ─────────────────────────────────────────────────
    norm = _norm_constants(ds, qpos_tr, act_tr)
    norm["eps"] = NORM_EPS
    q_mean = np.asarray(norm["qpos_mean"], dtype=np.float32)
    q_std = np.asarray(norm["qpos_std"], dtype=np.float32) + NORM_EPS
    a_mean = np.asarray(norm["action_mean"], dtype=np.float32)
    a_std = np.asarray(norm["action_std"], dtype=np.float32) + NORM_EPS

    def _prep(qpos: np.ndarray, act: np.ndarray):
        x = torch.from_numpy((qpos - q_mean) / q_std)
        y = torch.from_numpy((act - a_mean) / a_std)
        return x, y

    x_tr, y_tr = _prep(qpos_tr, act_tr)
    if n_val:
        x_val, y_val = _prep(*_stack_split(ds.episodes, val_eps))

    # ── Model / optimizer (+ optional resume) ─────────────────────────
    model = build_mlp(in_dim, out_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start_epoch = 0
    if resume and last_path.exists():
        blob = torch.load(str(last_path), map_location="cpu", weights_only=False)
        model.load_state_dict(blob["state_dict"])
        opt.load_state_dict(blob["optimizer_state"])
        start_epoch = int(blob.get("epoch", 0))
        if "torch_rng_state" in blob:
            torch.set_rng_state(blob["torch_rng_state"])
        print(f"[bc] resumed from {last_path} at epoch {start_epoch}")

    def _checkpoint(best_val: float, best_epoch: int) -> Dict[str, Any]:
        return {
            "format_version": CKPT_FORMAT_VERSION,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "in_dim": in_dim,
            "out_dim": out_dim,
            "hidden": 256,
            "norm": dict(norm),
            "train_meta": {
                "dataset_root": str(dataset_root),
                "dataset_codebase_version": ds.meta.get("codebase_version", CODEBASE_VERSION),
                "epochs": epochs,
                "seed": seed,
                "val_fraction": val_fraction,
                "n_train_episodes": len(train_eps),
                "n_val_episodes": len(val_eps),
                "best_val_mse": best_val,
                "epoch_of_best": best_epoch,
            },
        }

    # ── Training loop ─────────────────────────────────────────────────
    n = x_tr.shape[0]
    best_val = float("inf")
    best_epoch = -1
    for epoch in range(start_epoch, epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            pred = model(xb)
            loss = ((pred - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * idx.numel()
        train_mse = total_loss / max(1, n)

        if n_val:
            model.eval()
            with torch.no_grad():
                val_mse = float(((model(x_val.to(device)) - y_val.to(device)) ** 2).mean())
        else:
            val_mse = train_mse
        print(f"[bc] epoch {epoch + 1}/{epochs} train_mse={train_mse:.6f} val_mse={val_mse:.6f}")

        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            torch.save(_checkpoint(best_val, best_epoch), out_path)

        torch.save(
            {
                **_checkpoint(best_val, best_epoch),
                "optimizer_state": opt.state_dict(),
                "epoch": epoch + 1,
                "torch_rng_state": torch.get_rng_state(),
            },
            last_path,
        )

    print(f"[bc] best val_mse={best_val:.6f} (epoch {best_epoch + 1}); checkpoint: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="BC training reference.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=None,
                        help="default: checkpoints/bc_<dataset-name>.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true",
                        help="continue from <out>.last.pt if present")
    args = parser.parse_args()
    train(
        args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        val_fraction=args.val_fraction,
        out_path=args.out,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
