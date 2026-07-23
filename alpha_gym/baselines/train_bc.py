"""Behaviour cloning reference (≤200 LoC).

Trains a tiny MLP to imitate qpos→action mappings from a `AlphaGymDataset`.
This is intentionally minimal so the eval matrix and dataset I/O can be
exercised without dragging in heavy SOTA-policy code; replace with a
diffusion-policy / ACT / OpenVLA when needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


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


def train(
    dataset_root: Path,
    *,
    epochs: int = 1,
    batch_size: int = 256,
    lr: float = 3e-4,
    out_path: Path = Path("/tmp/alpha_gym_bc.pt"),
    device: str = "cpu",
) -> Path:
    torch, _ = _import_torch()
    from alpha_gym.baselines.dataset_io import AlphaGymDataset

    ds = AlphaGymDataset.load(dataset_root)
    if not ds.episodes:
        raise RuntimeError(f"empty dataset at {dataset_root}")
    qpos = np.concatenate([ep.qpos for ep in ds.episodes], axis=0).astype(np.float32)
    actions = np.concatenate([ep.action for ep in ds.episodes], axis=0).astype(np.float32)
    in_dim = qpos.shape[1]
    out_dim = actions.shape[1]

    qpos_t = torch.from_numpy(qpos).to(device)
    actions_t = torch.from_numpy(actions).to(device)
    n = qpos_t.shape[0]

    model = build_mlp(in_dim, out_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            pred = model(qpos_t[idx])
            loss = ((pred - actions_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * idx.numel()
        avg = total_loss / max(1, n)
        print(f"[bc] epoch {epoch + 1}/{epochs} mse={avg:.6f}")

    torch.save({"state_dict": model.state_dict(), "in_dim": in_dim, "out_dim": out_dim}, out_path)
    print(f"[bc] saved checkpoint to {out_path}")
    return Path(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="BC training reference.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("/tmp/alpha_gym_bc.pt"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train(args.dataset, epochs=args.epochs, out_path=args.out, device=args.device)


if __name__ == "__main__":
    main()
