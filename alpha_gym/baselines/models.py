"""Reference policy constructors shared by training and evaluation."""


def build_mlp(in_dim: int, out_dim: int, hidden: int = 256):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_dim),
    )
