"""Policy training/inference layer.

Default dataset format is `RisegymDataset` (LeRobot-shaped); BC reference
trains a tiny MLP. Drop in larger architectures (Diffusion Policy, ACT,
OpenVLA) at the same boundary.
"""

from risegym.policies.dataset_io import Episode, RisegymDataset

__all__ = ["Episode", "RisegymDataset"]
