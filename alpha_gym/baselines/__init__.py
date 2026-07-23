"""Policy training/inference layer.

Default dataset format is `AlphaGymDataset` (LeRobot-shaped); BC reference
trains a tiny MLP. Drop in larger architectures (Diffusion Policy, ACT,
OpenVLA) at the same boundary.
"""

from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset

__all__ = ["Episode", "AlphaGymDataset"]
