"""Compatibility import for the playground factories moved to alpha_gym.playground.presets."""

from alpha_gym.playground import presets as _implementation

Proprioception = _implementation.Proprioception
presets = _implementation.presets


def __getattr__(name: str):
    """Keep previous private adapter and factory imports working."""
    return getattr(_implementation, name)
