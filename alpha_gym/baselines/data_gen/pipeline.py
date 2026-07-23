"""High-level data-collection entry point.

Wired through ``tools/data_gen/collect.py`` and importable as
``alpha_gym.baselines.data_gen.collect``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from alpha_gym.baselines.data_gen.generators import (
    Generator,
    IngestGenerator,
    ScriptedGenerator,
    TeleopGenerator,
)
from alpha_gym.baselines.data_gen.recorder import Recorder
from alpha_gym.baselines.dataset_io import AlphaGymDataset

log = logging.getLogger(__name__)


def collect(
    task_id: str,
    *,
    method: str,
    out: str | Path,
    n_episodes: int = 50,
    language_instruction: Optional[str] = None,
    policy: Optional[Callable[[Dict[str, Any]], np.ndarray]] = None,
    teleop_driver: Optional[Any] = None,
    upstream_path: Optional[str | Path] = None,
    adapter_name: Optional[str] = None,
    accept_failed: bool = False,
    fps: int = 30,
    seeds: Optional[list] = None,
) -> AlphaGymDataset:
    """Collect demonstrations for `task_id` using the named method.

    method ∈ {"scripted", "teleop", "ingest"}. Each requires its own kwargs:

    - scripted: ``policy`` callable
    - teleop:   ``teleop_driver`` instance
    - ingest:   ``upstream_path`` and ``adapter_name``
    """
    from alpha_gym.benchmarks import get as get_spec

    spec = get_spec(task_id)
    out = Path(out)

    if method == "scripted":
        if policy is None:
            policy = _zero_policy_for(spec)
        gen: Generator = ScriptedGenerator(spec=spec, policy=policy)
    elif method == "teleop":
        if teleop_driver is None:
            raise ValueError("method='teleop' requires `teleop_driver`")
        gen = TeleopGenerator(spec=spec, driver=teleop_driver)
    elif method == "ingest":
        if upstream_path is None or adapter_name is None:
            raise ValueError("method='ingest' requires `upstream_path` and `adapter_name`")
        gen = IngestGenerator(spec=spec, upstream_path=Path(upstream_path),
                              adapter_name=adapter_name)
    else:
        raise ValueError(f"unknown method {method!r}")

    rec = Recorder(out_root=out, generator=gen, fps=fps)
    return rec.record(n_episodes=n_episodes, seeds=seeds,
                      language_instruction=language_instruction,
                      accept_failed=accept_failed)


def _zero_policy_for(spec) -> Callable[[Dict[str, Any]], np.ndarray]:
    """Default scripted policy = zero action of correct width."""
    from alpha_gym.simulations.embodiments import get as get_embodiment

    emb = get_embodiment(spec.embodiment_name)
    dim = emb.controller_layout.action_dim if emb.controller_layout else 8

    def _zero(_obs: Dict[str, Any]) -> np.ndarray:
        return np.zeros(dim, dtype=np.float32)

    return _zero


__all__ = ["collect"]
