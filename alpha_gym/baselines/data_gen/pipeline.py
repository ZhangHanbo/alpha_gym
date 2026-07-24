"""High-level data-collection entry point.

Wired through ``tools/data_gen/collect.py`` and importable as
``alpha_gym.baselines.data_gen.collect``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    language_instruction: str | None = None,
    policy: Callable[[dict[str, Any]], np.ndarray] | None = None,
    teleop_driver: Any | None = None,
    upstream_path: str | Path | None = None,
    adapter_name: str | None = None,
    accept_failed: bool = False,
    fps: int = 30,
    seeds: list | None = None,
    backend: str | None = None,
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

    backend_factory = None
    if backend is not None:
        from alpha_gym.benchmarks._spec import make_backend

        backend_factory = lambda: make_backend(spec, backend=backend)  # noqa: E731

    if method == "scripted":
        if policy is None:
            from alpha_gym.simulations.obs_utils import zero_policy_for

            policy = zero_policy_for(spec)
        gen: Generator = ScriptedGenerator(spec=spec, policy=policy,
                                           backend_factory=backend_factory)
    elif method == "teleop":
        if teleop_driver is None:
            raise ValueError("method='teleop' requires `teleop_driver`")
        gen = TeleopGenerator(spec=spec, driver=teleop_driver,
                              backend_factory=backend_factory)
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


__all__ = ["collect"]
