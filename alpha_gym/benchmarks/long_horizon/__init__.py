"""Long-horizon manipulation tasks (4+ subtasks, language-conditioned).

Wraps upstream long-horizon benchmarks: LIBERO-100, RoboCasa-365, plus
deferred submodule-driven tasks (CALVIN, FurnitureBench, GemBench).
"""

from alpha_gym.benchmarks.long_horizon import (  # noqa: F401
    libero_100,
    robocasa_kitchen_full,
)
