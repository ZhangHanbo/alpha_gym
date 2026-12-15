"""Compatibility alias for alpha_gym.benchmarks.libero_assets."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alpha_gym.benchmarks.libero_assets")
