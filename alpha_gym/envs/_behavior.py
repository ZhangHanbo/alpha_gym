"""Compatibility alias for alpha_gym.benchmarks.behavior_1k.adapter."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alpha_gym.benchmarks.behavior_1k.adapter")
