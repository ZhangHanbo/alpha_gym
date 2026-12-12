#!/usr/bin/env python3
"""Compatibility wrapper for the package-owned dual-Franka video runner."""

from alpha_gym.benchmarks.franka_dual_pnp.acceptance_video import main

if __name__ == "__main__":
    raise SystemExit(main())
