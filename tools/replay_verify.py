"""Compatibility entry point for Alpha Gym take verification."""

from alpha_gym.recording.verify import cli, main, verify_take

__all__ = ["main", "verify_take"]

if __name__ == "__main__":
    raise SystemExit(cli())
