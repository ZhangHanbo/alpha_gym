"""Source-only command line utilities.

Keep the historical tools.replay_* imports and python -m entry points working.
Loading modules under this package also lets a source checkout serve recordings
without importing Alpha Gym or its scientific dependencies on the host.
"""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[1] / "alpha_gym" / "dashboard"))
# The local playback server also needs the two stdlib-only take readers.
__path__.append(str(Path(__file__).resolve().parents[1] / "alpha_gym" / "recording"))
