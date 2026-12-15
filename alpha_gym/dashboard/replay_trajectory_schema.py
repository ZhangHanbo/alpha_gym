"""Read the shared trajectory tool description on a stdlib-only dashboard."""

import json
from pathlib import Path

_SCHEMA = Path(__file__).resolve().parents[1] / "control" / "trajectory.json"
TRAJECTORY_SCHEMA = json.loads(_SCHEMA.read_text(encoding="utf-8"))
