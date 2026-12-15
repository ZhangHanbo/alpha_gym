"""Native trajectory budgets and the published model tool schema."""

import json
from importlib.resources import files

TRAJECTORY_SCHEMA = json.loads(files(__package__).joinpath("trajectory.json").read_text(encoding="utf-8"))
_WAYPOINTS = TRAJECTORY_SCHEMA["properties"]["waypoints"]
MAX_WAYPOINTS = _WAYPOINTS["maxItems"]
MAX_WAYPOINT_TICKS = _WAYPOINTS["items"]["properties"]["ticks"]["maximum"]
FRANKA_TRAJECTORY_TICKS = 1500
AUTOLIFE_TRAJECTORY_TICKS = 240
