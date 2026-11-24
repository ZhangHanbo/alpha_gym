"""Build the original OmniGibson configuration for the frozen room selection."""

from __future__ import annotations


def rooms_scene_config(scene_model: str, room_instances: list[str], scene_file: str | None = None) -> dict:
    if (
        not isinstance(room_instances, list)
        or not room_instances
        or any(not isinstance(room, str) or not room for room in room_instances)
        or len(room_instances) != len(set(room_instances))
    ):
        raise ValueError("Room selection requires distinct room instance names")
    config = {
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": scene_model,
            "load_room_instances": list(room_instances),
            "include_robots": False,
        },
        "robots": [],
    }
    if scene_file is not None:
        config["scene"]["scene_file"] = scene_file
    return config
