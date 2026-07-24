"""Unified scene descriptions + per-simulator interpreters.

- `spec` — the SceneSpec schema (YAML), quaternion conventions, seeded
  spawn sampling.
- `library/` — the owned scene YAMLs backing the benchmark tasks.
- `interpreters/` — per-simulator loaders (ManiSkill / PyBullet / Isaac Lab)
  that build a SceneSpec into a live scene and return named handles.
- `projection` — sim-agnostic evaluation of a spec's task bindings through
  the middleware state API.
- `support` — capability gate (`assert_supported`) that verifies a robot /
  scene is loadable on a backend and raises `UnsupportedRobotError` with
  concrete suggestions otherwise.
"""

from alpha_gym.scenes.spec import (
    EntitySpec,
    ProjectionBinding,
    RobotSpec,
    SceneCameraSpec,
    SceneSpec,
    SpawnSpec,
    SuccessBinding,
    TaskBinding,
    WorkspaceSpec,
    list_library_scenes,
    sample_spawns,
)

__all__ = [
    "EntitySpec",
    "ProjectionBinding",
    "RobotSpec",
    "SceneCameraSpec",
    "SceneSpec",
    "SpawnSpec",
    "SuccessBinding",
    "TaskBinding",
    "WorkspaceSpec",
    "list_library_scenes",
    "sample_spawns",
]
