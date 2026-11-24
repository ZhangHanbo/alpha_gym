"""Read-only resolution of frozen tasks; importing this module never starts Kit."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from .archive import contained, read_json, resolve_robot_asset, sha256, validate_identifier, verify_archive
from .config import PathConfig, data_path
from .evaluation.goal_check import validate_final_goal_check
from .task_types import TaskSpec, TaskType


@dataclass(frozen=True)
class ArchivedTask:
    paths: PathConfig
    archive_root: Path
    task_file: Path
    spec: TaskSpec
    metadata: dict
    template: dict
    initial_scene: dict
    goal_scene: dict
    robot_state: dict
    robot_config: dict
    robot_asset: Path
    file_hashes: dict[str, str]
    robot_height_offset_m: float = 0.0
    robot_height_config_file: Path | None = None

    @property
    def effective_robot_config(self):
        """Import the robot at the same corrected height used by snapshot restore."""
        config = copy.deepcopy(self.robot_config)
        if self.robot_height_offset_m:
            config["ground_clearance_m"] += self.robot_height_offset_m
        return config

    @property
    def effective_robot_state(self):
        """Translate both world-frame roots, preserving all joint and drive state."""
        state = copy.deepcopy(self.robot_state)
        if self.robot_height_offset_m:
            for key in ("asset_root_pose", "articulation_root_world_pose"):
                state[key]["position_world_m"][2] += self.robot_height_offset_m
            # The archived overlap report describes the original height only.
            state.pop("scene_overlap_check", None)
        return state

    def robot_height_adjustment(self):
        if not self.robot_height_offset_m:
            return None
        return {
            "position_z_offset_m": self.robot_height_offset_m,
            "source_config": str(self.robot_height_config_file),
            "source_sha256": self.file_hashes[str(self.robot_height_config_file)],
            "original_asset_root_z_m": self.robot_state["asset_root_pose"]["position_world_m"][2],
            "effective_asset_root_z_m": self.effective_robot_state["asset_root_pose"]["position_world_m"][2],
            "frozen_robot_state_modified": False,
        }

    def assert_files_unchanged(self):
        for name, digest in self.file_hashes.items():
            if sha256(Path(name)) != digest:
                raise ValueError(f"Frozen runtime input changed: {name}")
        for recorded, path in (
            (self.metadata, self.task_file),
            (self.initial_scene, self.spec.initial_state_path),
            (self.goal_scene, self.spec.goal_state_path),
            (self.robot_state, self.task_file.parent / self.metadata["robot_initial_state"]),
        ):
            if recorded != read_json(path):
                raise ValueError("Resolved task data was mutated in memory; reload the frozen task")

    def summary(self):
        result = {
            "task_group_id": self.spec.task_group_id,
            "task_type": self.spec.task_type.value,
            "template_id": self.metadata["template_id"],
            "scene_model": self.spec.scene_model,
            "room_instances": list(self.spec.room_instances),
            "task_file": str(self.task_file),
            "initial_scene": str(self.spec.initial_state_path),
            "goal_scene": str(self.spec.goal_state_path),
            "target_objects": self.metadata["target_objects"],
            "auxiliary_movable_objects": self.metadata["auxiliary_movable_objects"],
            "robot_dof_count": len(self.robot_state["dof_names"]),
            "robot_asset": str(self.robot_asset),
            "data_status": self.metadata["data_status"],
            "evaluation_ready": self.metadata["evaluation_ready"],
            "feasibility_certified": self.metadata.get("feasibility_certified", False),
        }
        if self.robot_height_offset_m:
            result["robot_height_adjustment"] = self.robot_height_adjustment()
        return result


def read_robot_height_offsets():
    """Read the original scene-specific height correction shipped with the port."""
    import yaml

    source = data_path("robot_height_offsets.yaml")
    contents = source.read_bytes()
    try:
        data = yaml.safe_load(contents)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid runtime robot height YAML: {source}") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "templates"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["templates"], dict)
    ):
        raise ValueError("Robot height config requires schema_version: 1 and a templates mapping")
    offsets = {}
    for template_id, spec in data["templates"].items():
        validate_identifier(template_id, "height-adjustment template ID")
        if not isinstance(spec, dict) or set(spec) != {"position_z_offset_m"}:
            raise ValueError("Robot height adjustment only supports position_z_offset_m")
        value = spec["position_z_offset_m"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Robot height offset must be a finite number in meters")
        offsets[template_id] = float(value)
    return offsets, source, hashlib.sha256(contents).hexdigest()


class ArchivedTaskCatalog:
    """Verify an archive once, then resolve selections with per-input checksums."""

    def __init__(self, paths: PathConfig, *, version="v1", verify_all=True):
        validate_identifier(version, "dataset version")
        self.paths = paths
        self.root = paths.paths["archive_root"].resolve()
        if verify_all:
            verify_archive(self.root)
        manifest_path, checksums_path = self.root / "manifest.json", self.root / "checksums.json"
        self.index_hashes = {str(path): sha256(path) for path in (manifest_path, checksums_path)}
        self.manifest = read_json(manifest_path)
        if self.manifest["dataset_version"] != version:
            raise ValueError(f"Expected MobilePush archive version {version}")
        self.checksums = read_json(checksums_path)["files"]
        groups = self.manifest["task_groups"]
        if set(groups) != {task_type.value for task_type in TaskType}:
            raise ValueError("MobilePush archive requires same_room and cross_room groups")
        if self.manifest["task_group_counts"] != {kind: len(entries) for kind, entries in groups.items()}:
            raise ValueError("Manifest counts do not match entries")
        self.entries = [
            entry for kind, entries in groups.items() for entry in entries if entry["task_type"] == kind
        ]
        ids = {entry["task_group_id"] for entry in self.entries}
        if len(ids) != sum(map(len, groups.values())):
            raise ValueError("Task classification is inconsistent or IDs are duplicated")
        self.robot_height_offsets, self.robot_height_config_file, height_hash = read_robot_height_offsets()
        self.index_hashes[str(self.robot_height_config_file)] = height_hash
        self.assert_index_unchanged()

    def assert_index_unchanged(self):
        if any(sha256(Path(name)) != digest for name, digest in self.index_hashes.items()):
            raise ValueError("Frozen task index changed after selection; reload the catalog")

    def match(self, selector):
        matches = [entry for entry in self.entries if entry["task_group_id"] == str(selector)]
        if not matches:
            selected = Path(selector).expanduser()
            selected = (self.root / selected).resolve()
            matches = [entry for entry in self.entries if contained(self.root, entry["task"]) == selected]
        if len(matches) != 1:
            raise ValueError("Choose same_room/cross_room, a manifest task ID, or a listed task.json path")
        return matches[0]

    def select(self, selectors):
        """Expand categories; preserve first occurrence and deduplicate task IDs."""
        self.assert_index_unchanged()
        if isinstance(selectors, (str, Path)):
            selectors = [selectors]
        if not selectors:
            raise ValueError("Choose at least one task or category")
        selected = {}
        for selector in selectors:
            if str(selector) in {"same_room", "cross_room"}:
                entries = self.manifest["task_groups"][str(selector)]
                if not entries:
                    raise ValueError(f"No archived tasks in category: {selector}")
            else:
                entries = [self.match(selector)]
            for entry in entries:
                selected.setdefault(entry["task_group_id"], entry)
        return list(selected.values())

    def load(self, selector, *, require_evaluation_ready=False):
        self.assert_index_unchanged()
        return _resolve_archived_task(
            self, self.match(selector), require_evaluation_ready=require_evaluation_ready
        )


def load_archived_task(
    paths: PathConfig, selector: str | Path, *, version="v1", require_evaluation_ready=False
) -> ArchivedTask:
    return ArchivedTaskCatalog(paths, version=version).load(
        selector, require_evaluation_ready=require_evaluation_ready
    )


def load_archived_tasks(paths: PathConfig, selectors, *, version="v1", require_evaluation_ready=False):
    catalog = ArchivedTaskCatalog(paths, version=version)
    return [
        catalog.load(entry["task_group_id"], require_evaluation_ready=require_evaluation_ready)
        for entry in catalog.select(selectors)
    ]


def load_selected_archived_task(paths: PathConfig, selector: str | Path, *, version="v1") -> ArchivedTask:
    """Diagnostic selection with checksums for every selected runtime input.

    Allows checkouts missing unrelated binary previews. This is not full archive
    verification or formal evaluation; the default catalog retains both checks.
    """
    return ArchivedTaskCatalog(paths, version=version, verify_all=False).load(selector)


def _resolve_archived_task(catalog, entry, *, require_evaluation_ready=False):
    import yaml

    root, paths, manifest = catalog.root, catalog.paths, catalog.manifest
    task_file = contained(root, entry["task"])
    task = read_json(task_file)
    if task["task_group_id"] != entry["task_group_id"] or task["task_type"] != entry["task_type"]:
        raise ValueError("Task identity differs from the manifest")
    if task["data_status"] != "data_frozen":
        raise ValueError("MobilePush runtime requires a frozen task")
    validate_final_goal_check(task)
    if require_evaluation_ready and not (manifest["evaluation_ready"] and task["evaluation_ready"]):
        raise ValueError("Task is not evaluation-ready; diagnostic loading is not formal evaluation")
    template_file = contained(root, task["template"], base=task_file.parent)
    initial_file = contained(root, task["initial_scene"], base=task_file.parent)
    goal_file = contained(root, task["goal_scene"], base=task_file.parent)
    robot_file = contained(root, task["robot_initial_state"], base=task_file.parent)
    robot = read_json(robot_file)
    config_file = contained(root, robot["initialization_config"], base=task_file.parent)
    config = yaml.safe_load(config_file.read_text())["initialization"]
    if (
        robot.get("asset_kind") != "original_usd_no_derived_gripper"
        or robot.get("gripper_dofs_preserved") is not True
        or len(robot["dof_names"]) != 36
    ):
        raise ValueError("Runtime requires the original independent-gripper 36-DOF Autolife")
    if (
        config.get("root_prim_path") != robot["root_prim_path"]
        or config.get("physics_steps_after_import") != 0
    ):
        raise ValueError("Robot initialization config differs from the saved original robot")
    asset = resolve_robot_asset(paths, robot["asset_reference"])
    initial, goal = read_json(initial_file), read_json(goal_file)
    if initial["objects_info"] != goal["objects_info"]:
        raise ValueError("Initial and goal object definitions differ")
    if initial["init_info"]["args"].get("load_room_instances") != task["room_instances"]:
        raise ValueError("Furniture snapshot omits part of the declared loaded region")
    spec = TaskSpec(
        task["task_group_id"],
        TaskType(task["task_type"]),
        task["scene_model"],
        tuple(task["room_instances"]),
        tuple(task["goal_checked_objects"]),
        initial_file,
        goal_file,
    )
    required = [
        task_file,
        template_file,
        initial_file,
        goal_file,
        robot_file,
        config_file,
        asset,
        root / "manifest.json",
        root / "checksums.json",
    ]
    hashes = {str(p): sha256(p) for p in required}
    for path in required:
        if path.is_relative_to(root) and path.name not in {"manifest.json", "checksums.json"}:
            name = path.relative_to(root).as_posix()
            if catalog.checksums.get(name) != hashes[str(path)]:
                raise ValueError(f"Selected frozen task input changed: {name}")
    height_source = catalog.robot_height_config_file
    if height_source is not None:
        hashes[str(height_source)] = catalog.index_hashes[str(height_source)]
    catalog.assert_index_unchanged()
    return ArchivedTask(
        paths,
        root,
        task_file,
        spec,
        copy.deepcopy(task),
        read_json(template_file),
        initial,
        goal,
        robot,
        config,
        asset,
        hashes,
        catalog.robot_height_offsets.get(task["template_id"], 0.0),
        height_source,
    )
