"""Offline recording index, timeline and exports. No simulator dependencies."""

import os

from .replay_take import (
    TAKE_ID,
    TakeInProgress,
    _directory,
    _frames,
    _header,
    _manifest,
    _rows,
    _step_index,
    _take_directory,
    export_take,
    load_take_step,
)

__all__ = ["TakeInProgress", "export_take", "list_takes", "load_take_step", "playback_take"]


def list_takes(root, *, active_ids=()):
    """List saved and interrupted takes without loading large per-step states."""
    result = []
    try:
        with _directory(root) as parent, os.scandir(parent) as children:
            for child in children:
                if TAKE_ID.fullmatch(child.name) is None or not child.is_dir(follow_symlinks=False):
                    continue
                try:
                    with _directory(child.name, parent=parent) as directory:
                        manifest = _manifest(directory, child.name)
                        if manifest["state"] == "recording":
                            timeline, finish = _step_index(_rows(directory, "steps.jsonl"))
                            manifest = _header(
                                manifest, timeline=timeline, finish=finish, active_ids=active_ids
                            )
                except (OSError, ValueError, KeyError):
                    continue
                result.append(
                    {key: value for key, value in manifest.items() if key not in {"initial", "actionSpec"}}
                )
    except FileNotFoundError:
        return []
    return sorted(result, key=lambda take: take["createdAt"], reverse=True)


def _source_markers(directory, manifest, timeline):
    """Return only controller changes, never unconfirmed commands or simulator state."""
    if not manifest["steps"]:
        return []
    sources = manifest.get("summary", {}).get("sources", [])
    if len(sources) == 1:
        return [{"step": 1, "source": sources[0]}]
    if timeline is None:
        try:
            timeline, _ = _step_index(_rows(directory, "steps.jsonl"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # Saved camera playback works even with a missing or damaged action journal.
            return []
    changes: list[dict] = []
    for row in timeline:
        if row["status"] not in {"committed", "blocked"}:
            continue
        if not changes or row["source"] != changes[-1]["source"]:
            changes.append({"step": row["step"], "source": row["source"]})
    return changes


def playback_take(root, take_id, *, active_ids=()):
    """Read saved camera frames and compact source markers without opening a runtime."""
    with _take_directory(root, take_id) as directory:
        manifest = _manifest(directory, take_id)
        timeline = None
        if manifest["state"] == "recording":
            timeline, finish = _step_index(_rows(directory, "steps.jsonl"))
            manifest = _header(manifest, timeline=timeline, finish=finish, active_ids=active_ids)
        return {
            **{key: manifest[key] for key in ("id", "identity", "state", "createdAt", "steps")},
            "frames": _frames(directory, take_id),
            "markers": _source_markers(directory, manifest, timeline),
            "trajectoryPath": f"interactive/{take_id}/steps.jsonl",
        }
