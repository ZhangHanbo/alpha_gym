"""Shared environment semantics for RemoteSim adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._contract import Info, StepRejectedError

if TYPE_CHECKING:
    from alpha_gym.remote import Client, RemoteError


def propagate_step_error(error: RemoteError) -> None:
    if error.write_rejected:
        raise StepRejectedError(str(error), reset_required=error.code == "FAILED_PRECONDITION") from error


def reset_provenance(client: Client) -> Info:
    descriptor = client.descriptor
    info = {
        key: descriptor[key]
        for key in (
            "backend",
            "horizon",
            "control_dt",
            "physics_dt",
            "revision",
            "checksums_sha256",
            "task_catalog_sha256",
        )
        if key in descriptor
    }
    info["remote_reusable"] = descriptor.get("capabilities", {}).get("close_releases_episode") is True
    if boot_id := getattr(client, "boot_id", None):
        info["boot_id"] = boot_id
    if seconds := descriptor.get("episode_lease_seconds"):
        info["remote_lease_seconds"] = seconds
    return info
