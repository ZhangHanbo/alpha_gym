"""Read v1 take archives without extracting files or reopening a simulator."""

import json

from .journal import attempts, read_rows
from .receipts import SCHEMA


def read_manifest(archive):
    files = archive.namelist()
    if files.count("manifest.json") != 1 or files.count("steps.jsonl") != 1:
        raise ValueError("The bundle must contain one take manifest and one step journal.")
    with archive.open("manifest.json") as stream:
        manifest = json.load(stream)
    if manifest.get("schema") != SCHEMA or manifest.get("state") not in {"saved", "partial"}:
        raise ValueError("Choose a saved or recovered Alpha Gym take bundle.")
    if type(manifest.get("steps")) is not int or manifest["steps"] < 0:
        raise ValueError("Invalid confirmed step count.")
    return manifest


def confirmed_steps(archive, manifest):
    """Yield only contiguous intent/result pairs. Never retry an unconfirmed intent."""
    with archive.open("steps.jsonl") as reader:
        rows = read_rows(reader, partial=manifest["state"] == "partial")
        for intent, receipt in attempts(rows, manifest):
            if receipt is not None and receipt["kind"] == "result":
                yield intent, receipt
