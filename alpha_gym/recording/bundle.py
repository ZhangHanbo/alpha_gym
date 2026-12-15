"""Read v1 take archives without extracting files or reopening a simulator."""

import json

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
    pending = None
    confirmed = 0
    closed = False
    with archive.open("steps.jsonl") as reader:
        for raw in reader:
            if not raw.endswith(b"\n"):
                if manifest["state"] != "partial":
                    raise ValueError("Incomplete row in a saved take.")
                break
            row = json.loads(raw)
            kind = row["kind"]
            if kind in {"reset", "trajectory"}:
                continue
            if kind == "finish":
                closed = True
                continue
            if closed:
                raise ValueError("Unexpected action after the end of the take.")
            if kind == "intent":
                if pending is not None or row["step"] != confirmed + 1:
                    raise ValueError("The take has overlapping or non-contiguous step intents.")
                pending = row
                continue
            if pending is None or row["step"] != pending["step"]:
                raise ValueError("A step receipt does not match the take's intent.")
            if kind == "result":
                confirmed += 1
                if confirmed > manifest["steps"]:
                    raise ValueError("More confirmed steps than the manifest declares.")
                yield pending, row
            elif kind == "uncertain":
                if manifest["state"] != "partial":
                    raise ValueError("A saved take contains an uncertain step.")
                closed = True
            elif kind != "rejected":
                raise ValueError(f"Unrecognized step receipt {kind!r}.")
            pending = None
    if pending and manifest["state"] != "partial":
        raise ValueError("A saved take contains an unfinished step.")
    if confirmed != manifest["steps"]:
        raise ValueError("The take manifest does not match the confirmed step count.")
