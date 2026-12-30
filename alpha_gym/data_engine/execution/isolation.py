"""Bound native resources to a fresh interpreter and keep failed invocations diagnosable."""

from __future__ import annotations

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from uuid import uuid4

from alpha_gym.simulations.pool.threads import configure_worker

from ..util import digest, read

TRANSIENT = frozenset(
    {
        "BrokenPipeError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "EOFError",
        "TimeoutError",
        "StepUncertainError",
        "BrokenProcessPool",
        "ChildProcessError",
    }
)


def separate_process(env_id):
    # RoboCasa rebuilds its scene during hard reset. The native GL resources
    # cannot reliably be finalized by another Python thread or a later scene.
    return env_id == "robocasa365"


def synchronous_writes(env_id):
    return sys.platform == "darwin" and separate_process(env_id)


def isolated(function, *args, **kwargs):
    """Do not fork a process with an active renderer or a live policy pipe."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=mp.get_context("spawn"), initializer=configure_worker
    ) as pool:
        return pool.submit(function, *args, **kwargs).result()


def quarantine(folder):
    """Retain interrupted work outside the numbered trial namespace."""
    target = folder.parent.parent.parent / "interruptions" / folder.parent.name
    target.mkdir(parents=True, exist_ok=True)
    folder.rename(target / f"{folder.name}-{uuid4().hex}")


def _recorded(row, path, options):
    """Reuse only a sealed episode with the original case, program and observation contract."""
    from ..datasets.verify import verify

    if (path / "result.json").is_file():
        result = read(path / "result.json")
        metadata = read(path / "metadata.json")
        frozen = options.get("frozen")
        providers = {k: v["sha256"] for k, v in (options.get("models") or {}).items()}
        if (
            result["phase"] != options["phase"]
            or result["profile"] != options["profile"]
            or result["public_only"] != (frozen is not None)
            or metadata["row"] != row
            or metadata["toolset"] != options.get("toolset", "skills")
            or read(path / "public/tools.json")["providers"] != providers
            or (frozen is not None and result["program"] != digest(frozen))
            or (options.get("expected_reset") and options["expected_reset"] != result["reset"])
        ):
            raise ValueError("Screening evidence changed")
        if result.get("status") == "uncertain_step" and (path / "private/uncertain.json").is_file():
            return None
        return verify(path)
    if (path / "failure.json").is_file():
        failure = read(path / "failure.json")
        if (
            failure["case"] != row["id"]
            or failure["phase"] != options["phase"]
            or failure["profile"] != options["profile"]
        ):
            raise ValueError("Failure belongs to a different screening trial")
        if failure["error_type"] not in TRANSIENT:
            return failure
    return None


def screen(row, path: Path, *, pool=None, **options):
    """Resume a screening trial. Policy failures count. Retry only infrastructure faults."""
    from .host import attempt

    if path.is_symlink():
        raise ValueError("Indirect trial folder")
    for retry in range(3):
        if path.exists():
            known = _recorded(row, path, options)
            if known is not None:
                return known
            quarantine(path)
        try:
            if separate_process(row["case"]["env_id"]):
                result = isolated(attempt, row, path, **options)
            else:
                result = attempt(row, path, pool=pool, **options)
        except BrokenProcessPool:
            if retry == 2:
                raise
            continue
        if result.get("error_type") not in TRANSIENT and result.get("status") != "uncertain_step":
            return result
    return result
