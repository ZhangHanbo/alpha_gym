"""Check both pinned LIBERO corpora without importing two incompatible simulators."""

from __future__ import annotations

import io
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from alpha_gym.benchmarks.libero_pro.adapter import _InitStateUnpickler
from alpha_gym.catalog import rows

from ..privileged.libero import _matches, _sim
from ..privileged.state import audit


def _latin1(value, encoding):
    if encoding != "latin1" or type(value) is not str:
        raise ValueError("Unsupported protocol-2 byte encoding")
    return value.encode(encoding)


class _PinnedStates(_InitStateUnpickler):
    """Classic Torch archives use protocol 2, Pro archives use protocol 4."""

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):
            return _latin1
        return super().find_class(module, name)


@lru_cache(maxsize=2)
def _peer_tables(edition, root):
    expected = {task["states_sha256"]: task["instances"] for task in rows(edition)}
    folder = Path(root).expanduser() / "libero" / "libero" / "init_files"
    results = []
    for path in sorted(folder.glob("*/*.init")) + sorted(folder.glob("*/*.pruned_init")):
        payload = path.read_bytes()
        # Compare the exact bytes before deserializing. Unpinned files are ignored.
        count = expected.pop(sha256(payload).hexdigest(), None)
        if count is None:
            continue
        with ZipFile(io.BytesIO(payload)) as archive:
            (entry,) = [name for name in archive.namelist() if name.endswith("/data.pkl")]
            with archive.open(entry) as stream:
                data = _PinnedStates(stream).load()
        if not isinstance(data, np.ndarray) or data.ndim != 2 or len(data) != count:
            raise ValueError(f"Invalid {edition} archive")
        if data.dtype.kind != "f" or not np.isfinite(data).all():
            raise ValueError(f"Invalid {edition} states")
        results.append(data)
    if expected:
        raise ValueError(f"Missing {len(expected)} pinned {edition} state archives")
    return tuple(results)


def audit_reset(env, obs, world):
    check = audit(env, obs, world)
    if not check["safe"] or not env.case.env_id.startswith("libero"):
        return check
    edition = "libero_pro" if env.case.env_id == "libero_classic" else "libero_classic"
    root = os.environ.get(f"ALPHA_GYM_{edition.upper()}_ROOT")
    check["cross_edition_checked"] = False
    if not root:
        return check
    tables = _peer_tables(edition, root)
    sim = _sim(env)
    joints = np.asarray(sim.model.jnt_qposadr)[np.asarray(sim.model.jnt_type) == 0]
    xy = np.array([env._backend.sampled_initial_qpos[j : j + 2] for j in joints])
    if any(_matches(xy, table) for table in tables):
        check.update(safe=False, reason="protected_peer_layout")
    check["frozen_states_checked"] += sum(map(len, tables))
    check["cross_edition_checked"] = check["frozen_states_checked"] == 14500
    check["scope"] = "libero_classic+libero_pro"
    return check
