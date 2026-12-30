"""Compose registered training scenes with existing task predicates."""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .bindings import bind_task as bind_predicates

# Separate the placement sites from the open drawer's swept volume.
CLEAR_DRAWER = {
    "plate": [0.085, 0.15, 0.105, 0.17],
    "akita_black_bowl": [-0.13, 0.13, -0.11, 0.15],
    "cream_cheese": [0.18, -0.08, 0.20, -0.06],
}


def _placement_regions(text, bounds):
    for region, xy in bounds.items():
        prefix = rf"(\({re.escape(region)}_region\s*\(:target main_table\)\s*\(:ranges\s*\(\s*\()"
        text, count = re.subn(prefix + r"[-+0-9.eE\s]+(?=\))", lambda m: m[1] + " ".join(map(str, xy)), text)
        if count != 1:
            raise ValueError(f"Missing or ambiguous placement region for {region}")
    return text


class _TrainingLayout:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        case = self.env.case
        if (
            case.env_id != "libero_classic"
            or case.protocol_id
            or case.instance is not None
            or case.options.get("init_mode") != "seeded"
        ):
            raise ValueError("Custom placement requires a seeded Classic training case")
        backend = self.env._backend
        source = backend.bddl
        raw = Path(source).read_bytes()
        if sha256(raw).hexdigest() != backend.identity["bddl_sha256"]:
            raise ValueError("Source task has changed")
        layout = self.env.task["layout"]
        data = _placement_regions(raw.decode(), layout["regions"]).encode()
        # The native constructor consumes BDDL during reset. Restore the original
        # source even if native scene generation fails.
        with TemporaryDirectory(prefix="alpha-training-") as tmp:
            target = Path(tmp) / Path(source).name
            target.write_bytes(data)
            backend.bddl = target
            try:
                obs, info = self.env.reset(**kwargs)
            finally:
                backend.bddl = source
        scene = dict(template=layout["version"], bddl_sha256=sha256(data).hexdigest())
        return obs, {**info, "identity": {**info["identity"], "training_scene": scene}}


def bind_task(env, row, *, sensor_profile=None):
    if "pair_id" in row or str(row["id"]).startswith("pair-"):
        from .paired_scenes import PairedScene

        return PairedScene(env, row)
    bound = bind_predicates(env, row, sensor_profile=sensor_profile)
    if bound is not env and "layout" in bound.task:
        return _TrainingLayout(bound)
    return bound
