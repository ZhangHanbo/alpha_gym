"""Host-side admission. Raw and privileged directories must never be mounted by the learner."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from ..datasets.export import _screen
from ..datasets.verify import quality
from ..evaluation.readiness import require_ready
from ..evaluation.report import discover
from ..planning.backtracking import validate_frozen
from ..recording.trace import SCHEMA
from ..util import digest, read, write
from .archive import pack
from .dataset import DATASET, Dataset, file_hash


def _eligible(folder, row, result):
    meta = read(folder / "metadata.json")
    if (
        meta["schema"] != SCHEMA
        or meta["producer"] != "agent"
        or row["role"] != "production"
        or result["phase"] != "collection"
        or not result.get("freeze_digest")
        or not result.get("public_only")
        or not result["qualified"]
        or not result["steps"]
        or not result["success"]
    ):
        return False
    if not quality(folder):
        return False
    lock = folder / "private/frozen.json"
    if row.get("pair_id"):
        from ..planning.paired import check_lock
        from ..tasks import generate_pairs

        check_lock(read(lock), generate_pairs(), row["task_ref"], result["profile"], meta["arm"])
    else:
        index = row.get("task_ref") or int(row["id"].split("-")[0])
        frozen = validate_frozen(read(lock), index, result["profile"], result["freeze_digest"])
        if frozen["toolset"] != meta["toolset"]:
            raise ValueError("Toolset differs from the frozen program")
    return True


def export_dataset(
    roots, output, *, profile="robot_rgbd", publish=False, teachers=(), evidence=(), block=16, snapshots=None
):
    """Verify all supplied attempts, then atomically expose successful, unique production data."""
    target = Path(output).absolute()
    if target.exists():
        raise FileExistsError(target)
    folders = discover(roots)
    if not folders or any(target.resolve().is_relative_to(f.resolve()) for f in folders):
        raise ValueError("Missing raw episodes or unsafe export destination")
    if publish:
        require_ready(folders, teacher_roots=teachers, evidence=discover(evidence))
    candidates = _screen(folders, profile, diagnostic=False, preference=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".rua-", dir=target.parent))
    entries: list[dict] = []
    identities = set()
    try:
        for folder, row, result in candidates:
            if not _eligible(folder, row, result):
                continue
            identity = (result["reset"], row["parent_task"])
            if identity in identities:
                raise ValueError("Same physical scene assigned twice")
            identities.add(identity)
            path = staging / f"episode-{len(entries):09d}.rua"
            hint = snapshots.get(folder) if snapshots else None
            info = pack(folder / "public", path, profile, block=block, snapshot=hint)
            entries.append(dict(file=path.name, sha256=file_hash(path), **info))
        if not entries:
            raise ValueError("No successful qualified production trajectories")
        manifest = dict(schema=DATASET, profile=profile, published=bool(publish), episodes=entries)
        write(staging / "manifest.json", dict(**manifest, sha256=digest(manifest)))
        report = Dataset(staging).verify()
        if target.exists():
            raise FileExistsError(target)
        os.rename(staging, target)
        return dict(report, attempts=len(candidates), excluded=len(candidates) - len(entries))
    finally:
        if staging.exists():
            shutil.rmtree(staging)
