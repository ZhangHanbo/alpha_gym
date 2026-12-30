"""Read complete production ranges, including rejected attempts, using the sealed raw receipts."""

from __future__ import annotations

import re
from pathlib import Path

from ..tasks.production import production_row
from ..util import digest, read
from .slots import _summary, _verified


def _range(path):
    match = re.fullmatch(r"(\d{9})-(\d{9})-([1-9]\d*)(?:\.resume)?\.json", path.name)
    if not match:
        raise ValueError("Use the original production report filename")
    start, last, stride = map(int, match.groups())
    if last < start or (last - start) % stride:
        raise ValueError("Invalid production range")
    return range(start, last + 1, stride)


def verified_report(report_path, task=None):
    """Recompute outcomes instead of accepting summaries supplied by a caller."""
    path = Path(report_path).resolve(strict=True)
    indices = _range(path)
    root = path.parent.parent
    report = read(path)
    saved = read(root / "run.json")
    spec = saved["spec"]
    if (
        path.parent.name != "reports"
        or digest(spec) != saved["sha256"]
        or report["run"] != saved["sha256"]
        or task is not None
        and spec["task"] != task
        or report["task"] != spec["task"]
        or report["profile"] != spec["profile"]
        or len(indices) != len(report["items"])
        or report["metrics"]["total"] != len(indices)
    ):
        raise ValueError("Unmatched run or incomplete report")
    run = dict(**spec, identity=saved["sha256"], root=root)
    for index, original in zip(indices, report["items"], strict=True):
        folder = root / "slots" / f"{index:09d}"
        row = production_row(spec["task"], index)
        completed = _verified(folder, run, row)
        item = _summary(folder, completed)
        if item != {k: v for k, v in original.items() if k != "resumed"}:
            raise ValueError("Slot differs from report")
        yield run, folder, row, item
