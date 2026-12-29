"""Join two published training views and deduplicate interchangeable episodes.

Only the host reads the original run. The resulting index refers exclusively
to public assets, using paths relative to the supplied environment export.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..evaluation.readiness import require_ready
from ..evaluation.report import discover
from ..recording import sha
from ..tasks import generate_pairs
from ..util import digest, encode, read, rows
from .export import records
from .verify import require

VIEWS = ("agent_tool_call", "controller_segment")
ENVIRONMENTS = ("dual_franka", "libero_classic")
SCHEMA = "alpha_gym.paired.index/v1"


def _manifest(directory, view):
    require(not directory.is_symlink() and directory.is_dir(), "Missing published view")
    require(not (directory / "manifest.json").is_symlink(), "Indirect manifest")
    manifest = read(directory / "manifest.json")
    require(
        manifest["schema"] == "alpha_gym.tamp.export/v1"
        and manifest["view"] == view
        and manifest["profile"] == "robot_rgbd"
        and manifest["diagnostic"] is False
        and manifest["published"] is True
        and manifest["roles"] == ["production"],
        "Expected a published paired production view",
    )
    return manifest


def _files(folder):
    files = {}
    for path in folder.rglob("*"):
        require(not path.is_symlink(), "Indirect asset")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = sha(path)
    return files


def _production(base, env, arm, teachers):
    """Re-apply publication gates including failures and all locked evidence."""
    expected = {
        row["id"]: row
        for row in generate_pairs()["records"]
        if row["case"]["env_id"] == env and row["role"] == "production"
    }
    inputs = discover([base / "production" / arm])
    require(len(inputs) == len(expected) == 32, "Incomplete production batch")
    for path in inputs:
        meta = read(path / "metadata.json")
        require(
            meta["arm"] == arm and meta["row"] == expected.pop(path.name, None),
            "Wrong member or experimental arm",
        )
    evidence = discover([base / role / arm for role in ("search", "validation")])
    require_ready(inputs, teacher_roots=teachers, evidence=evidence)
    return [path / "public" for path in inputs if read(path / "result.json")["success"]]


def _identity(files, public, labels):
    # Complete actions, controllers, inputs, calls, receipts, image and
    # calibration bytes remain part of identity. Wall clock and the originating
    # program vary across repeat trials and are absent from training targets.
    payload = {k: v for k, v in files.items() if k not in {"program.json", "observations.jsonl"}}
    observations = [
        {k: v for k, v in row.items() if k != "time_ns"} for row in rows(public / "observations.jsonl")
    ]
    return digest(dict(files=payload, observations=observations, labels=labels))


def _match(directory, arm, manifest, sources):
    """Check every referenced asset and every exported label against its trace."""
    count = len(sources)
    labels = {}
    members = {}
    summary = {}
    signatures = {}
    for public in sources:
        files = _files(public)
        fingerprint = digest(files)
        require(fingerprint not in signatures, "Repeated source identity")
        signatures[fingerprint] = public
        labels[public] = {view: list(records(public, view)) for view in VIEWS}
        members[public] = dict(
            arm=arm,
            program_sha256=files["program.json"],
            public_sha256=fingerprint,
            views={},
        )
    for view in VIEWS:
        root = directory / arm / view
        meta = manifest[view]
        require(meta["episodes"] == count > 0, "Missing eligible production episodes")
        names = [f"sample-{i:06d}" for i in range(count)]
        children = list(root.iterdir())
        require(not any(p.is_symlink() for p in children), "Indirect view entry")
        observed = {p.name for p in children}
        require(observed == {"manifest.json", "samples.jsonl", *names}, "Unexpected export contents")
        samples = iter(rows(root / "samples.jsonl"))
        seen = set()
        total = size = 0
        for token in names:
            files = _files(root / token)
            public = signatures.get(digest(files))
            require(public is not None and public not in seen, "Unmatched or repeated asset tree")
            seen.add(public)
            start = total
            for record in labels[public][view]:
                require(
                    digest(next(samples, None)) == digest(dict(assets=token, **record)),
                    "Mismatched supervision",
                )
                total += 1
            require(start < total, "Missing aligned labels")
            members[public]["views"][view] = dict(assets=f"{arm}/{view}/{token}", rows=[start, total])
            size += len(files)
        sentinel = object()
        require(
            next(samples, sentinel) is sentinel and meta["samples"] == total, "Extra or uncounted samples"
        )
        summary[view] = dict(
            samples=total,
            public_files=size,
            manifest_sha256=sha(root / "manifest.json"),
            samples_sha256=sha(root / "samples.jsonl"),
        )
    result = []
    for public in sources:
        entry = members[public]
        files = _files(public)
        require(digest(files) == entry["public_sha256"], "Source changed during indexing")
        result.append(
            dict(
                identity=_identity(files, public, labels[public]),
                actions=sum(1 for _ in rows(public / "actions.jsonl")),
                **{view: len(labels[public][view]) for view in VIEWS},
                sources=[entry],
            )
        )
    return result, summary


def _totals(entries):
    return dict(
        episodes=len(entries),
        **{key: sum(e[key] for e in entries) for key in (*VIEWS, "actions")},
    )


def build_index(root, env, output, *, teachers, arms=("C", "D")):
    """Create a new, immutable index. No export is modified or copied."""
    arms, teachers = tuple(arms), tuple(map(Path, teachers))
    require(env in ENVIRONMENTS and arms in (("C",), ("D",), ("C", "D")), "Expected paired C/D arms")
    root = Path(root)
    output = Path(output)
    directory = root / "exports" / env
    signed = [root / "exports", directory, *(directory / arm for arm in arms)]
    require(not any(p.is_symlink() for p in signed), "Indirect release directory")
    require(
        not output.exists()
        and not output.is_symlink()
        and not any(
            output.resolve().is_relative_to(p.resolve())
            for p in (root / "exports", *(root / name for name in ENVIRONMENTS), *teachers)
        ),
        "Choose a new index outside all source directories",
    )
    manifests = {arm: {view: _manifest(directory / arm / view, view) for view in VIEWS} for arm in arms}
    combined = []
    checks = {}
    for arm in arms:
        sources = _production(root / env, env, arm, teachers)
        entries, checks[arm] = _match(directory, arm, manifests[arm], sources)
        combined.extend(entries)
    unique: dict[str, dict] = {}
    for entry in combined:
        key = entry["identity"]
        if key in unique:
            unique[key]["sources"].extend(entry["sources"])
        else:
            unique[key] = entry
    entries = list(unique.values())
    index = dict(
        schema=SCHEMA,
        environment=env,
        profile="robot_rgbd",
        arms=checks,
        source_counts=_totals(combined),
        unique_counts=_totals(entries),
        multiplicities=dict(sorted(Counter(str(len(e["sources"])) for e in entries).items())),
        entries=entries,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "index.json"
        path.write_text(encode(index) + "\n", encoding="utf8")
        output.hardlink_to(path)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("env", choices=ENVIRONMENTS)
    parser.add_argument("--teachers", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", choices=("C", "D", "CD"), default="CD")
    info = build_index(**vars(parser.parse_args()))
    print(
        encode(
            {key: info[key] for key in ("environment", "source_counts", "unique_counts", "multiplicities")}
        )
    )
