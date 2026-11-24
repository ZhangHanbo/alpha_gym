"""Make an independently inspectable immutable development/production producer."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka_composition.format import FORMAT_VERSION, STATE_STORAGE_CONTRACT
from alpha_gym.benchmarks.reproducibility import dependency_identity, file_sha256, loaded_source_root


def package_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted((root / "alpha_gym").rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def freeze_producer(destination: Path, *, role: str) -> dict:
    source = loaded_source_root()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    before = package_hashes(source)
    destination.mkdir(parents=True)
    try:
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        for name in ("alpha_gym", "tools", "tests"):
            shutil.copytree(source / name, destination / name, ignore=ignore)
        for name in ("pyproject.toml", "uv.lock"):
            if (source / name).is_file():
                shutil.copy2(source / name, destination / name)
        if package_hashes(source) != before or package_hashes(destination) != before:
            raise RuntimeError("source changed while producer was being frozen; retry into a new identity")
        manifest = {
            "schema_version": 1,
            "dataset_schema_version": FORMAT_VERSION,
            "state_storage_contract": STATE_STORAGE_CONTRACT,
            "role": role,
            "source_root": str(source),
            "loaded_root": str(destination),
            "files_sha256": before,
            "validation_files_sha256": {
                path.relative_to(destination).as_posix(): file_sha256(path)
                for folder in (destination / "tools", destination / "tests")
                for path in sorted(folder.rglob("*"))
                if path.is_file()
            },
            "dependencies": dependency_identity(include_data=True),
            "execution": "set PYTHONPATH to this root; use the recorded dependency environment",
            "holdout_outcomes_run": False,
        }
        (destination / "PRODUCER.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        for path in sorted(destination.rglob("*"), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        destination.chmod(0o555)
        return manifest
    except BaseException:
        # Preserve a failed snapshot for diagnosis, never reuse its identity.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=("development_fixture", "production_candidate"), required=True)
    args = parser.parse_args()
    manifest = freeze_producer(args.output, role=args.role)
    print(
        json.dumps(
            {"root": manifest["loaded_root"], "files": len(manifest["files_sha256"]), "role": args.role}
        )
    )


if __name__ == "__main__":
    main()
