"""Explicit, offline migration of trusted legacy object-array episode files.

Normal dataset loading never permits pickle. Only use this one-time command on
files whose provenance you trust: unpickling can execute code.
"""

import argparse
from pathlib import Path

import numpy as np

from alpha_gym.baselines.dataset_io import AlphaGymDataset


def migrate(source: Path, destination: Path, *, trust_pickle: bool = False) -> None:
    if not trust_pickle:
        raise ValueError("Legacy pickle migration requires explicit trust_pickle=True")
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Use a new destination; original datasets are never overwritten")
    with np.load(source, allow_pickle=True) as archive:
        columns = {key: archive[key].tolist() for key in archive.files}
    destination.parent.mkdir(parents=True, exist_ok=True)
    AlphaGymDataset._write_npz(destination, columns)
    AlphaGymDataset._read_npz(destination)  # Verify that ordinary safe loading works.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--trust-pickle", action="store_true", help="explicitly trust the source pickle")
    args = parser.parse_args()
    migrate(args.source, args.destination, trust_pickle=args.trust_pickle)


if __name__ == "__main__":
    main()
