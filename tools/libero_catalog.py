"""Generate one LIBERO metadata snapshot in its pinned worker interpreter."""

from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from alpha_gym.envs import _libero as classic
from alpha_gym.envs import _libero_pro as pro

DATA = Path(__file__).resolve().parents[1] / "alpha_gym" / "catalog" / "data"


def _rows(is_pro):
    if is_pro:
        catalog = pro._catalog()
        from libero import get_libero_path
        from libero.envs.bddl_utils import get_problem_info

        package = Path(get_libero_path("benchmark_root"))
        horizons = pro._HORIZONS
        revision, robosuite, mujoco = pro.REVISION, pro.ROBOSUITE_REVISION, "3.3.0"
    else:
        catalog, package, versions = classic._runtime()
        horizons = classic.HORIZONS
        revision, robosuite, mujoco = classic.REVISION, versions["robosuite"], versions["mujoco"]

    for name, horizon in horizons.items():
        entry = catalog[name]()
        family, _, variant = name.removeprefix("libero_").partition("_")
        if entry.n_tasks != (90 if family == "90" else 10):
            raise ValueError(f"Unexpected task count for {name}")
        for index in range(entry.n_tasks):
            task = entry.get_task(index)
            bddl = package / "bddl_files" / task.problem_folder / task.bddl_file
            archive = package / "init_files" / task.problem_folder / task.init_states_file
            states = pro._load_init_table(archive) if is_pro else classic._init_table(entry, index)
            if states.ndim != 2 or len(states) != 50 or not np.isfinite(states).all():
                raise ValueError(f"Unexpected initial states in {archive}")
            # The two releases do not use the same source for their policy instruction.
            label = get_problem_info(str(bddl))["language_instruction"] if is_pro else task.language
            if not label.strip():
                raise ValueError(f"Empty instruction for {name}/{index}")
            scene = re.match(r"(.+?_SCENE[0-9]+)_", task.name)
            yield {
                "id": f"{name}/{index}",
                "label": label,
                "suite": family,
                "perturbation": pro.PERTURBATIONS[variant] if is_pro else None,
                "scene": scene[1] if scene else ("floor" if family == "object" else "tabletop"),
                "native_name": task.name,
                "horizon": horizon,
                "instances": len(states),
                "revision": revision,
                "robosuite_revision": robosuite,
                "mujoco_version": mujoco,
                "bddl_sha256": sha256(bddl.read_bytes()).hexdigest(),
                "states_sha256": sha256(archive.read_bytes()).hexdigest(),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=["classic", "pro"])
    parser.add_argument("--check", action="store_true", help="Fail if the published catalog has drifted")
    args = parser.parse_args()
    destination = DATA / f"libero_{args.edition}.json"
    rows = list(_rows(args.edition == "pro"))
    payload = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if destination.read_text(encoding="utf-8") != payload:
            raise SystemExit(f"{destination.name} differs from the pinned native catalog")
    else:
        destination.write_text(payload, encoding="utf-8")
    print(f"{destination.name} · {len(rows)} tasks · {sum(row['instances'] for row in rows)} saved cases")


if __name__ == "__main__":
    main()
