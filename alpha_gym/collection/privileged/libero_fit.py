"""Rebuild the small RGB pilot regressor using only additional training scenes.

Run python -m alpha_gym.collection.privileged.libero_fit classic <dir>
and then ... pro <dir> under their own pinned launchers. Run ... fit <dir>
to print weights for review. Original benchmark archives are used only for
the layout exclusion check. No pilot or candidate validation scene is read.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from pprint import pformat

import numpy as np

from ..harness.adapters.libero_rgb import features
from ..harness.adapters.libero_vision import locate

QUERIES = {0: ("middle drawer",), 8: ("bowl", "plate")}


def _instances(edition):
    for index in range(64):
        for task in QUERIES:
            seed = 370000 + 1000 * (2 * int(edition == "pro") + int(task == 8)) + index
            yield task, seed


def _sample(edition, root):
    from alpha_gym import make_env, resolve_case
    from alpha_gym.benchmarks.libero_reset import training_scope

    from .libero import audit

    root.mkdir(parents=True, exist_ok=True)
    suite = "libero_goal" if edition == "classic" else "libero_goal_swap"
    options: dict = (
        {} if edition == "classic" else dict(cameras=["agentview", "robot0_eye_in_hand"], camera_depths=True)
    )
    for task, seed in _instances(edition):
        case = resolve_case(
            "libero_" + edition, task=f"{suite}/{task}", seed=seed, init_mode="seeded", **options
        )
        with make_env(case) as env, training_scope(env):
            obs, _ = env.reset()
            result = audit(env)
            if not result["safe"]:
                raise RuntimeError(f"Unqualified reset {seed}")
            camera = obs["cameras"]["agentview"]
            targets = {}
            for query in QUERIES[task]:
                estimate = locate(camera, query)
                if estimate["status"] != "success":
                    raise RuntimeError(f"No observable {query} in training scene {seed}")
                targets[query] = estimate["position"]
            with (root / f"{edition[0]}-{task}-{seed}.npz").open("xb") as out:
                np.savez(out, rgb=camera["rgb"], fingerprint=result["fingerprint"], **targets)


def fit(root):
    samples: dict[str, list] = {q: [] for queries in QUERIES.values() for q in queries}
    fingerprints = set()
    for edition in ("classic", "pro"):
        for task, seed in _instances(edition):
            with np.load(root / f"{edition[0]}-{task}-{seed}.npz", allow_pickle=False) as example:
                fingerprint = str(example["fingerprint"])
                if fingerprint in fingerprints:
                    raise ValueError("Repeated calibration scene")
                fingerprints.add(fingerprint)
                for query in QUERIES[task]:
                    x = features(example["rgb"], query)
                    samples[query].append((x, example[query]))
    weights = {}
    for query, values in samples.items():
        x, y = map(np.stack, zip(*values))
        penalty = np.eye(x.shape[1]) * 1.5
        penalty[0, 0] = 0  # The bias is unregularised.
        coeff = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        weights[query] = np.round(coeff, 7).tolist()
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["classic", "pro", "fit"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        print("WEIGHTS = " + pformat(fit(args.root), width=105))
    else:
        _sample(args.stage, args.root)


if __name__ == "__main__":
    main()
