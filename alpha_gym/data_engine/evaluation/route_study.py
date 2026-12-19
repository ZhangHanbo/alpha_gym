"""Fit only on public development-training frames. Freeze every model before scoring."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..cases.route_cohort import ARMS, SEEDS, TRAIN
from ..harness.adapters.franka_route import ROUTES, bind, choose
from ..recording import sha
from ..util import digest, write
from .route_acquisition import image, load_acquisition, pinned
from .route_learning import features, fit, predict


def support(labels, groups):
    usable = [i for i, d in enumerate(labels) if d["tool"] in ROUTES]
    if len(groups) != len(labels) or set(groups) != set(TRAIN):
        raise ValueError("Missing scheduled training family")
    if {groups[i] for i in usable} != set(TRAIN) or {labels[i]["tool"] for i in usable} != set(ROUTES):
        raise ValueError("Missing visible training labels or routes")
    return usable


def fit_public(images):
    """Extract labels and candidate tensors without any simulator state or split identities."""
    labels, samples = [], []
    for rgb in images:
        decision = choose(rgb)
        labels.append(decision)
        if decision["tool"] in ROUTES:
            samples.append((features(rgb), decision["tool"], decision["source"]["xy"]))
    return labels, samples


def check_models(models):
    if [(m["arm"], m["seed"]) for m in models] != [(a, s) for a in ARMS for s in SEEDS]:
        raise ValueError("Unbalanced model schedule")
    if len({digest(m["cost"]) for m in models}) != 1:
        raise ValueError("Training cost mismatch")


def train(root, pin):
    plan, rows = load_acquisition(root, pin)
    out = root / "fit"
    out.mkdir()
    train_ids = [i for i, r in enumerate(plan["schedule"]) if r["split"] == "train"]
    labels, samples = fit_public(
        image(root / "acquisition/train" / f"{i:03d}.npy", rows[i]["rgb"]) for i in train_ids
    )
    write(out / "labels.json", labels)
    used = support(labels, [plan["schedule"][i]["family"] for i in train_ids])
    models = [fit(samples, arm=arm, seed=seed) for arm in ARMS for seed in SEEDS]
    check_models(models)
    data = dict(
        acquisition=pin,
        implementation=sha(Path(__file__)),
        labels=digest(labels),
        training_frames=[rows[i]["rgb"] for i in train_ids],
        counts=dict(Counter(d["tool"] for d in labels)),
        examples=len(used),
        models=models,
    )
    write(out / "frozen.json", data)
    return digest(data)


def load_models(root, pin):
    frozen = pinned(root / "fit/frozen.json", pin)
    if frozen["implementation"] != sha(Path(__file__)):
        raise ValueError("Training or scoring code changed")
    plan, rows = load_acquisition(root, frozen["acquisition"])
    labels = pinned(root / "fit/labels.json", frozen["labels"])
    train_ids = [i for i, r in enumerate(plan["schedule"]) if r["split"] == "train"]
    used = support(labels, [plan["schedule"][i]["family"] for i in train_ids])
    check_models(frozen["models"])
    if (
        frozen["training_frames"] != [rows[i]["rgb"] for i in train_ids]
        or len(used) != frozen["examples"]
        or frozen["models"][0]["cost"]["samples"] != len(used)
    ):
        raise ValueError("Incorrect training population")
    return plan, rows, frozen, labels


def policy(rgb, model, matrix=None):
    if model is None:
        return choose(rgb)
    prediction = predict(model, features(rgb) if matrix is None else matrix)
    if prediction["tool"] == "abstain":
        return dict(tool="abstain", reason="empty_candidates")
    return bind(rgb, prediction["tool"], prediction["xy"])


def predict_all(root, pin):
    plan, rows, frozen, _ = load_models(root, pin)
    out = root / "predictions"
    out.mkdir()
    choices = []
    for i, row in enumerate(plan["schedule"]):
        if row["split"] != "development":
            continue
        rgb = image(root / "acquisition/development" / f"{i:03d}.npy", rows[i]["rgb"])
        matrix = features(rgb)
        for model in [*frozen["models"], None]:
            arm, seed = ("teacher", None) if model is None else (model["arm"], model["seed"])
            choices.append(dict(key=row["key"], arm=arm, seed=seed, decision=policy(rgb, model, matrix)))
    result = dict(frozen=pin, choices=choices)
    write(out / "choices.json", result)
    return digest(result)


def load_choices(root, pin):
    decisions = pinned(root / "predictions/choices.json", pin)
    plan, rows, frozen, labels = load_models(root, decisions["frozen"])
    expected = [
        (r["key"], a, s)
        for r in plan["schedule"]
        if r["split"] == "development"
        for a, s in [*((m["arm"], m["seed"]) for m in frozen["models"]), ("teacher", None)]
    ]
    if [(r["key"], r["arm"], r["seed"]) for r in decisions["choices"]] != expected:
        raise ValueError("Unexpected or missing development prediction")
    return plan, rows, frozen, labels, decisions["choices"]
