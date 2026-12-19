"""Small supervised probe for a public RGB proposal set and two first-pick routes.

The constant arm learns a candidate-index and tool prior. The public locator still
defines its available indices and resolves the chosen index to XY, so this is
not a language-only action policy. All arms share the same proposal mechanism.
The no_size arm masks side length and size percentile after detection. The
locator uses apparent size to correct XY perspective, so indirect size cues
can remain in XY, proposal order, occlusion and detection count.
"""

from __future__ import annotations

import numpy as np

from ..harness.adapters.franka_vision import locate

TOOLS = ("direct_left", "stage_right")
ARMS = ("rgb", "no_size", "constant")
UPDATES = 200
RATE = 0.25
# XY in metres, estimated side length in metres, within-image size percentile.
WIDTH = 4
# Native scenes have nine objects. Share one overflow bin for extra detections.
INDEX_BINS = 10
DIM = 1 + INDEX_BINS + WIDTH
SCHEMA = "alpha_gym.franka.route-probe/v1"


def features(rgb) -> np.ndarray:
    """Extract public candidates in deterministic XY order, without filtering by route."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty uint8 RGB image")
    found = locate({"rgb": image}, "benchmark_rgb")
    if found["status"] != "success" or not found["blocks"]:
        return np.empty((0, WIDTH))
    blocks = sorted(found["blocks"], key=lambda b: tuple(b["xy"]))
    size = np.array([block["size"] for block in blocks])
    # Fraction strictly smaller. Equal-sized blocks receive equal values.
    rank = np.searchsorted(np.sort(size), size) / max(1, len(size) - 1)
    return np.column_stack(([b["xy"] for b in blocks], size, rank))


def _design(matrix, arm):
    if arm not in ARMS:
        raise ValueError("Unknown probe arm")
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("Invalid candidate matrix")
    z = np.zeros((len(x), DIM))
    z[:, 0] = 1
    order = np.arange(len(x))
    z[order, 1 + np.minimum(order, INDEX_BINS - 1)] = 1
    # Fixed unit conversions. No statistics are fitted on evaluation layouts.
    if arm != "constant":
        z[:, -4:-2] = x[:, :2] / 0.5
    if arm == "rgb":
        z[:, -2] = (x[:, 2] - 0.05) / 0.01
        z[:, -1] = x[:, 3]
    return z


def fit(samples: list[tuple[np.ndarray, str, list[float]]], *, arm: str, seed: int) -> dict:
    """Fit P(candidate | image) and P(route | selected candidate) by full-batch gradient descent."""
    if not samples or type(seed) is not int or seed < 0:
        raise ValueError("Expected training samples and a nonnegative integer seed")
    designs, selected, targets = [], [], []
    for matrix, tool, source in samples:
        design = _design(matrix, arm)
        xy = np.asarray(source, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or tool not in TOOLS:
            raise ValueError("Invalid teacher label")
        match = np.flatnonzero(np.all(np.abs(np.asarray(matrix)[:, :2] - xy) <= 1e-6, axis=1))
        if len(match) != 1:
            raise ValueError("Teacher source must match exactly one public candidate")
        designs.append(design)
        selected.append(match[0])
        targets.append(TOOLS.index(tool))

    n = len(samples)
    sizes = np.array([len(x) for x in designs])
    starts = np.cumsum(sizes) - sizes
    chosen = starts + selected
    x = np.concatenate(designs)
    teacher = x[chosen]
    weights = np.random.default_rng(seed).normal(0, 0.01, (DIM, 3))
    for _ in range(UPDATES):
        # Segmented softmax over the visible candidates of each image. Each
        # image contributes one label regardless of its number of proposals.
        logits = x @ weights[:, 0]
        probs = np.exp(logits - np.repeat(np.maximum.reduceat(logits, starts), sizes))
        probs /= np.repeat(np.add.reduceat(probs, starts), sizes)
        probs[chosen] -= 1
        routes = teacher @ weights[:, 1:]
        routes = np.exp(routes - routes.max(axis=1, keepdims=True))
        routes /= routes.sum(axis=1, keepdims=True)
        routes[np.arange(n), targets] -= 1
        weights[:, 0] -= (RATE / n) * (x.T @ probs)
        weights[:, 1:] -= (RATE / n) * (teacher.T @ routes)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite route weights")
    return dict(
        schema=SCHEMA,
        arm=arm,
        seed=seed,
        weights=weights.tolist(),
        learning_rate=RATE,
        cost=dict(
            samples=n,
            candidates=len(x),
            parameters=weights.size,
            updates=UPDATES,
            sample_visits=n * UPDATES,
            # Forward and gradient products only. Excludes detection and scalar operations.
            dense_macs=2 * DIM * (len(x) + 2 * n) * UPDATES,
        ),
    )


def predict(model, matrix) -> dict:
    """Select one candidate, then score the two routes at that candidate."""
    if model.get("schema") != SCHEMA:
        raise ValueError("Unknown route model")
    x = _design(matrix, model["arm"])
    w = np.asarray(model["weights"], dtype=float)
    if w.shape != (DIM, 3) or not np.isfinite(w).all():
        raise ValueError("Invalid route weights")
    if not len(x):
        return dict(tool="abstain")
    index = int(np.argmax(x @ w[:, 0]))
    tool = TOOLS[int(np.argmax(x[index] @ w[:, 1:]))]
    return dict(tool=tool, xy=np.asarray(matrix, dtype=float)[index, :2].tolist())
