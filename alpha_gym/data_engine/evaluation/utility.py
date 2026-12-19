"""Within-layout, open-loop action prediction from a verified public release."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..util import rows


def _vector(value):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected a finite numeric vector")
    return data.astype(np.float64)


def _trajectories(path):
    groups: dict = {}
    contract = None
    previous = None
    for row in rows(path):
        token, obs, target = row["assets"], row["observation"], row["target"]
        if token != previous and token in groups:
            raise ValueError("Interleaved trajectories")
        previous = token
        x, y = groups.setdefault(token, ([], []))
        if type(obs["step"]) is not int or obs["step"] != len(x):
            raise ValueError("Unexpected observation step")
        prop = obs["proprioception"]
        if isinstance(prop, dict):
            fields = {k: _vector(prop[k]) for k in sorted(prop)}
            if not fields:
                raise ValueError("Empty proprioception")
            structure = [(k, len(v)) for k, v in fields.items()]
            features = np.concatenate(list(fields.values()))
        else:
            features = _vector(prop)
            structure = [(None, len(features))]
        action = _vector(target["action"])
        signature = (target["contract"], target["dtype"], len(action), obs["instruction"], structure)
        if contract is None:
            contract = signature
        if signature != contract:
            raise ValueError("Mixed action, instruction or proprioception contracts")
        x.append(features)
        y.append(action)
    if len(groups) < 2:
        raise ValueError("Utility requires two or more successful trajectories")
    return contract, groups


def _nearest(train, test):
    # Exact Euclidean search. Work one query at a time to avoid a T_test x T_train x D tensor.
    if not train.shape[1]:
        return np.zeros(len(test), dtype=int)
    return np.array([np.argmin(np.sum((train - query) ** 2, axis=1)) for query in test])


def _errors(prediction, actual, span):
    mae = np.mean(np.abs(prediction - actual), axis=0)
    active = span > 0
    normalized = float(np.mean(mae[active] / span[active])) if active.any() else None
    return dict(mae_by_dimension=mae.tolist(), normalized_mae=normalized)


def utility(release, *, expected_digest):
    """Fit once on the first trajectory. No test labels enter a prediction."""
    from ..datasets.bundle import verify_bundle

    release = Path(release)
    verify_bundle(release, expected_digest=expected_digest)
    contract, groups = _trajectories(release / "actions.jsonl")
    training, *heldout = groups
    x, y = map(np.asarray, groups[training])
    input_span = np.ptp(x, axis=0)
    active = input_span > 0
    origin = x.min(axis=0)[active]

    def scale(values):
        return (values[:, active] - origin) / input_span[active]

    train = scale(x)
    mean = y.mean(axis=0)
    span = np.ptp(y, axis=0)
    trajectories = []
    for token in heldout:
        features, actual = map(np.asarray, groups[token])
        nearest = _nearest(train, scale(features))
        # The full test horizon is privileged here. Never use it for online policy execution.
        phase = np.rint(np.linspace(0, len(y) - 1, len(features))).astype(int)
        predictions = dict(nearest=y[nearest], mean=mean, oracle_time=y[phase])
        trajectories.append(
            dict(
                assets=token,
                steps=len(features),
                methods={name: _errors(pred, actual, span) for name, pred in predictions.items()},
            )
        )
    return dict(
        schema="alpha_gym.e0.utility/v1",
        release_digest=expected_digest,
        contract=contract[0],
        dtype=contract[1],
        training=dict(
            assets=training,
            steps=len(y),
            action_min=y.min(axis=0).tolist(),
            action_max=y.max(axis=0).tolist(),
            constant_action_dimensions=np.flatnonzero(span == 0).tolist(),
            constant_input_dimensions=np.flatnonzero(~active).tolist(),
        ),
        trajectories=trajectories,
    )
