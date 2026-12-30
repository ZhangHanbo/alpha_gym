"""A protected training draw has a recorded identity and cannot be retried adaptively."""

from copy import deepcopy

import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.tasks.catalog import registered
from alpha_gym.data_engine.tasks.language import screening_draw
from alpha_gym.data_engine.tasks.manifest import _record, generate_cases, validate_manifest
from alpha_gym.data_engine.tasks.production import production_row
from alpha_gym.data_engine.util import digest

TASK = "libero_pro/libero_10_object/9@language"


def test_only_pinned_training_search_collision_gets_a_distinct_draw():
    manifest = generate_cases([registered(TASK)], 28)
    validate_manifest(manifest)
    (replacement,) = [r for r in manifest["records"] if "excluded_reset" in r]
    assert replacement == _record(TASK, 4, "train")
    assert (replacement["role"], replacement["track"]) == ("search", "train")
    denied = replacement["excluded_reset"]
    assert denied["id"] != replacement["id"]
    assert 2_012_000_000 <= validate(replacement).seed < 2_020_000_000
    assert denied["reason"] == "protected_peer_layout"
    base = deepcopy(replacement)
    base.pop("excluded_reset")
    base["case"]["seed"] = denied["seed"]
    base["id"] = denied["id"]
    assert digest(base["case"]) == denied["case_sha256"]
    assert screening_draw(base) == replacement and screening_draw(replacement) == replacement
    for role in ["validation", "production", "test_scene", "test_transfer", "pilot"]:
        other = dict(base, role=role)
        assert screening_draw(other) == other
    assert "excluded_reset" not in production_row(TASK, 4)
    assert "excluded_reset" not in _record(TASK.removesuffix("@language"), 4, "train")


@pytest.mark.parametrize("field", ["case", "id", "exclusion", "role"])
def test_unreviewed_substitution_is_rejected(field):
    forged = deepcopy(_record(TASK, 4, "train"))
    if field == "exclusion":
        forged["excluded_reset"]["fingerprint"] = "0" * 64
    elif field == "case":
        forged["case"]["seed"] += 1
    elif field == "id":
        forged["id"] = forged["excluded_reset"]["id"]
    else:
        forged[field] = "different"
    with pytest.raises(ValueError, match="identity"):
        validate(forged)
