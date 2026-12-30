"""Reconstruction and independent checks for the matched scene experiment."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.tasks import generate_cases, generate_pairs, validate_manifest
from alpha_gym.data_engine.tasks.pair_audit import summarize_probes, verifier_checks
from alpha_gym.data_engine.tasks.paired_scenes import paired_blocks
from alpha_gym.data_engine.tasks.pairs import COUNTS, check_pairs
from alpha_gym.data_engine.util import digest


def test_manifest_is_fixed_and_members_stay_together():
    m = generate_pairs()
    assert validate_manifest(m) == m
    rows = m["records"]
    assert len({row["id"] for row in rows}) == 208
    assert len({row["pair_id"] for row in rows}) == 104
    for task in m["tasks"]:
        selected = [r for r in rows if r["task_ref"] == task["id"]]
        assert Counter(r["role"] for r in selected) == {role: 2 * n for role, n in COUNTS.items()}
        assert all(verifier_checks(task["id"]).values())
        with pytest.raises(ValueError, match="generate_pairs"):
            generate_cases([task], 2)
        for a, b in zip(selected[::2], selected[1::2], strict=True):
            assert a["pair_id"] == b["pair_id"] and a["member"] == "A" and b["member"] == "B"
            assert a["role"] == b["role"] and a["intervention"]["seed"] == b["intervention"]["seed"]
            case = validate(a)
            assert not case.protocol_id and case == validate(b)
            if case.env_id == "libero_classic":
                assert case.instance is None and case.options == {"init_mode": "seeded"}
                assert case.seed == a["intervention"]["seed"]
                assert a["intervention"]["top_drawer_joint_m"] == 0
                assert b["intervention"]["top_drawer_joint_m"] < -0.14
            else:
                assert case.split == "train" and case.seed != a["intervention"]["seed"]
    forged = deepcopy(m)
    forged["records"][0]["role"] = "test_scene"
    forged["sha256"] = digest({k: v for k, v in forged.items() if k != "sha256"})
    with pytest.raises(ValueError):
        validate_manifest(forged)
    with pytest.raises(ValueError):
        validate(forged["records"][0])
    with pytest.raises(ValueError):
        validate(dict(rows[0], intervention=rows[1]["intervention"]))
    assert m == generate_pairs()


def test_block_changes_are_only_two_xy_assignments():
    for a, b in zip(*(generate_pairs()["records"][k:104:2] for k in (0, 1)), strict=True):
        left, right = [paired_blocks(r["intervention"]) for r in (a, b)]
        assert left.initial_yaws == right.initial_yaws and left.half_extents_m == right.half_extents_m
        assert left.semantic_object_ids == right.semantic_object_ids
        la, rb = (np.array(s.initial_positions) for s in (left, right))
        target = np.argmax(left.half_extents_m)
        assert la[target, 0] < -0.25 and rb[target, 0] > 0.25
        assert sorted(map(tuple, la[:, :2])) == sorted(map(tuple, rb[:, :2]))
        assert np.count_nonzero((la != rb).any(axis=1)) == 2
        np.testing.assert_array_equal(la[:, 2], rb[:, 2])


def _entry(row):
    return dict(
        row,
        status="valid",
        safe=True,
        reset_verified=True,
        noop_verified=True,
        exact_state_repeated=True,
        instruction="move the largest 1 blocks to the left target zone.",
        physical_digest=row["id"],
        fingerprint=row["pair_id"],
        matched_state="poses",
        base_layout=row["pair_id"],
    )


def test_qualification_fails_closed_on_missing_or_contaminated_layout(monkeypatch, tmp_path):
    from alpha_gym.data_engine.tasks import pair_audit
    from alpha_gym.data_engine.util import write

    monkeypatch.setattr(pair_audit, "_protected_franka", lambda: (set(), set()))
    m = generate_pairs()
    a, b = [_entry(r) for r in m["records"][:2]]
    assert not check_pairs([a, b])
    assert check_pairs([a, dict(b, matched_state="other")])[0]["kind"] == "unmatched_pair"
    assert check_pairs([a, dict(b, physical_digest=a["id"])])[0]["kind"] == "unchanged_state"
    incomplete = summarize_probes(m, [a])
    assert incomplete["untested"] == 207 and incomplete["counts"]["rejected"] == 1
    write(tmp_path / "audit.json", {"physical_digest": a["physical_digest"]})
    contaminated = summarize_probes(m, [a, b], history_roots=[tmp_path])
    assert contaminated["counts"]["rejected"] == 2
    assert contaminated["independent_layouts"] == 0
    assert contaminated["shortfalls"]
    assert all(not e["releasable"] for e in contaminated["records"])


def test_dual_franka_physical_pair():
    pytest.importorskip("pybullet")
    from alpha_gym.data_engine.tasks.qualification import _probe_record

    a, b = map(_probe_record, generate_pairs()["records"][:2])
    assert not check_pairs([a, b]), (a, b)
    assert a["exact_state_repeated"] and b["exact_state_repeated"]
