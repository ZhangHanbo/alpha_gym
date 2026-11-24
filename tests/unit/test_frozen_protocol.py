import json

import pytest

from alpha_gym.benchmarks.causal_dual_franka import evaluation
from alpha_gym.benchmarks.causal_dual_franka.evaluation import freeze_protocol, run_frozen_protocol
from alpha_gym.benchmarks.reproducibility import loaded_source_root


def test_frozen_protocol_rejects_source_change_and_overwrite(tmp_path, monkeypatch):
    root = loaded_source_root()
    path = tmp_path / "protocol.json"
    data = freeze_protocol(root, path, seeds=[194, 238])
    assert data["attempts_per_case"] == 1
    assert data["role"] == "fresh_seed_oracle_physics"
    assert len(data["cases"]) == 4
    with pytest.raises(FileExistsError):
        freeze_protocol(root, path, seeds=[194, 238])
    monkeypatch.setattr(evaluation, "implementation_digest", lambda root: "changed")
    with pytest.raises(ValueError, match="changed after freeze"):
        run_frozen_protocol(root, path, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()
    data["cases"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="protocol has been modified"):
        run_frozen_protocol(root, path, tmp_path / "out.json")


def test_freeze_and_run_reject_unrelated_tree_before_physics(tmp_path):
    wrong_root = tmp_path / "unrelated"
    (wrong_root / "alpha_gym").mkdir(parents=True)
    (wrong_root / "alpha_gym" / "engine.py").write_text("a=1")
    protocol = tmp_path / "protocol.json"
    with pytest.raises(ValueError, match="actually loaded"):
        freeze_protocol(wrong_root, protocol, seeds=[194])
    assert not protocol.exists()
    freeze_protocol(loaded_source_root(), protocol, seeds=[194])
    with pytest.raises(ValueError, match="actually loaded"):
        run_frozen_protocol(wrong_root, protocol, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()


def test_runtime_dependency_change_rejected_before_physics(tmp_path, monkeypatch):
    root = loaded_source_root()
    path = tmp_path / "protocol.json"
    freeze_protocol(root, path, seeds=[194])
    monkeypatch.setattr(evaluation, "engine_identity", lambda: {"native_code": "changed"})
    with pytest.raises(ValueError, match="engine or robot model changed"):
        run_frozen_protocol(root, path, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()
