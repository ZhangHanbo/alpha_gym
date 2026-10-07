import json

import pytest

from alpha_gym.benchmarks.causal_dual_franka.evaluation import freeze_protocol, run_frozen_protocol


def test_frozen_protocol_rejects_source_change_and_overwrite(tmp_path):
    src = tmp_path / "alpha_gym"
    src.mkdir()
    (src / "engine.py").write_text("a=1")
    path = tmp_path / "protocol.json"
    data = freeze_protocol(tmp_path, path, seeds=[194, 238])
    assert data["attempts_per_case"] == 1
    assert data["role"] == "fresh_seed_oracle_physics"
    assert len(data["cases"]) == 4
    with pytest.raises(FileExistsError):
        freeze_protocol(tmp_path, path, seeds=[194, 238])
    (src / "engine.py").write_text("a=2")
    with pytest.raises(ValueError, match="changed after freeze"):
        run_frozen_protocol(tmp_path, path, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()
    data["cases"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="protocol has been modified"):
        run_frozen_protocol(tmp_path, path, tmp_path / "out.json")
