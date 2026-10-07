"""alpha_gym/0.7 data-format regressions.

Each test pins one of the audited silent-loss / wrong-value bugs:
timestamp-as-frame-index, dropped depth/contact/tactile, unwritten
next.success, epsilon baked into stored std, and write-only RGB.
"""

import json

import numpy as np
import pytest

from alpha_gym.baselines.data_gen.validator import ValidationError, validate, validate_episode
from alpha_gym.baselines.dataset_io import AlphaGymDataset, Episode, load_stats


def _episode(T=4, with_streams=False):
    ep = Episode(
        qpos=np.arange(T * 3, dtype=np.float32).reshape(T, 3),
        action=np.ones((T, 2), dtype=np.float32),
        rewards=np.zeros(T, dtype=np.float32),
        terminated=np.array([False] * (T - 1) + [True]),
        successes=np.array([False, False, True, True]),
        success=True,
        task_id="t",
    )
    if with_streams:
        # 16x16: libx264 requires macroblock-divisible sizes (real cameras
        # are 640x480); smaller frames get silently resized by ffmpeg.
        ep.rgb = np.full((T, 16, 16, 3), 100, dtype=np.uint8)
        ep.depths = {"wrist": np.linspace(0.5, 1.5, T * 64, dtype=np.float32).reshape(T, 8, 8)}
        ep.contact_forces = np.ones((T, 4, 3), dtype=np.float32) * 0.25
        ep.tactile = np.ones((T, 6), dtype=np.float32) * 0.5
    return ep


def test_timestamp_is_seconds(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds", fps=30)
    ds.add(_episode())
    ds.save()
    loaded = AlphaGymDataset.load(tmp_path / "ds")
    ts = loaded.episodes[0].timestamps
    np.testing.assert_allclose(ts, np.arange(4) / 30.0, atol=1e-6)


def test_depth_contact_tactile_roundtrip(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds", fps=30)
    ep = _episode(with_streams=True)
    ds.add(ep)
    ds.save()

    # Depth sidecar exists on disk (float16 npz, NOT lossy mp4).
    dp = tmp_path / "ds" / "depths" / "chunk-000" / "observation.depths.wrist" / "episode_000000.npz"
    assert dp.exists()

    loaded = AlphaGymDataset.load(tmp_path / "ds")
    lep = loaded.episodes[0]
    assert lep.depths["wrist"].dtype == np.float32
    np.testing.assert_allclose(lep.depths["wrist"], ep.depths["wrist"], atol=1e-2)  # f16
    np.testing.assert_allclose(lep.contact_forces, ep.contact_forces, atol=1e-6)
    assert lep.contact_forces.shape == (4, 4, 3)  # true shape restored from features
    np.testing.assert_allclose(lep.tactile, ep.tactile, atol=1e-6)


def test_next_success_roundtrip(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ds.add(_episode())
    ds.save()
    loaded = AlphaGymDataset.load(tmp_path / "ds")
    assert loaded.episodes[0].successes.tolist() == [False, False, True, True]
    assert loaded.episodes[0].success is True  # episodes.jsonl level intact


def test_rgb_loaded_back(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ds.add(_episode(with_streams=True))
    ds.save()
    loaded = AlphaGymDataset.load(tmp_path / "ds")
    rgb = loaded.episodes[0].rgb
    assert rgb is not None and rgb.shape == (4, 16, 16, 3)


def test_stats_pure_std_and_count(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ep = _episode()
    ep.action = np.full((4, 2), 7.0, dtype=np.float32)  # constant → std exactly 0
    ds.add(ep)
    ds.save()
    stats = load_stats(tmp_path / "ds")
    assert stats["action"]["std"] == [0.0, 0.0]  # no epsilon baked in
    assert stats["action"]["count"] == 4


def test_features_declare_everything_written(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ds.add(_episode(with_streams=True))
    ds.save()
    report = validate(tmp_path / "ds")
    assert report.ok, report.errors


def test_cross_check_catches_bogus_feature(tmp_path):
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ds.add(_episode())
    ds.save()
    info_path = tmp_path / "ds" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.made_up"] = {"dtype": "float32", "shape": [3]}
    info_path.write_text(json.dumps(info))
    report = validate(tmp_path / "ds")
    assert not report.ok
    assert any("made_up" in e for e in report.errors)


def test_validator_rejects_zero_width_qpos():
    ep = Episode(qpos=np.zeros((4, 0), dtype=np.float32), action=np.ones((4, 2), dtype=np.float32))
    with pytest.raises(ValidationError, match="zero joint dims"):
        validate_episode(ep)


def test_validator_rejects_bad_timestamps():
    ep = _episode()
    ep.timestamps = np.array([0.0, 0.2, 0.1, 0.3], dtype=np.float32)
    with pytest.raises(ValidationError, match="strictly increasing"):
        validate_episode(ep)
    ep.timestamps = np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32)
    with pytest.raises(ValidationError, match="start at 0"):
        validate_episode(ep)


def test_validator_rejects_depth_length_mismatch():
    ep = _episode()
    ep.depths = {"cam": np.zeros((3, 4, 4), dtype=np.float32)}  # T=4 episode
    with pytest.raises(ValidationError, match="depths"):
        validate_episode(ep)


def test_npz_fallback_roundtrip_without_pickle(monkeypatch, tmp_path):
    from alpha_gym.baselines import dataset_io

    monkeypatch.setattr(dataset_io, "_try_import_pyarrow", lambda: None)
    ds = AlphaGymDataset(root=tmp_path / "ds")
    ep = _episode(with_streams=True)
    ds.add(ep)
    ds.save()
    for path in ds.root.rglob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            assert all(not archive[key].dtype.hasobject for key in archive.files)
    loaded = AlphaGymDataset.load(ds.root).episodes[0]
    np.testing.assert_array_equal(loaded.action, ep.action)
    np.testing.assert_array_equal(loaded.qpos, ep.qpos)
    np.testing.assert_array_equal(loaded.contact_forces, ep.contact_forces)


def test_object_npz_is_rejected(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, action=np.array([[1, 2]], dtype=object))
    with pytest.raises(ValueError, match="Object arrays"):
        AlphaGymDataset._read_npz(path)
    with pytest.raises(ValueError, match="contains Python objects"):
        AlphaGymDataset._write_npz(tmp_path / "unsafe.npz", {"data": [{"not": "a tensor"}]})


def test_explicit_legacy_migration_preserves_original(tmp_path):
    from alpha_gym.baselines.migrate_legacy_npz import migrate

    source, destination = tmp_path / "legacy.npz", tmp_path / "safe.npz"
    np.savez(source, action=np.array([[1, 2]], dtype=object))
    original = source.read_bytes()
    with pytest.raises(ValueError, match="explicit"):
        migrate(source, destination)
    assert not destination.exists()
    migrate(source, destination, trust_pickle=True)
    assert AlphaGymDataset._read_npz(destination) == {"action": [[1, 2]]}
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="new destination"):
        migrate(source, destination, trust_pickle=True)
