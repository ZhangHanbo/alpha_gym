"""Native recording, replay and training export share one confirmed timeline."""

import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from tools import replay_take
from tools.replay_env_worker import EnvSession
from tools.replay_verify import verify_take


@pytest.fixture
def take(tmp_path, monkeypatch):
    pytest.importorskip("pybullet")
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    take_id = "b" * 32
    session = EnvSession(
        "playground.franka",
        "free_play",
        {"recording_root": str(tmp_path), "initial_take_id": take_id, "seed": 1},
    )
    try:
        session.try_render_jpeg()
        replay_take.append_take_event(
            tmp_path, take_id, {"step": 0, "type": "instruction", "instruction": "Go up", "runId": "first"}
        )
        values = session.metadata()["holdAction"]
        values[2] = 0.004
        session.step({"action": "native", "values": values}, source="agent", run_id="first")
        session.step({"action": "native", "values": session.metadata()["holdAction"]})
        session.save_recording("saved")
    finally:
        session.close()
    bundle = tmp_path / "take.zip"
    replay_take.export_take(tmp_path, take_id, bundle)
    return tmp_path, take_id, bundle


@pytest.mark.parametrize(
    ("field", "category"),
    [
        ("motorCommand", "applied"),
        ("applied", "applied"),
        ("safetyViolation", "outcome"),
        ("object_poses", "task"),
        ("proprioception", "state"),
        ("frame", "contract"),
        ("control_dt", "identity"),
    ],
)
def test_detect_changed_native_receipts(take, field, category):
    root, _, bundle = take
    with ZipFile(bundle) as source, ZipFile(root / "altered.zip", "w") as dest:
        for name in source.namelist():
            data = source.read(name)
            if name == "manifest.json" and category == "identity":
                manifest = json.loads(data)
                manifest["identity"]["verifiedReset"][field] += 1
                data = json.dumps(manifest).encode()
            if name == "steps.jsonl":
                rows = [json.loads(line) for line in data.splitlines()]
                receipt = next(r for r in rows if r["kind"] == "result")
                if field == "motorCommand":
                    receipt["applied"][field][0] += 0.2
                elif field == "applied":
                    del receipt[field]
                elif category == "task":
                    next(iter(receipt["after"][field].values()))[0] += 0.05
                elif category == "state":
                    receipt["after"][field][0] += 0.1
                elif category == "contract":
                    intent = next(r for r in rows if r["kind"] == "intent")
                    del intent["action"][field]
                elif category == "outcome":
                    receipt["outcome"][field] = True
                data = "".join(json.dumps(r) + "\n" for r in rows).encode()
            dest.writestr(name, data)
    failure = verify_take(root / "altered.zip", detailed=True)
    assert not failure["matched"]
    assert failure["checks"][category] == "mismatch"
    assert failure["step"] == (0 if category == "identity" else 1)
    assert field in failure["field"]


def test_training_export_and_series_use_confirmed_states(take):
    import numpy as np

    from alpha_gym.baselines import AlphaGymDataset
    from alpha_gym.recording.export import export_episode, load_episode

    root, take_id, bundle = take
    with ZipFile(bundle) as archive:
        from alpha_gym.envs.cases import Case

        request = json.loads(archive.read("case.jsonl"))
        assert Case.from_record(request) == Case("playground.franka", "free_play", seed=1)
    report = verify_take(bundle, detailed=True)
    assert report["verifiedSteps"] == 2 and set(report["checks"].values()) == {"matched"}
    episode = load_episode(bundle)
    first = replay_take.load_take_step(root, take_id, 1)
    detail = replay_take.load_take(root, take_id)
    assert detail["summary"]["sources"] == ["agent", "native"]
    assert detail["summary"]["instruction"] == "Go up"
    assert detail["series"]["steps"] == [0, 1, 2]
    z = next(c for c in detail["series"]["channels"] if c["label"] == "Left EE Z")
    assert z["target"][0] is None
    assert z["target"][1] == pytest.approx(z["actual"][0] + 0.004)
    assert z["actual"][1] == first["after"]["robotStates"]["left"]["ee_pose_wxyz"][2]
    np.testing.assert_array_equal(episode.qpos[0], detail["initial"]["proprioception"])
    np.testing.assert_array_equal(episode.action[0], first["action"]["values"])
    np.testing.assert_array_equal(episode.extras["motor_command"][0], first["applied"]["motorCommand"])
    assert episode.extras["source"].tolist() == ["agent", "native"]
    assert episode.extras["instruction"].tolist() == ["Go up", ""]
    assert episode.timestamps[1] > episode.timestamps[0] == 0
    camera = detail["frames"][0]["camera"]
    export_episode(bundle, root / "episode.npz", camera=camera)
    with np.load(root / "episode.npz", allow_pickle=False) as npz:
        assert npz[f"{camera}.available"].tolist() == [True, False]
        assert npz[f"{camera}.rgb"][0].any() and not npz[f"{camera}.rgb"][1].any()
        assert json.loads(str(npz["metadata"]))["takeId"] == take_id
    export_episode(bundle, root / "dataset", dataset=True)
    loaded = AlphaGymDataset.load(root / "dataset").episodes[0]
    assert loaded.extras["source"].tolist() == ["agent", "native"]
    np.testing.assert_allclose(loaded.action, episode.action)
    np.testing.assert_allclose(loaded.qpos, episode.qpos)


def test_partial_export_requires_opt_in_and_drops_uncertain_tail(take):
    from alpha_gym.recording.export import load_episode

    root, _, bundle = take
    with ZipFile(bundle) as source, ZipFile(root / "partial.zip", "w") as dest:
        manifest = json.loads(source.read("manifest.json"))
        manifest.update(state="partial", steps=1)
        dest.writestr("manifest.json", json.dumps(manifest))
        rows = [json.loads(line) for line in source.read("steps.jsonl").splitlines()]
        prefix = [r for r in rows if r.get("step", 0) < 2 or r["kind"] == "intent"]
        prefix = [r for r in prefix if r["kind"] != "finish"]
        prefix.append({"kind": "uncertain", "step": 2})
        dest.writestr("steps.jsonl", "".join(json.dumps(r) + "\n" for r in prefix))
    with pytest.raises(ValueError, match="Partial"):
        load_episode(root / "partial.zip")
    assert load_episode(root / "partial.zip", allow_partial=True).length == 1
    assert verify_take(root / "partial.zip") == {"matched": True, "verifiedSteps": 1, "partial": True}


def test_verify_cli_outputs_only_json(take):
    _, _, bundle = take
    replay = subprocess.run(
        [sys.executable, "-m", "alpha_gym.recording.verify", str(bundle)], capture_output=True, check=True
    )
    assert json.loads(replay.stdout)["verifiedSteps"] == 2


def test_historical_transfer_alternates_cartesian_force_and_rate_limited_joints(tmp_path):
    pytest.importorskip("pybullet")
    from alpha_gym.recording.export import load_episode
    from alpha_gym.recording.receipts import applied_action
    from alpha_gym.simulations.controllers import JointTarget, cartesian_with_forces, joint_command
    from alpha_gym.simulations.pybullet.action import hold_action

    take_id = "d" * 32
    session = EnvSession("playground.franka", "block_transfer", {"seed": 0})
    try:
        journal = replay_take.TakeJournal(
            tmp_path,
            take_id,
            identity={"envId": session.env_id, "taskId": session.task_id, "verifiedReset": {"seed": 0}},
            initial=session.measured_state(),
            action_spec=session.action_spec(),
        )
        forces = {"left": 18.0, "right": 22.0}
        cartesian = cartesian_with_forces(hold_action(), forces)
        joint = joint_command(
            {
                name: JointTarget("position", session.env.robot_state(name)["qpos"], 0.08, force)
                for name, force in forces.items()
            }
        )
        for command, parameters in [(cartesian, {}), (joint, {"rate_scale": 0.35})]:
            action = {
                "contract": command.contract,
                "frame": command.frame,
                "shape": command.values.shape,
                "values": command.values,
                "dtype": "float64",
                "parameters": parameters,
            }
            index = journal.before_step(action, source="agent", before=session.measured_state())
            result = session.env.replay_transfer_tick(command, rate_scale=parameters.get("rate_scale", 1.0))
            session.observation, session.reward, session.terminated, session.truncated, session.info = result
            applied = applied_action(session.info, command.contract, command.frame)
            # The historical journal only stored the executed action.
            applied.pop("motorCommand", None)
            applied.pop("motorContract", None)
            journal.after_step(
                index, after=session.measured_state(), applied=applied, outcome=session.episode()
            )
        journal.finish("saved")
    finally:
        session.close()

    bundle = tmp_path / "legacy.zip"
    replay_take.export_take(tmp_path, take_id, bundle)
    reviewed = replay_take.load_take(tmp_path, take_id)
    assert not reviewed["singleContract"]
    channels = {row["label"]: row for row in reviewed["series"]["channels"]}
    assert channels["Right gripper"]["target"] == [None, 0.08, 0.08]
    assert channels["Right joint 1"]["target"] == [None, None, joint.values[9]]
    report = verify_take(bundle, detailed=True)
    assert report["matched"] and report["verifiedSteps"] == 2
    assert report["checks"]["applied"] == "partial"
    with pytest.raises(ValueError, match="mix action contracts"):
        load_episode(bundle)
