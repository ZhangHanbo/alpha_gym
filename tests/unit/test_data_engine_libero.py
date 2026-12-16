"""Training reset and normal-tool boundaries without a simulator."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import Case, resolve_case
from alpha_gym.benchmarks.libero_classic import adapter as classic
from alpha_gym.data_engine.harness.adapters.libero import Libero
from alpha_gym.data_engine.harness.adapters.libero_rgb import VERSION
from alpha_gym.data_engine.privileged.libero import _matches, audit
from alpha_gym.data_engine.privileged.libero_fit import _instances


@pytest.mark.parametrize(
    "env, task", [("libero_classic", "libero_goal/0"), ("libero_pro", "libero_goal_swap/8")]
)
def test_seeded_cases_have_no_saved_state_or_protocol(env, task):
    case = resolve_case(env, task=task, init_mode="seeded", seed=320000)
    assert case.instance is case.protocol_id is None
    assert case.options == {"init_mode": "seeded"} and case.seed == 320000
    assert Case.from_record(case.record()) == case
    assert "instance" not in case.native()[2]
    with pytest.raises(ValueError, match="Invalid instance"):
        resolve_case(env, task=task, init_mode="seeded", instance=0)
    with pytest.raises(ValueError, match="outside"):
        resolve_case(env + "/v1", task=task, init_mode="seeded")
    saved = resolve_case(env, task=task)
    assert saved.instance == 0
    assert saved.record() == resolve_case(env, task=task, init_mode="saved").record()
    assert not audit(SimpleNamespace(case=saved))["safe"]


def test_classic_seeded_never_applies_an_archive(monkeypatch, tmp_path):
    task = SimpleNamespace(
        language="open", problem_folder="goal", bddl_file="fixture", init_states_file="saved"
    )
    entry = SimpleNamespace(n_tasks=1, get_task=lambda _: task)
    monkeypatch.setattr(classic, "_runtime", lambda *_: ({"libero_goal": lambda: entry}, tmp_path, {}))
    monkeypatch.setattr(classic, "_init_table", lambda *_: pytest.fail("loaded a frozen state"))

    def check_files(edition, task_id, bddl, archive):
        assert archive is None
        return dict(label="open", revision=classic.REVISION, bddl_sha256="abc")

    monkeypatch.setattr(classic, "check_files", check_files)
    identity, _, state, _ = classic._resolve(task="libero_goal/0", init_mode="seeded")
    assert state is identity["initial_state_index"] is identity["initial_state_sha256"] is None
    with pytest.raises(ValueError, match="seeded"):
        classic._resolve(task="libero_goal/0", init_mode="seeded", instance=0)


def test_hidden_archive_matching_requires_same_row_and_ignores_order():
    states = np.array([[0.09, 0.15, 0.25, 0.28], [0.05, 0.07, 0.12, 0.19]])
    assert _matches([(0.25, 0.28), (0.0909, 0.15)], states)
    assert not _matches([(0.25, 0.28), (0.05, 0.07)], states)
    assert not _matches([(0.25, 0.28), (0.093, 0.15)], states)


def test_fit_seeds_disjoint_from_all_pilot_roles():
    fit = [seed for edition in ("classic", "pro") for task, seed in _instances(edition)]
    held = {320000 + edition * 1000 + index for edition in range(4) for index in range(28)}
    assert len(set(fit)) == len(fit) == 256
    assert held.isdisjoint(fit)


def test_monocular_location_depends_only_on_rgb_and_rejects_ambiguity():
    pytest.importorskip("scipy")

    class PublicImage(dict):
        def __getitem__(self, key):
            assert key == "rgb"
            return super().__getitem__(key)

    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    frame = PublicImage(rgb=rgb)
    ctx = SimpleNamespace(profile="benchmark_rgb", obs={"cameras": {"agentview": frame}})
    tools = Libero(ctx)
    assert tools.locate("bowl")["status"] == "uncertain"
    rgb[60:71, 50:66] = [111, 114, 115]
    a = tools.locate("bowl")
    assert a["status"] == "success" and a["method"] == VERSION and len(a["weights_sha256"]) == 64
    frame.update(depth=np.zeros((128, 128)), intrinsics=np.eye(3), ground_truth=[4, 5])
    assert tools.locate("bowl") == a
    rgb[60:71, 78:94] = [111, 114, 115]
    assert tools.locate("bowl")["reason"] == "ambiguous_components"
    rgb[60:71, 50:66] = 0
    assert tools.locate("bowl")["position"] != a["position"]


def test_segment_selection_and_sensor_failures_do_not_step():
    ctx = SimpleNamespace(profile="robot_rgbd", obs={"cameras": {"agentview": {}}})
    tools = Libero(ctx)
    assert tools.locate("plate")["status"] == "uncertain"
    ctx.has = lambda name: name == "segment"

    def segment(name, **args):
        assert name == "segment" and args == dict(camera="agentview", prompt="plate")
        return dict(status="success", masks=np.zeros((2, 128, 128)), scores=[0.96, 0.95])

    ctx.call = segment
    assert tools.locate("plate", use_segment=True)["reason"] == "ambiguous_masks"
    ctx.profile = "benchmark_rgb"
    assert tools.locate("plate", use_segment=True)["status"] == "unsupported"


def test_invalid_servo_requests_are_refused_without_motion():
    pytest.importorskip("scipy")
    tools = Libero(SimpleNamespace())
    assert tools.move_to_pose([1, np.nan, 2], [0, 0, 1, 0])["status"] == "refused"
    assert tools.move_to_pose([1, 2, 3], [0, 0, 0, 0])["status"] == "refused"
    assert tools.move_to_pose([1, 2, 3], [1, 0, 0, 0], max_steps=100)["status"] == "refused"
