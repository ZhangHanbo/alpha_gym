"""R1Pro frame checks and failure injection without an Isaac installation."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.adapters.r1pro_kinematics import forward, limits, solve
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.privileged import radio
from alpha_gym.data_engine.tasks.production import production_row

_TRUNK = [1.023, -1.449, -0.470, 0.0]


@pytest.mark.parametrize("side,factor", [("left", 1), ("right", -1)])
def test_measured_robot_frame_and_inverse(side, factor):
    # Millimetre-rounded stock R1Pro home pose, in base-relative coordinates.
    home = np.zeros(7)
    xyz, axis = forward(_TRUNK, home, side)
    np.testing.assert_allclose(xyz, [0.121, factor * 0.252, 0.438], atol=0.001)
    np.testing.assert_allclose(axis, [-0.044, 0, -0.999], atol=0.001)
    target = np.array([0.65, factor * 0.12, 0.81])
    direction = [0.8, 0, -0.6]
    goal = solve(_TRUNK, home, side, target, direction=direction, tip=True)
    assert goal is not None
    lo, hi = limits(side)
    assert np.all((lo <= goal) & (goal <= hi))
    p, axis = forward(_TRUNK, goal, side)
    np.testing.assert_allclose(p + 0.018 * axis, target, atol=0.003)
    assert axis @ direction > 0.91
    assert solve(_TRUNK, home, side, [2, 0, 0]) is None
    with pytest.raises(ValueError):
        solve(_TRUNK, home, side, target, direction=[np.nan, 0, -1])


class Bench:
    """A deterministic kinematic plant with no switch state or success flag."""

    def __init__(self):
        state = np.zeros(61)
        state[53:57] = _TRUNK
        self.toolset = "r1pro_toggle"
        self.profile = "robot_rgbd"
        self.env_id = "behavior_1k"
        self.tick = 0
        self.actions = []
        self.stalled = False
        self.mobile_spec = {
            "contract": "mobile_cartesian_delta/v1",
            "control_dt": 1 / 30,
            "gripper_polarity": 1,
            "arms": {arm: dict(open_width_m=0.1, closed_width_m=0.0) for arm in ("left", "right")},
        }
        self.rgb = np.zeros((100, 100, 3), np.uint8)
        self.rgb[45:55, 45:55, 0] = 220
        self.camera = dict(
            frame="base",
            rgb=self.rgb,
            intrinsics=np.array([[140, 0, 50], [0, 140, 50], [0, 0, 1]]),
            extrinsics=np.array(
                [[0, -0.6, 0.8, 0.09], [-1, 0, 0, 0.12], [0, -0.8, -0.6, 1.23], [0, 0, 0, 1]]
            ),
            depth=np.full((100, 100), 0.70),
        )
        self.obs = dict(proprioception=state, cameras={"head": self.camera}, instruction="Turn on the radio.")
        self.update()

    def update(self):
        p = self.obs["proprioception"]
        for offset, side in [(0, "left"), (25, "right")]:
            p[17 + offset : 20 + offset] = forward(p[53:57], p[3 + offset : 10 + offset], side)[0]

    def call(self, tool, **kwargs):
        return Mobile(self).execute(tool, **kwargs)

    def step(self, action):
        assert np.isfinite(action).all() and action.shape == (23,)
        self.tick += 1
        self.actions.append(action)
        if not self.stalled:
            state = self.obs["proprioception"]
            state[3:10] = action[7:14]
            state[28:35] = action[15:22]
            self.update()
        return self.obs


def test_toggle_toolset_requires_its_own_contract():
    assert "press" in registry("behavior_1k", "robot_rgbd", toolset="r1pro_toggle")
    assert "press" not in registry("behavior_1k", "robot_rgbd")
    for env, profile in [("behavior_1k", "benchmark_rgb"), ("robocasa365", "robot_rgbd")]:
        with pytest.raises(ValueError, match="onboard"):
            registry(env, profile, toolset="r1pro_toggle")


def test_visual_toggle_ambiguity_missing_depth_and_invalid_calibration():
    bench = Bench()
    guess = bench.call("locate")
    np.testing.assert_allclose(guess["position"], [0.65, 0.12, 0.81], atol=1e-5)
    bench.rgb[45:55, 63:73, 0] = 220
    assert bench.call("press")["reason"] == "ambiguous_button"
    bench.camera["depth"][:] = np.nan
    assert bench.call("press")["reason"] == "missing_button"
    bench.camera["intrinsics"] = np.zeros((3, 3))
    assert bench.call("press")["reason"] == "invalid_camera_calibration"
    del bench.camera["depth"]
    assert bench.call("press")["status"] == "unsupported"
    assert not bench.actions


def test_press_does_not_perpetually_move_or_claim_switch_success():
    bench = Bench()
    result = bench.call("press")
    assert result["reason"] == "switch_effect_unconfirmed"
    assert 10 < bench.tick < 200
    assert all(action[14] < 0 for action in bench.actions[-7:])
    stalled = Bench()
    stalled.stalled = True
    assert stalled.call("press")["reason"] == "pose_not_reached"
    assert stalled.tick <= 16
    mismatch = Bench()
    mismatch.obs["proprioception"][17] += 0.02
    assert mismatch.call("press")["reason"] == "unexpected_hand_frame"
    assert not mismatch.actions


def test_radio_stream_drops_full_world_after_reset_and_remains_bound_to_case():
    case = validate(production_row("behavior_1k/turning_on_radio", 0))

    def link(x):
        return SimpleNamespace(get_position_orientation=lambda: ([x, 0, 1], [0, 0, 0, 1]))

    receiver = link(0.72)
    toggle = SimpleNamespace(marker=link(0.65), get_value=lambda: False)
    receiver.states = {type("ToggledOn", (), {}): toggle}
    robot = link(0)
    robot.finger_links = {k: [link(0.13), link(0.16)] for k in ("left", "right")}
    accessor = SimpleNamespace(object_scope={"radio_receiver.n.01_1": receiver}, robot=robot)

    def dump(*, serialized):
        assert serialized and tick == 0
        return np.arange(1500, dtype=float)

    identity = dict(task=case.task_id, split=case.split, instance=case.instance)
    episode = SimpleNamespace(
        case=SimpleNamespace(**identity, identity=lambda: identity),
        clock=lambda: (tick, tick * 4, tick / 30),
        og=SimpleNamespace(sim=SimpleNamespace(dump_state=dump)),
        evaluator=SimpleNamespace(instance_eval_states=[SimpleNamespace(env_accessor=accessor)]),
    )
    for tick in (0, 1, 2):
        raw = radio.snapshot(episode)
        world = radio.validate(case, dict(training_snapshot=raw, control_step=tick))
        if tick == 0:
            assert world["serialized"].nbytes == 32
        else:
            assert "serialized" not in world
            assert world["fingers"]["left"].shape == (2, 3)
        with pytest.raises(ValueError, match="stale"):
            radio.validate(case, dict(training_snapshot=raw, control_step=tick + 1))
    assert not radio.routes({**world, "on": True})
    assert len(radio.routes(world)) == 2


def test_official_reset_unknown_requires_the_bound_inactive_training_sensor(monkeypatch):
    from alpha_gym.data_engine.tasks import qualification

    case = validate(production_row("behavior_1k/turning_on_radio", 0))
    identity = dict(task=case.task_id, split=case.split, instance=case.instance)
    snapshot = dict(
        schema=radio.SCHEMA,
        case=identity,
        step=0,
        on=False,
        radio=[0.7, 0, 1],
        button=[0.65, 0, 1],
        base=[0, 0, 0],
        serialized=np.zeros(32, dtype="u1"),
    )
    info = dict(success=None, control_step=0, training_snapshot=snapshot)
    env = SimpleNamespace(case=case, _backend=None)
    run = SimpleNamespace(env=env, reset=lambda: ({}, info))
    observation = dict(
        instruction="Turn on the radio.", cameras={"head": {"rgb": np.zeros((10, 10, 3), "u1")}}
    )
    monkeypatch.setattr(qualification, "sensors", lambda *_: (observation, {}))
    obs, check = qualification._reset(run)
    assert obs is observation and check["safe"] and check["scope"] == "train_radio"
    assert info["success"] is None
    for update in (dict(on=True), dict(case={**identity, "split": "public_test"}), dict(step=1), dict(on=0)):
        info["training_snapshot"] = {**snapshot, **update}
        with pytest.raises(ValueError):
            qualification._reset(run)
    info.pop("training_snapshot")
    with pytest.raises(ValueError):
        qualification._reset(run)


class StereoBench(Bench):
    """Render a stationary sphere under actual integrated speeds, not requested displacement."""

    def __init__(self):
        super().__init__()
        self.toolset = "r1pro_stereo"
        self.profile = "benchmark_rgb"
        self.camera = {"rgb": np.zeros((720, 720, 3), dtype=np.uint8)}
        self.obs["cameras"] = {"head": self.camera}
        self.origin = np.zeros(3)
        self.target = np.array([0.65, 0.19, 0.81])
        self.motion = True
        self.trace = []
        self.render()

    def render(self):
        # Independent, rounded home extrinsics and stock optical projection.
        offset = self.target - self.origin - [0.23847, 0.0, 1.39249]
        x, y, z = [
            -offset[1],
            -0.38306 * offset[0] - 0.92372 * offset[2],
            0.92372 * offset[0] - 0.38306 * offset[2],
        ]
        i, j = np.ogrid[:720, :720]
        disk = (i + 0.5 - 360.0 - 306 * y / z) ** 2 + (j + 0.5 - 360.0 - 306 * x / z) ** 2 <= (
            306 * 0.02 / z
        ) ** 2
        rgb = self.camera["rgb"]
        rgb[:] = 0
        rgb[disk, 0] = 234

    def step(self, action):
        obs = super().step(action)
        velocity = action[:3] * np.array([0.75, 0.75, 1.0]) if self.motion else np.zeros(3)
        obs["proprioception"][:3] = velocity
        self.origin[:2] += velocity[:2] * self.mobile_spec["control_dt"]
        self.render()
        return obs

    def call(self, tool, **kwargs):
        self.trace.append(tool)
        return super().call(tool, **kwargs)


def test_bearing_baseline_second_rgb_and_press():
    from alpha_gym.data_engine.harness.adapters.r1pro_stereo import acquire
    from alpha_gym.data_engine.planning.regression import programs
    from alpha_gym.data_engine.rua.context import check_public
    from alpha_gym.data_engine.rua.coverage import bindings

    bench = StereoBench()
    specs = registry(bench.env_id, bench.profile, toolset=bench.toolset)
    assert "press" in specs and "back_project" not in specs
    assert any(p.calls == ("press",) for p in programs("activated", bench.profile, specs, {}))
    assert "benchmark_rgb" in bindings("behavior_1k/turning_on_radio")[1]
    with pytest.raises(ValueError, match="onboard"):
        registry(bench.env_id, "robot_rgbd", toolset=bench.toolset)
    out = acquire(bench)
    check_public(out, bench.profile)
    assert bench.trace == ["locate", "move_base", "locate"]
    assert bench.origin[1] < 0.12 and out["status"] == "success"
    center = np.array(out["position"]) + 0.02 * np.array(out["direction"])
    np.testing.assert_allclose(center, bench.target - bench.origin, atol=0.003)
    assert out["observation_step"] == bench.tick
    fresh = StereoBench()
    receipt = fresh.call("press")
    assert receipt["reason"] == "switch_effect_unconfirmed"
    assert 10 < len(fresh.actions) < 220 and "move_to_pose" in fresh.trace


def test_rgb_stereo_faults_do_not_advance_to_arm_motion():
    bench = StereoBench()
    bench.camera["depth"] = np.ones((720, 720))
    assert bench.call("press")["status"] == "unsupported"
    del bench.camera["depth"]
    bench.camera["rgb"][150:170, 150:170, 0] = 245
    assert bench.call("press")["reason"] == "ambiguous_button"
    bench.camera["rgb"][:] = 0
    assert bench.call("press")["reason"] == "missing_button"
    assert not bench.actions
    bench.render()
    ref = bench.call("locate")["bearing"]
    assert bench.call("locate", reference=ref, odometry=[0, 0.12, 0])["reason"] == "expired_button_estimate"
    bench.tick += 1
    for motion, reason in [
        ([0, 0.12, 0], "insufficient_parallax"),
        ([0, 0.01, 0], "insufficient_lateral_baseline"),
        ([0, np.nan, 0], "invalid_bearing"),
    ]:
        assert bench.call("locate", reference=ref, odometry=motion)["reason"] == reason
    bench.motion = False
    assert bench.call("press")["reason"] == "base_stalled"
    assert "move_to_pose" not in bench.trace


def test_bearing_uses_yaw_and_rejects_skew():
    from alpha_gym.data_engine.harness.adapters.r1pro_stereo import _point

    point = np.array([0.64, 0.24, 0.79])
    origin = np.array([0.22, 0.0, 1.34])
    yaw = 0.038
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    dx = np.array([0.004, -0.12, 0])

    def view(point, step):
        return dict(
            ray=((point - origin) / 0.65).tolist(), origin=origin.tolist(), span=0.05, observation_step=step
        )

    initial = view(point, 0)
    target = rotation.T @ (point - dx)
    final = view(target, 13)
    motion = [*dx[:2], yaw]
    hit = _point(initial, final, motion)
    np.testing.assert_allclose(
        np.asarray(hit["position"]) + 0.01625 * np.asarray(hit["direction"]), target, atol=1.0e-6
    )
    with pytest.raises(ValueError, match="inconsistent_bearings"):
        _point(initial, view(target + [0, 0, 0.06], 13), motion)
    with pytest.raises(ValueError, match="inconsistent_button_size"):
        _point(initial, {**final, "span": 0.09}, motion)
