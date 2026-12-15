from math import cos, sin
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.envs import ActionSpec
from alpha_gym.simulations.isaac.autolife import DOF_NAMES
from alpha_gym.simulations.pybullet.action import compose_world_delta, decode_action
from tools.replay_agent_skills import AgentTrajectory, trajectory_controls
from tools.replay_env_controls import AUTOLIFE, FRANKA, CommandError, NativeControls


def test_franka_waypoints_interpolate_world_pose_and_gripper_width():
    poses = {
        "left": np.array([0.3, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0]),
        "right": np.array([-0.3, -0.1, 0.2, 1.0, 0.0, 0.0, 0.0]),
    }
    widths = {"left": 0.08, "right": 0.05}
    env = SimpleNamespace(
        action_spec=ActionSpec(FRANKA, (14,), "float64", "world"),
        robot_state=lambda arm: {"ee_pose_wxyz": poses[arm], "gripper_width_m": widths[arm]},
    )
    session = SimpleNamespace(env=env, terminated=False, truncated=False)
    actions = []
    phases = []

    def execute(values, *, hold=False):
        actions.append((values.copy(), hold))
        for arm in poses:
            command = decode_action(values).arm(arm)
            poses[arm] = compose_world_delta(poses[arm], command, 1.0)
            widths[arm] = command.gripper_width_m

    trajectory = AgentTrajectory(session, execute, phases.append)
    angle = 0.12
    orientation = [cos(angle / 2), 0.0, 0.0, sin(angle / 2)]
    plan = trajectory.prepare(
        {
            "waypoints": [
                {
                    "ticks": 3,
                    "arms": {"left": {"position_m": [0.3, 0.1, 0.23], "orientation_wxyz": orientation}},
                    "grippers": {"left": {"width_m": 0.02}},
                },
                {"ticks": 1},
            ],
        }
    )
    assert not actions
    result = trajectory.run(plan)
    assert result["status"] == "completed"
    assert result["tracking"]["executedTicks"] == 4
    assert phases == ["waypoint_1_of_2", "waypoint_2_of_2"]
    np.testing.assert_allclose([values[2] for values, _ in actions], [0.01, 0.01, 0.01, 0.0], atol=1e-9)
    np.testing.assert_allclose([values[5] for values, _ in actions], [0.04, 0.04, 0.04, 0.0], atol=1e-9)
    np.testing.assert_allclose([values[6] for values, _ in actions], [0.06, 0.04, 0.02, 0.02])
    np.testing.assert_allclose([values[7:] for values, _ in actions], [[0] * 6 + [0.05]] * 4, atol=1e-9)
    assert [hold for _, hold in actions] == [False, False, False, True]
    assert widths == {"left": 0.02, "right": 0.05}
    np.testing.assert_allclose(poses["left"], [0.3, 0.1, 0.23, *orientation], atol=1e-9)


def _autolife():
    count = len(DOF_NAMES)
    spec = ActionSpec(
        AUTOLIFE,
        (count * 2,),
        "float64",
        "joint",
        low=np.full(count * 2, -3.0),
        high=np.full(count * 2, 3.0),
    )
    initial = np.zeros(count)
    initial[2] = np.pi / 2
    session = SimpleNamespace(
        env=SimpleNamespace(action_spec=spec),
        controls=NativeControls(AUTOLIFE),
        observation={"proprioception": {"qpos": initial}},
        terminated=False,
        truncated=False,
    )
    return session


def test_autolife_base_arm_and_gripper_share_the_same_native_ticks():
    session = _autolife()
    executed = []
    phases = []

    def execute(action):
        executed.append(action.copy())
        session.observation["proprioception"]["qpos"] = action[: len(DOF_NAMES)].copy()

    trajectory = AgentTrajectory(session, execute, phases.append)
    shoulder = "Joint_Left_Shoulder_Inner"
    gripper = "Joint_Right_Gripper"
    controls = trajectory_controls(session)
    assert controls["arms"]["left"][shoulder]["lowRad"] == -3.0
    assert controls["grippers"]["right"][gripper]["positionRad"] == 0.0
    trajectory.run(
        trajectory.prepare(
            {
                "waypoints": [
                    {
                        "ticks": 2,
                        "base": {"forward_m": 0.06},
                        "arms": {"left": {"joints_rad": {shoulder: 0.3}}},
                        "grippers": {"right": {"joints_rad": {gripper: 0.05}}},
                    },
                    {"ticks": 2, "base": {"left_m": 0.02, "yaw_rad": 0.2}},
                ],
            }
        )
    )
    assert len(executed) == 4
    assert phases == ["waypoint_1_of_2", "waypoint_2_of_2"]
    values = np.asarray(executed)
    np.testing.assert_allclose(values[:, 0], [0, 0, -0.01, -0.02], atol=1e-9)
    np.testing.assert_allclose(values[:, 1], [0.03, 0.06, 0.06, 0.06])
    np.testing.assert_allclose(values[:, 2], np.pi / 2 + np.array([0.0, 0.0, 0.1, 0.2]))
    np.testing.assert_allclose(values[:, DOF_NAMES.index(shoulder)], [0.15, 0.3, 0.3, 0.3])
    np.testing.assert_allclose(values[:, DOF_NAMES.index(gripper)], [0.025, 0.05, 0.05, 0.05])
    np.testing.assert_array_equal(values[:, len(DOF_NAMES) :], 0)


def test_accepted_ticks_without_motion_report_tracking_error():
    session = _autolife()
    trajectory = AgentTrajectory(session, lambda _: None, lambda _: None)
    plan = trajectory.prepare({"waypoints": [{"ticks": 3, "base": {"forward_m": 0.05}}]})
    result = trajectory.run(plan)
    assert result["status"] == "incomplete"
    assert result["tracking"]["endpointError"]["basePositionM"] == pytest.approx(0.05)
    assert not result["tracking"]["withinTolerance"]

    def end_episode(_):
        session.truncated = True

    trajectory.execute = end_episode
    result = trajectory.run(plan)
    assert result["status"] == "truncated"
    assert result["tracking"]["plannedTicks"] == 3
    assert result["tracking"]["executedTicks"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"ticks": 0},
        {"ticks": True},
        {"ticks": 1, "base": {"forward_m": float("nan")}},
        {"ticks": 1, "arms": {"right": {"joints_rad": {"Joint_Left_Shoulder_Inner": 0.2}}}},
        {"ticks": 1, "arms": {"left": {"joints_rad": {"Joint_Left_Shoulder_Inner": 3.1}}}},
        {"ticks": 180},
    ],
)
def test_invalid_later_waypoint_rejects_the_whole_trajectory(bad):
    trajectory = AgentTrajectory(
        _autolife(), lambda _: pytest.fail("Invalid plan dispatched a tick"), lambda _: None
    )
    with pytest.raises(CommandError):
        trajectory.prepare({"waypoints": [{"ticks": 100}, bad]})


def test_return_to_start_cannot_hide_a_missed_waypoint():
    session = _autolife()
    trajectory = AgentTrajectory(session, lambda _: None, lambda _: None)
    trajectory_result = trajectory.run(
        trajectory.prepare(
            {
                "waypoints": [
                    {"ticks": 3, "base": {"forward_m": 0.05}},
                    {"ticks": 3, "base": {"forward_m": -0.05}},
                ]
            }
        )
    )
    assert trajectory_result["status"] == "incomplete"
    tracking = trajectory_result["tracking"]
    assert tracking["firstMissedWaypoint"] == 1
    assert tracking["executedTicks"] == 3 and tracking["plannedTicks"] == 6
    assert tracking["waypoints"][0]["endpointError"]["basePositionM"] == pytest.approx(0.05)


def test_only_intermediate_targets_can_pass_through_and_motion_stalls_are_bounded():
    trajectory = AgentTrajectory(_autolife(), lambda _: None, lambda _: None)
    with pytest.raises(CommandError, match="intermediate"):
        trajectory.prepare({"waypoints": [{"ticks": 1, "pass_through": True}]})
    stalled = trajectory.run(trajectory.prepare({"waypoints": [{"ticks": 60, "base": {"forward_m": 0.05}}]}))
    assert stalled["status"] == "incomplete"
    assert stalled["tracking"]["executedTicks"] < 60
    result = trajectory.run(
        trajectory.prepare(
            {
                "waypoints": [
                    {"ticks": 3, "pass_through": True, "base": {"forward_m": 0.05}},
                    {"ticks": 3, "base": {"forward_m": -0.05}},
                ]
            }
        )
    )
    assert result["status"] == "completed"
    assert [row["withinTolerance"] for row in result["tracking"]["waypoints"]] == [False, True]


def test_native_trajectory_rate_limits_are_checked_before_admission():
    session = _autolife()
    session.control_dt = 0.01
    trajectory = AgentTrajectory(session, lambda _: None, lambda _: None)
    with pytest.raises(CommandError, match="per-tick"):
        trajectory.prepare({"waypoints": [{"ticks": 1, "base": {"forward_m": 0.05}}]})

    session.env.action_spec = ActionSpec(FRANKA, (14,), "float64", "world")
    session.env.robot_state = lambda _: {"ee_pose_wxyz": [0, 0, 0.1, 1, 0, 0, 0], "gripper_width_m": 0.08}
    trajectory = AgentTrajectory(session, lambda _: None, lambda _: None)
    with pytest.raises(CommandError, match="per-tick"):
        trajectory.prepare(
            {
                "waypoints": [
                    {"ticks": 1, "arms": {"left": {"position_m": [0, 0, 0.2]}}},
                    {"ticks": 1, "arms": {"left": {"position_m": [0, 0, 0.1]}}},
                    {"ticks": 10},
                ]
            }
        )
