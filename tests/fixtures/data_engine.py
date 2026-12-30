"""Tiny recorded trajectories shared by the catalog and browser suites."""

import numpy as np

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.recording import Recorder
from alpha_gym.data_engine.recording.trace import SCHEMA, TraceRecorder
from alpha_gym.data_engine.util import digest, write


def record_episode(path, profile="robot_rgbd", *, masks=False):
    row = example(3, 0)
    write(path / "metadata.json", dict(schema="alpha_gym.tamp/v1", row=row, phase="pilot", profile=profile))
    write(path / "audit.json", dict(physical_digest="reset", fingerprint="layout", safe=True))
    r = Recorder(path, profile, ActionSpec("test", (7,), "float32", "world"))
    write(r.private / "reset.json", dict(control_dt=0.05, hidden="private-reset"))
    specs = dict(
        providers={},
        tools=[dict(name=t, capabilities=["libero_classic", profile]) for t in ("carry", "segment")],
    )
    program = dict(profile=profile, registry_digest=digest(specs))
    write(r.public / "program.json", program)
    write(r.public / "tools.json", dict(contract="test", **specs))
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0, 1] = 255
    cameras = {"agentview": {"rgb": rgb}, "robot0_eye_in_hand": {"rgb": rgb.copy()}}
    prop = dict(
        robot0_joint_pos=[0] * 7, robot0_eef_pos=[0] * 3, robot0_eef_quat=[0] * 4, robot0_gripper_qpos=[0, 0]
    )
    obs = dict(instruction="Move the bowl", proprioception=prop, cameras=cameras)
    cal = {
        camera: dict(
            depth=np.array([[2, 7, np.nan], [0, -1, 3]], dtype=np.float32),
            depth_valid=np.array([[1, 0, 1], [1, 1, 1]], dtype=bool),
            intrinsics=np.eye(3),
            extrinsics=np.eye(4),
            frame="world",
        )
        for camera in cameras
    }
    r.observe(obs, cal, dict(secret="private-world"), dict(sim_time=0))
    call: dict = dict(
        call_id="a",
        caller="agent",
        parent_call_id=None,
        observation_step=0,
        start_step=0,
        tool="carry",
        version="1.0",
        arguments={},
    )
    r.begin(call)
    if masks:
        r.begin(
            dict(
                call,
                call_id="b",
                parent_call_id="a",
                caller="provider",
                tool="segment",
                arguments=dict(camera="agentview", prompt="bowl"),
            )
        )
        r.end(
            dict(
                call_id="b",
                end_step=0,
                steps_executed=0,
                result=dict(
                    status="success",
                    masks=[rgb[:, :, 1] > 0, rgb[:, :, 1] == 0],
                    scores=[0.9, 0.3],
                    boxes=[[0, 0, 1, 1], [0, 0, 3, 2]],
                ),
            )
        )
    for i in range(2):
        r.command("a", np.arange(7) / 10)
        info = dict(sim_time=(i + 1) * 0.05, success=i == 1)
        r.observe(obs, cal, dict(secret="private-world"), info)
        r.confirm(info, i, i == 1, False)
    r.end(dict(call_id="a", end_step=2, steps_executed=2, result=dict(status="success", selected_mask=1)))
    r.seal(
        dict(
            case=row["id"],
            profile=profile,
            qualified=True,
            success=True,
            phase="pilot",
            program=digest(program),
            reset="reset",
            status="episode_boundary",
        )
    )


def record_branch(path, row, *, block_rgb=True):
    profile = "benchmark_rgb"
    write(
        path / "metadata.json",
        dict(
            schema=SCHEMA,
            row=row,
            phase="diagnostic",
            profile=profile,
            producer="agent",
            toolset="skills",
            started_ns=1_000_000_000,
        ),
    )
    r = TraceRecorder(path, profile, ActionSpec("test", (7,), "float32", "world"), block_rgb=block_rgb)
    write(r.public / "program.json", dict(profile=profile))
    write(
        r.private / "runtime.json",
        dict(episode="child", lineage=dict(parent_episode_id="root", fork_step=12)),
    )
    r.timing["physics"].extend([0.001, 0.003])
    rgb = np.zeros((2, 3, 3), np.uint8)
    obs = dict(instruction="Open the drawer", proprioception=[1.0], cameras={"agentview": dict(rgb=rgb)})
    r.observe(obs, {}, dict(secret="world"), dict(physics_step=0))
    r.start_decision([dict(tool=t, arguments={}) for t in ["observe", "move", "skipped"]])
    for i, tool in enumerate(["observe", "move"]):
        r.begin(
            dict(
                call_id=tool,
                caller="agent",
                parent_call_id=None,
                tool=tool,
                arguments={},
                start_step=0,
                observation_step=0,
            )
        )
        if i:
            r.command(tool, np.zeros(7))
            rgb.fill(42)
            r.observe(obs, {}, dict(secret="world"), dict(physics_step=10))
            r.confirm({}, 0, False, False)
        r.end(
            dict(call_id=tool, end_step=i, steps_executed=i, result=dict(status="failed" if i else "success"))
        )
    r.end_decision()
    r.seal(dict(success=False, status="failed", elapsed_s=2))
