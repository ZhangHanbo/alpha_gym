"""Small, synthetic traces for exercising the offline inspector without a simulator."""

import numpy as np

from alpha_gym.core.contracts import ActionSpec
from alpha_gym.data_engine.recording.trace import SCHEMA, TraceRecorder
from alpha_gym.data_engine.tasks import generate_pairs
from alpha_gym.data_engine.util import digest, write


def record_pair(root):
    # Two initial states, plus a separate counterfactual for the failed member.
    a, b = generate_pairs()["records"][104:106]
    cohort = dict(environment="libero_classic", role="search", arm="C", profile="benchmark_rgb")
    for row, count, branch in [(a, 2, False), (b, 4, False), (b, 1, True)]:
        path = root / ("branches/adjust" if branch else "libero_classic/search/C") / row["id"]
        record_trial(path, row, count, branch)
    group = dict(
        **cohort, attempts=8, wins=1, pairs=4, passed=0, missing=6, errors=0, recovery=dict(wins=0, total=1)
    )
    write(
        root / "reports/audit.json",
        dict(
            schema="alpha_gym.paired.audit/v1",
            groups=[dict(group, profile="robot_rgbd", wins=5), group],
            trials=[dict(case=b["id"], arm="C", opportunity=True, recovered=False)],
        ),
    )


def record_trial(path, row, count, branch=False, *, profile="benchmark_rgb"):
    role = row["role"]
    phase = "branch" if branch else {"production": "collection", "test_scene": "test"}.get(role, role)
    write(
        path / "metadata.json",
        dict(
            schema=SCHEMA,
            row=row,
            profile=profile,
            producer="agent",
            toolset="skills",
            phase=phase,
            arm=None if branch else "C",
        ),
    )
    r = TraceRecorder(path, profile, ActionSpec("test", (7,), "float32", "world"))
    specs = dict(
        providers={},
        tools=[dict(name=t, capabilities=["libero_classic", profile]) for t in ("open", "place", "move")],
    )
    write(r.public / "program.json", dict(profile=profile, registry_digest=digest(specs)))
    write(r.public / "tools.json", dict(contract="test", **specs))
    if branch:
        write(
            r.private / "runtime.json",
            dict(episode="child", lineage=dict(parent_episode_id="b", fork_step=4)),
        )
    frame = np.zeros((2, 3, 3), np.uint8)
    obs = dict(instruction="Place bowl", proprioception=[1.0], cameras={"agentview": dict(rgb=frame)})
    r.observe(obs, {}, {}, {})
    tool = "open" if row["member"] == "A" else "place"
    r.start_decision([dict(tool=tool, arguments={})])
    for ref, name, caller, parent in [("a", tool, "agent", None), ("b", "move", "controller", "a")]:
        r.begin(
            dict(
                call_id=ref,
                parent_call_id=parent,
                caller=caller,
                tool=name,
                arguments={},
                start_step=0,
                observation_step=0,
            )
        )
    for step in range(count):
        channel = dict(controller="pose_path", effector="arm", target={"position": [0.2, 0.0, 0.1]})
        phase = "approach" if step == 0 else "descend"
        r.command("b", np.zeros(7), control=dict(phase=phase, channels=[channel]))
        frame.fill(step + 1)
        r.observe(obs, {}, {}, {})
        r.confirm({}, 0, False, False)
    ok = row["member"] == "A" or branch
    outcome = dict(status="success") if ok else dict(status="failed", reason="tracking_error")
    for ref in ("b", "a"):
        r.end(dict(call_id=ref, end_step=count, steps_executed=count, result=outcome))
    r.end_decision()
    r.seal(dict(success=ok, status=outcome["status"], elapsed_s=1, public_only=True, qualified=not branch))
