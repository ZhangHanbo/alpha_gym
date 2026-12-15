# Dual Franka ordered composition v1

Two Panda arms share a table with nine blocks. An English instruction names three
successive groups of blocks and a destination for each group. The score measures
whether a policy completes the whole sequence in a single episode.

| Identifier | Value |
| --- | --- |
| Protocol | `franka_dual_pnp_compose/v1` |
| Environment | `dual_franka` on PyBullet 3.2.7 |
| Task | `composition/<program_id>` |
| Instance | A zero-based index into the program's frozen scene seeds |
| Reference | [Qualification manifest](../alpha_gym/benchmarks/franka_dual_pnp_compose/qualification.json) |

## Try a development case

Install `python -m pip install -e '.[pybullet]'` from the repository root.
Listing tasks and instances also works with a base installation.

```python
import numpy as np
import alpha_gym as gym

protocol = "franka_dual_pnp_compose/v1"
tasks = gym.list_tasks(protocol, split="dev")
instances = gym.list_instances(protocol, task=tasks[0], split="dev")
case = gym.resolve_case(protocol, task=tasks[0], split="dev", instance=instances[0])
with gym.make_env(case) as env:
    obs, info = env.reset()
    print(obs["instruction"], info["seed"], info["reset_sha256"])
    p = obs["proprioception"]
    hold = np.r_[p[:8], 20.0, p[8:], 20.0]
    obs, reward, terminated, truncated, info = env.step(hold)
    print(info["control_step"], info["program"]["covered_objects"])
```

This is an interactive diagnostic run. Formal scoring uses the evaluator below to
restrict policy inputs and to keep a complete record of every case.

## What the splits measure

Each family uses three selectors. Color uses green, red and blue. Source uses
left, center and right **at reset**, so moving a block never changes its group.
Every group contains three blocks. There are six bijections from selectors to
destinations. Crossing two families with six bijections and two execution orders
gives 24 distinct programs per split.

| Split | Selector orders | Instances per program | Episodes | Use |
| --- | --- | --- | --- | --- |
| `dev` | 012, 210 | 0–4 | 120 | Development and model selection |
| `eval` | 021, 120 | 0–49 | 1,200 | One evaluation of a frozen policy |

The historical 258 tasks and 12,900 planned episodes, including all old
`test_*` splits, remain available for development. The new dev split reuses
24 historical semantic programs on fresh scenes. Every eval clause occurs in
historical training. Each complete eval **ordered sequence** and exact English
instruction is absent from both the historical corpus and dev. Unordered goal
assignments, objects, visual domain and language templates are shared. Claims of
generalization should be limited to the held-out orders and fresh scenes.

Instances are public and deterministic. Keep eval out of training, prompt and
hyperparameter selection, demonstration collection and debugging. Freeze the
checkpoint, inference settings and randomization before evaluation. Disclose
earlier exposure to these cases, including interactive inspection or reuse of
the same ordered programs through other generators. Publish all attempted runs.
The evaluator runs trusted Python in-process and cannot enforce these rules
against a policy that accesses files or simulator internals.

## Policy and scoring

A policy module exports a callable `policy(observation, info, action_spec)`.
For stateful policies, an optional `policy.reset()` runs before each episode.
The formal evaluator passes an empty `info` and only these sensor fields.

| Field | Contents |
| --- | --- |
| `instruction` | Entire English instruction, constant during the episode |
| `proprioception` | 16 values, left then right, seven measured joint angles in radians and one gripper width in metres per arm |
| `cameras[name]["rgb"]` | uint8 H×W×3, `base_0_rgb` at 288×384, `left_wrist_0_rgb` and `right_wrist_0_rgb` at 384×288 |

Return one finite 18-vector per tick using
`dual_franka_joint_position_width_force_v1`. For each arm, left then right, supply
seven absolute joint positions in radians, gripper width in metres, and finger
force in newtons. Control runs at 20 Hz with physics at 240 Hz. The fixed
20,000-step budget allows up to 1,000 seconds of simulated time per episode.

The [native scorer](../alpha_gym/benchmarks/franka_dual_pnp_compose/runtime.py)
uses the following criteria.

- Within a clause, the policy may move blocks in any order. Moving a later
  group's block more than 15 mm from its settled starting position before
  previous clauses complete fails the episode. This includes motion during
  the previous group's completion tick.
- A placement requires five consecutive valid control ticks inside one of
  three target slots, each with ±10 cm tolerance per horizontal axis. The
  block must be supported and released within 5 mm of support height, with
  linear speed at most 0.02 m/s and angular speed at most 0.2 rad/s.
  [Placement checks](../alpha_gym/benchmarks/placement.py) define the force,
  finite-value and orientation checks.
- Full success requires all nine blocks released, stable and correctly placed
  together after ordered coverage, with no native safety violation. A success
  on the final tick counts. Termination and truncation are logged separately.

## Run and report

Use a new output path and an identifiable model and code revision. For example,
given an importable `my_policy` module with a `predict` callable, run the following
for development. Switch to `--split eval` and a separate output only after freezing
the policy.

```sh
alpha-gym-franka-eval --split dev --policy my_policy:predict \
  --policy-version revision-001 --output dev-revision-001.jsonl
```

`python -m alpha_gym.evaluation.franka` accepts the same options. The evaluator
runs every case of the selected split once. The JSONL file contains a run header,
a durable start and result per episode, then a summary. Interrupted files retain
the attempted prefix. An unmatched start indicates an unknown outcome. There is
no resume, retry, replacement or overwrite. Keep interrupted runs with the
published record and exclude them from complete-split comparisons.

Report the full-split success rate, both family rates and their 95% confidence
intervals. The evaluator resamples entire programs within each family with
replacement, preserving all replicas per program, then takes the 2.5th and
97.5th percentiles over 10,000 draws with seed zero. These intervals describe
variation across this small program set. They do not capture variation across
training runs. Secondary metrics include the fraction reaching each ordered
stage, mean confirmed control steps, safety violations among known outcomes,
unknown safety outcomes, errors, terminations and truncations. Stage coverage
accumulates even when a previously placed block later moves. Full success
always uses the final native state.

Every exception consumes the case and contributes zero success. The runner
marks results `comparable: false` and returns exit code 2 if the native build or
measured resets differ from the reference or an error occurred. Report the
manifest digest, actual engine identity and any discrepancies alongside results.

## Reproduce the qualification

```sh
# Offline verification of source hashes, population, leakage checks and manifest
python -m alpha_gym.evaluation.qualification
# Fresh physical audit on a new path, with no agent steps
python -m alpha_gym.evaluation.qualification --workers 4 --output local-audit.json
```

The SHA-256 of the published v1 manifest is
`e29e481d2d697e868e081905e94cb26dc05e4e2bb354ee6964bd0309548d6132`. Verify this
digest before comparing a local run to a published result.

The reference build used Python 3.11.18, PyBullet 3.2.7, NumPy 1.26.4 and
Pillow 12.3.0. The manifest binds the relative source hashes, native code and
Panda asset digests, configuration, programs, scene seeds and measured reset
fingerprints. For split `s`, program slug `p` and replica `i`, hash the UTF-8
string `alpha_gym.franka_dual_pnp_compose.v1.{s}:{p}:scene:{i}` with SHA-256.
Interpret the first eight bytes as an unsigned little-endian integer modulo
2³¹−1. The [protocol](../alpha_gym/benchmarks/franka_dual_pnp_compose/protocol.py)
defines the canonical enumeration.

The reference audit checked 1,320 resets and 3,960 RGB frames with zero policy
steps. It verified the sampled initial arm configurations, nine-block coverage,
finite measured states, three nonconstant frames per case and an unchanged
control clock. All 1,320 measured reset fingerprints were distinct. The
fingerprints cover object poses and velocities, arm joint positions and
velocities, and gripper widths. All seeds and nominal layouts were distinct
and disjoint from the historical plans, which contain 8,100 distinct seeds.
This comparison uses generated layouts for historical cases. The audit does
not prove task solvability or establish a baseline success rate.
