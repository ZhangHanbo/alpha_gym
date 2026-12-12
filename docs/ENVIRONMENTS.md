# Environments for agents and policies

Use `alpha_gym` to open a playground preset or a case from a native benchmark. Both use the same episode loop and the robot's native action layout.

## Quickstart

Install the PyBullet extra from the repository root. This example sends one native hold command and renders the resulting frame.

```bash
uv sync --locked --extra pybullet
```

```python
from alpha_gym import list_envs, list_tasks, make_env
from alpha_gym.simulations.pybullet.action import hold_action

print(list_envs())
print(list_tasks("playground.franka"))

with make_env("playground.franka", task="block_transfer") as env:
    obs, info = env.reset(seed=0)
    print(env.action_spec)
    obs, reward, terminated, truncated, info = env.step(hold_action().values)
    rgb = env.render()["rgb"]
```

`reset()` returns `(obs, info)`. `step()` returns `(obs, reward, terminated, truncated, info)` after one native control tick. Ask `env.action_spec` for shape, dtype, frame, components, units, and any available bounds. The observation contains `instruction`, `proprioception`, and named `cameras`. Rendering reads the current frame without stepping. `info["success"]` is `None` when the adapter has no success decision, and native timeout and termination are reported separately. Use a context manager or `close()` to release the environment.

Camera dictionaries expose `rgb` and, where supported, `depth` in metres and a `depth_valid` mask. The calibration's `extrinsics` maps camera optical coordinates (+X right, +Y down, +Z forward) into the frame named by `frame`. That frame is `world` for the playground and LIBERO-Pro cameras, or `base` for the official BEHAVIOR-1K cameras.

## Playground presets

| Environment | Presets and options |
| --- | --- |
| `playground.franka` | `free_play`, `block_transfer`, and `composition`. The single-transfer preset accepts `direction`. Cartesian, joint position, and joint velocity modes are available. Composition uses native joint commands with a frozen `task_id` and `replica_index`. |
| `playground.flexiv` | `free_play` and `t08`. Both use 20-value UMI actions. Use `hold_umi_action().values` from `alpha_gym.simulations.pybullet.flexiv_umi_action` for a valid hold, including the identity rotation. |
| `playground.autolife` | `free_play` and `mobile_push` use a dedicated Isaac endpoint. Start the host with the desired archived layout. `mobile_push` also checks `instance_id` and `archive_sha256`. [Host setup](MOBILE_PUSH.md#install-and-start-the-host) |

Omitting `task` selects `free_play` for each playground. For PyBullet, supply `cameras=("base_0_rgb",)` to attach that view to every observation. Leave cameras unset to render on demand. A Franka reset with a changed scene seed constructs the corresponding native world.

For MobilePush, send the final hold with zero velocity feedforward and call `env.evaluate_terminal(archived_task=task)` with the verified archive case. The evaluator advances its stability window explicitly. Diagnostic evaluation of the draft archive requires `require_evaluation_ready=False`. [Terminal evaluation](MOBILE_PUSH.md#evaluate-a-terminal-state)

### Author a preset

Register a Python factory in the process that creates the environment. The factory receives the options passed to `make_env`. This example sets the destination on the left and retains the built-in stable-placement rule.

```python
from functools import partial

from alpha_gym import make_env, register_playground_preset

register_playground_preset(
    "playground.franka",
    "deliver_to_left",
    partial(make_env, "playground.franka", task="block_transfer", direction="right_to_left"),
)

with make_env("playground.franka", task="deliver_to_left") as env:
    obs, info = env.reset(seed=0)
    print(obs["instruction"])
```

For a new success rule, build on a free-play backend and supply `goal(backend, observation, info) -> bool` when registering. The predicate is evaluated after a native step. The backend can expose its own task state to that trusted Python code. Select Autolife assets and layouts in the host process and connect with the preset's endpoint.

### Benchmark package names

The source packages under `alpha_gym.benchmarks` are `franka_dual_pnp`, `franka_dual_pnp_compose`, and `flexiv_rearrange`. Registry IDs are `object_centric.franka_dual_pnp_v1` and `long_horizon.flexiv_rearrange_v1`. Franka composition uses its own program catalog. Direct imports use the current package paths and the `FrankaDualPnPEnv` and `FrankaSceneSpec` names. Earlier task and scene IDs still resolve on input, and stored datasets retain their format IDs.

## Native benchmark wrappers

Select a task explicitly. The action and observation semantics of each benchmark remain tied to its declared native protocol. Experiment reports should retain the task ID, instance, upstream revision, and native terminal result.

### LIBERO-Pro

Use a dedicated Python environment with the pinned LIBERO-Pro and robosuite sources and their simulator assets. `list_tasks("benchmark.libero_pro")` discovers the 80 Goal, Object, Spatial, and Long swap/task entries from the installed catalog. Saved mode needs a zero-based `instance`. Select `init_mode="seeded"` for procedural reset and pass the seed to `reset()`. Policies send the native seven-value action. `agentview` and `robot0_eye_in_hand` can be attached or rendered on demand.

The installer creates a standalone runtime under `outputs/libero-pro-runtime` by default. The second command checks catalog discovery before launching any simulation. Use the launcher to run the Python example.

```bash
tools/libero_pro/install.sh
outputs/libero-pro-runtime/alpha-gym-libero-python -c \
  'from alpha_gym import list_tasks; assert len(list_tasks("benchmark.libero_pro")) == 80'
```

```python
from alpha_gym import make_env

with make_env("benchmark.libero_pro", task="libero_goal_swap/0", instance=0) as env:
    obs, info = env.reset()
    first_frame = env.render("agentview")
```

### BEHAVIOR-1K

Provision the official 2026 task instances and licensed assets on a dedicated NVIDIA host using the pinned BEHAVIOR-1K release. Launch one R1Pro worker per selected case. The client opens the same case and uses the stock 23-value action and official onboard RGB-D and proprioception. `render()` returns the latest onboard frame. At episode end, use the native success flag and official metrics in `info`. [Challenge protocol](https://behavior.stanford.edu/challenge/evaluation.html)

On the simulator host, use the upstream Linux installer and complete its dataset license prompts. Then install Alpha Gym in that same environment. The default data root is the upstream checkout's `datasets` directory, which contains `2026-challenge-task-instances`. [Pinned upstream installer](https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/setup.sh)

```bash
git clone --branch v3.9.3-post2 https://github.com/StanfordVL/BEHAVIOR-1K.git
cd BEHAVIOR-1K
./setup.sh --new-env behavior-challenge --omnigibson --bddl --joylo --dataset --eval
conda activate behavior-challenge
python -m pip install -e '/path/to/alpha_gym[isaac-integration]'
python -m alpha_gym.simulations.isaac.behavior_challenge.serve \
  --source-root /path/to/BEHAVIOR-1K --data-root /path/to/behavior_data --preflight
```

```bash
python -m alpha_gym.simulations.isaac.behavior_challenge.serve \
  --source-root /path/to/BEHAVIOR-1K --data-root /path/to/behavior_data \
  --task turning_on_radio --split public_test --instance 10
```

Install `alpha_gym[remote]` in the client environment for both Autolife and BEHAVIOR-1K. For a different simulator host, forward the loopback port over SSH.

```python
from alpha_gym import make_env

with make_env(
    "benchmark.behavior_1k",
    task="turning_on_radio",
    split="public_test",
    instance=10,
    endpoint="127.0.0.1:50051",
) as env:
    obs, info = env.reset()
```

Public index 10 is useful for development. For reported evaluation, use public indices 0–9 and the official evaluator's native timeout and reporting protocol. [Official evaluation rules](https://behavior.stanford.edu/challenge/evaluation.html#running-evaluations)

## Live Control dashboard

Start the dashboard from the repository root and open [the loopback page](http://127.0.0.1:8000/). Select **Live control**, then choose a playground, benchmark, or existing simulation and search by task ID or label. Complete any case-specific fields before starting.

```bash
uv sync --locked --extra pybullet
.venv/bin/python -m tools.replay_server
```

- **Franka and Flexiv** use `.venv` or `--benchmark-python`. The Franka composer selects a frozen program and replica. Reset keeps the selected case. Flexiv `t08` can be controlled manually with the PyBullet extra.
- **LIBERO-Pro** uses the launcher printed by `tools/libero_pro/install.sh`. The dashboard looks for `outputs/libero-pro-runtime/alpha-gym-libero-python`, or takes an explicit `--libero-python /path/to/alpha-gym-libero-python`.
- **Autolife and BEHAVIOR-1K** need the `remote` extra in `.venv` or in the interpreter passed to `--remote-python`. Start a dedicated worker for the selected case on the simulator host and forward its port to the dashboard machine as needed. Autolife needs `--camera` or `--topdown-camera` on its worker for a live view. BEHAVIOR-1K uses its three onboard cameras. [Autolife host setup](MOBILE_PUSH.md#install-and-start-the-host)

```bash
.venv/bin/python -m tools.replay_server \
  --libero-python outputs/libero-pro-runtime/alpha-gym-libero-python \
  --autolife-endpoint 127.0.0.1:50051 --behavior-endpoint 127.0.0.1:50052 \
  --mobile-push-config /path/to/mobile-push.yaml
```

The corresponding environment variables are `ALPHA_GYM_LIBERO_PYTHON`, `ALPHA_GYM_REMOTE_PYTHON`, `ALPHA_GYM_AUTOLIFE_ENDPOINT`, `ALPHA_GYM_BEHAVIOR_ENDPOINT`, and `ALPHA_GYM_MOBILE_PUSH_CONFIG`. The optional MobilePush config loads the local archive and original robot asset for case selection and diagnosis. Without it, enter the running MobilePush worker's instance ID and manifest SHA-256. With it, apply a final hold with zero velocity feedforward and use **Check goal** while there is enough episode budget for the stability window. The v1 result is diagnostic.

Focus the camera to use the displayed keyboard mappings. Hold a gripper key to continue opening or closing the fingers in a shared environment. BEHAVIOR-1K keyboard control uses gripper calibration from the current Alpha Gym worker. The **Native action** editor sends one tick per Apply. Change the camera to inspect the current state. Reset starts the same case again. Launch the Autolife worker with `--keep-alive` so Stop releases the episode and Start opens a fresh episode on the same worker. Stop shuts down other dedicated RemoteSim workers.

If Isaac Sim returns no fresh Autolife RGB image, the dashboard keeps keyboard and native action controls available. Choose the camera again to retry its feed without resetting the episode.

## Native smoke tests

Install `pytest` in the environment that runs each test. The LIBERO-Pro test exercises native rendering and compares a fixed action trace against the pinned simulator. The BEHAVIOR-1K test uses the `turning_on_radio` worker started above and closes its owned session on completion.

```bash
ALPHA_GYM_TEST_LIBERO_PRO=1 outputs/libero-pro-runtime/alpha-gym-libero-python \
  -m pytest tests/integration/test_libero_pro_native.py

ALPHA_GYM_TEST_BEHAVIOR_NATIVE=1 ALPHA_GYM_BEHAVIOR_NATIVE_ENDPOINT=127.0.0.1:50051 \
  python -m pytest tests/e2e/test_behavior_challenge_native.py
```
