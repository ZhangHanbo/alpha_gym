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

`StepRejectedError` confirms that the attempted action did not advance the simulator. Correct the action and retry unless the exception sets `reset_required`. `StepUncertainError` means the result could not be confirmed. Keep the confirmed prefix and reset before sending another action. The remote adapter can require a fresh connection when the underlying worker faults.

Camera dictionaries expose `rgb` and, where supported, `depth` in metres and a `depth_valid` mask. The calibration's `extrinsics` maps camera optical coordinates (+X right, +Y down, +Z forward) into the frame named by `frame`. The default BEHAVIOR-1K stream uses the `base` frame. Its mobile mode uses measured world-frame camera poses.

After reset, read `env.capabilities` to discover optional operations such as movable camera navigation, named robot state, metric mobile control, and terminal evaluation. The values reflect the active adapter and options. Operations can have additional episode requirements. For example, reset geometry requires a fresh transfer scene and MobilePush terminal evaluation requires a final hold. Custom backends can declare a `capabilities` property returning `EnvCapabilities`.

Mobile controllers can expose `env.mobile_control_spec`, `env.robot_state(name)`, and `env.encode_mobile_action(...)` after reset. The `mobile_cartesian_delta/v1` contract uses world-frame end-effector translation in metres and rotation vectors in radians, body-frame base deltas in metres and yaw radians, and explicit gripper apertures in metres. The encoder returns one native `ActionSpec` vector. The caller applies it through `env.step(action)`. Measured state includes the world-frame base pose and named arm poses and apertures. The native task evaluator owns success and private scene state.

`env.navigation_frames()` reads extra calibrated range measurements on adapters that supply them. These frames can contain depth and calibration without color. Calling it leaves the native tick unchanged.

The Franka playground also exposes measured `robot_state(arm)` and a read-only `check_pose_path(arm, position, orientation_wxyz)`. The pose check tests IK and the interpolated joint segment against native collisions. It does not advance the environment. Trusted planners can call `reset_task_geometry()` on a fresh cross-table transfer before the first control tick.

## Headless policy rollout

See [batch evaluation](BATCH_EVALUATION.md) for portable cases, strict observations, versioned policy runs, retries and resume. Single-case rollouts retain diagnostic mode by default.

Use `alpha-gym-rollout` in the simulator's Python environment. `--list-envs` lists all shared environment IDs, and `--list-tasks --env` lists that runtime's native catalog. Pass catalog filters through `--task-options` and case settings through `--options`. A policy callable takes `(observation, info, action_spec)` and returns one native action. For example, a Python module `my_policy.py` on the import path could define a Franka Cartesian hold policy:

```python
from alpha_gym.simulations.pybullet.action import hold_action


def act(observation, info, action_spec):
    return hold_action().values
```

```bash
alpha-gym-rollout --list-tasks --env playground.franka
alpha-gym-rollout --env playground.franka --task block_transfer --seed 0 \
  --options '{"direction":"right_to_left"}' --policy my_policy:act --max-steps 25
```

The JSON result includes reset metadata, the native final outcome, and confirmed transition count. `step_limit` means the runner reached its configured limit, while `truncated` reports the native task flag. From Python, use `Case` and `run_rollout` in `alpha_gym.envs.rollout`.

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

### Classic LIBERO

Use `benchmark.libero` with the pinned original LIBERO checkout at
`f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`, RoboSuite 1.4.1 and MuJoCo 2.3.7.
Run the following in the isolated worker created by Alpha Agent's
`deploy/envs/provision_libero.sh`. Set `RIGO_SIM_LIBERO_ROOT` and
`RIGO_SIM_LIBERO_CONFIG_ROOT` to its source and config directories. For Live
Control, also set `RIGO_SIM_LIBERO_PYTHON` to that worker's Python executable.
The LIBERO-Pro launcher serves a separate upstream repository.

```python
from alpha_gym import describe, make_env, preflight

task = "libero_spatial/0"
print(describe("benchmark.libero"))
print(preflight("benchmark.libero", task=task, instance=0))
with make_env("benchmark.libero", task=task, instance=0, image_size=256) as env:
    obs, info = env.reset(seed=0)
    print(env.describe()["action_spec"])
    current = env.observe()
    obs, reward, terminated, truncated, info = env.step([0, 0, 0, 0, 0, 0, -1])
```

`describe` reads static metadata. A preflight marked `catalog` only checks
task membership. Classic LIBERO preflight marked `native_case` additionally
checks runtime versions, pinned sources, BDDL and saved-state files without
creating or advancing a simulator. Reset validates the actual controller.
`observe()` copies the latest confirmed sensor data without advancing control.

Classic uses an explicit zero-based saved instance and ten settling ticks
outside the public episode. Its 20 Hz `libero.normalized_delta7/v1` action
contains normalized world-frame XYZ and rotation deltas plus a signed
gripper control, all in [-1, 1]. Both RGB-D views use OpenCV convention.
Keep suite, controller, initial-state hash, settling, image size and native
horizon in comparison records. The benchmark score is `info["success"]`.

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

### RoboCasa365

Install the pinned RoboCasa and RoboSuite source checkouts with MuJoCo 3.3.1 and the native kitchen assets in a dedicated Python environment. The wrapper validates the loaded source revisions. Use `list_tasks("benchmark.robocasa365", task_set="target50")` for the native Target50 registry, or omit `task_set` to list the atomic and composite catalogs.

```python
from alpha_gym import make_env

with make_env("benchmark.robocasa365", task="OpenDrawer", split="pretrain") as env:
    observation, info = env.reset(seed=0)
    print(env.action_spec.contract)
```

Choose `pretrain` or `target` explicitly. The PandaOmron action has 12 normalized components and uses the upstream codec. Reset metadata records the native horizon and physics-state fingerprint. Evaluation reads native success and keeps timeout separate. The wrapper exposes the native action and calibrated RGB-D interface for Python clients.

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

Start the BEHAVIOR worker with `--mobile-control` to expose measured world-frame robot poses, gripper width and native grasp state through `Env.robot_state`. The camera extrinsics then share the measured world frame. `Env.encode_mobile_action` uses the latest measured robot state to produce one stock R1Pro action without advancing the simulator. Send that action through `Env.step` to advance one native tick. `--keep-alive` allows another client to reset the same configured native instance after the current episode closes.

On Windows, launch the worker with `python -X utf8 -m alpha_gym.simulations.isaac.behavior_challenge.serve` so Warp writes generated kernels as UTF-8.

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

Start the dashboard from the repository root and open the loopback address it prints. Use **Live control** to drive a playground, benchmark, or existing simulation. Choose an environment, search by task ID or label, and complete its case fields before selecting **Start**. The server snapshots its web assets on launch. Restart the dashboard after updating the checkout to load the new build.

```bash
uv sync --locked --extra pybullet
.venv/bin/python -m tools.replay_server
```

- **Franka and Flexiv** use `.venv` or `--benchmark-python`. The Franka composer selects a frozen program and replica. Reset keeps the selected case. Flexiv `t08` can be controlled manually with the PyBullet extra.
- **LIBERO-Pro** uses the launcher printed by `tools/libero_pro/install.sh`. The dashboard looks for `outputs/libero-pro-runtime/alpha-gym-libero-python`, or takes an explicit `--libero-python /path/to/alpha-gym-libero-python`.
- **RoboCasa365** uses `--robocasa-python /path/to/python` with the pinned kitchen runtime above. If the source checkouts are imported through a separate search path, set `ALPHA_GYM_ROBOCASA_PYTHONPATH` to their paths joined with your platform's path separator. Choose the native task, kitchen split, and seed in the dashboard.
- **Autolife and BEHAVIOR-1K** need the `remote` extra in `.venv` or in the interpreter passed to `--remote-python`. Start a dedicated worker for the selected case on the simulator host and forward its port to the dashboard machine as needed. Autolife needs `--camera` or `--topdown-camera` on its worker for a live view. BEHAVIOR-1K uses its three onboard cameras. [Autolife host setup](MOBILE_PUSH.md#install-and-start-the-host)

```bash
.venv/bin/python -m tools.replay_server \
  --libero-python outputs/libero-pro-runtime/alpha-gym-libero-python \
  --autolife-endpoint 127.0.0.1:50051 --behavior-endpoint 127.0.0.1:50052 \
  --mobile-push-config /path/to/mobile-push.yaml
```

The corresponding environment variables are `ALPHA_GYM_LIBERO_PYTHON`, `ALPHA_GYM_ROBOCASA_PYTHON`, `ALPHA_GYM_REMOTE_PYTHON`, `ALPHA_GYM_AUTOLIFE_ENDPOINT`, `ALPHA_GYM_BEHAVIOR_ENDPOINT`, and `ALPHA_GYM_MOBILE_PUSH_CONFIG`. Use **Recheck runtime** or **Recheck worker** after installing a simulator or restoring the tunnel. The probe reads the remote worker descriptor without resetting its episode. The worker validates the selected case when you start it.

### Autolife over SSH

For a prestarted Windows worker, follow the [Windows host guide](MOBILE_PUSH.md#windows-overhead-recording) with `-Port 50053 -Camera topdown -KeepAlive`. Once it is ready, start the dashboard on the Mac. The example assumes `lab-5090` is a configured OpenSSH host alias with a known host key and noninteractive login.

```bash
uv sync --locked --extra pybullet --extra remote
.venv/bin/python -m tools.replay_server \
  --autolife-endpoint 127.0.0.1:55053 --autolife-ssh-host lab-5090 --autolife-ssh-port 50053
```

The dashboard forwards local port `55053` to the Windows worker's loopback port `50053`. The latter is the RemoteSim service port. SSH login settings come from the alias. **Recheck worker** recreates a dropped forward and reads the worker configuration without starting or resetting Isaac. Closing the dashboard server closes its forward. If you already manage a tunnel, pass just `--autolife-endpoint` with its local address.

**MobilePush** uses the connected worker's layout automatically when no local archive is configured. With `--mobile-push-config`, the dashboard loads local layout choices and defaults to the connected instance. The selected layout and archive must match the worker. To switch layouts, start the host with the new layout and select **Recheck worker**. In both modes, Alpha Gym handles the manifest SHA-256 automatically. You never need to type it into the dashboard.

For the optional v1 diagnostic, configure the local archive and original robot asset. Apply a final hold with zero velocity feedforward and save any active take before selecting **Evaluate goal**. Leave enough episode budget for the stability window.

### Live controls

Focus the camera to use the displayed keyboard mappings. Hold a gripper key to continue opening or closing the fingers in a shared environment. BEHAVIOR-1K keyboard control uses gripper calibration from the current Alpha Gym worker. The **Native action** editor sends one tick per Apply. Change the camera to inspect the current state. Reset starts the same case again. Launch the Autolife or BEHAVIOR worker with `--keep-alive` so Stop releases the episode and Start opens a fresh episode on the same worker. Stop shuts down other dedicated RemoteSim workers.

If Isaac Sim returns no fresh Autolife RGB image, the dashboard keeps keyboard and native action controls available. Choose the camera again to retry its feed without resetting the episode.

A current RemoteSim client and `--keep-alive` worker negotiate an episode lease. If the client disappears, the worker releases that episode after the lease expires and fences writes from the old episode. Workers that report a native fault after an uncertain write still require a restart.

### Interactive recording

See [recording and playback](RECORDING.md) for worker recovery, the live API and optional command-line tools.

Open **Record a take**, select the environment, task, and options, then choose **View the task**. The preview loads the initial scene before you commit to a take. Choose **Edit setup** to change the selections. Once the image is visible, **Start recording** enables keyboard and native action control. **Run instruction** starts a take and runs the prompt from the same previewed state. Both save the displayed camera image as step zero.

Drag the viewer to pan, scroll or pinch to zoom, or use the camera buttons. **Reset view** restores the framing. Franka, Flexiv, and LIBERO-Pro have a movable top-down viewer camera. Autolife workers started with `--topdown-camera` (Windows `-Camera topdown`) supply a fixed overhead image. For fixed overhead and onboard views, pan and zoom act on the displayed image. Use **Retry camera** if the image fails to load.

Agent control requires a signed-in Codex CLI on the dashboard host. The server defaults to `gpt-6.1-terra` with `xhigh` effort. Use `--codex`, `--agent-model`, or `--agent-effort` to override those settings.

The model reads the live robot state, camera view, and available simulator object and goal geometry. It submits one trajectory of timed waypoints per instruction. The worker interpolates the waypoints into native actions and reports the measured result. Omitted channels hold their current targets.

- **Franka Cartesian** accepts arm poses in world coordinates and gripper widths in meters. The Block transfer preset supplies the configured object and destination geometry to the model.
- **Autolife** accepts base translation in meters and heading changes in radians, relative to the start of each waypoint segment. Arm and gripper targets use native joint names and radians. Try “Move forward 5 cm, then turn left 10 degrees.”
- **Pause** stops execution at a native tick boundary. **Take over** enables manual controls once the last tick returns. **Resume goal** continues the remaining trajectory targets. To generate a fresh plan from the current state, send an updated instruction.

**Save take**, episode end, Reset, and Stop close the take. Browsing **Recordings** keeps the simulator session open and pauses active agent motion. Reloading the dashboard can reconnect to the current session. The active control workspace remains available until you stop the session.

In **Recordings**, select a saved take to play its camera frames. Pause or scrub by step. For takes with multiple cameras, choose **As recorded** or a specific view. **Open MP4** plays a standalone video. Playback requires no simulator. The [command-line guide](RECORDING.md#work-with-a-take-from-the-command-line) covers optional verification and data export.

## Native smoke tests

Install `pytest` in the environment that runs each test. The LIBERO-Pro test exercises native rendering and compares a fixed action trace against the pinned simulator. The BEHAVIOR-1K test uses the `turning_on_radio` worker started above and closes its owned session on completion.

```bash
ALPHA_GYM_TEST_LIBERO_PRO=1 outputs/libero-pro-runtime/alpha-gym-libero-python \
  -m pytest tests/integration/test_libero_pro_native.py

ALPHA_GYM_TEST_BEHAVIOR_NATIVE=1 ALPHA_GYM_BEHAVIOR_NATIVE_ENDPOINT=127.0.0.1:50051 \
  python -m pytest tests/e2e/test_behavior_challenge_native.py
```
