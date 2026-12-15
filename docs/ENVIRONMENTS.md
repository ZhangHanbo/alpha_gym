# Install and run

Python 3.11 is recommended. Use separate environments for incompatible simulator libraries. You can browse the [catalog](BENCHMARKS.md), share Case v2 records and play saved media without installing a physics engine.

## Local installation

From the repository root, use a virtual environment. Install the base package for discovery or add extras for local simulation, MP4 capture and RemoteSim clients.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[pybullet,video,remote]'
alpha-gym-rollout --list-envs
alpha-gym-rollout --list-benchmarks
alpha-gym-dashboard --port 8000
```

For a binary install, build with `uv build` and substitute `'dist/alpha_gym-1.0.0-py3-none-any.whl[pybullet,video,remote]'` for the editable package. The wheel contains the dashboard and offline metadata. The working directory determines the default `outputs/` location for an installed dashboard. Source checkouts use the project's output directory.

## Live control dashboard

Open [the local workspace](http://127.0.0.1:8000/). Keep the server on loopback. It can start local processes under your account.

1. Open **Simulator** for manual control, agent instructions and optional recording. Pick **Playground** to configure a scene or **Benchmark** to inspect a protocol case.
2. Choose an environment card. Filter by the available dimensions and search by task number, native ID, scene or instruction. Select a row, then choose a saved state, replica, scenario or instance. The path across the top identifies your selection.
3. **Copy case** copies JSON, **Copy link** saves a URL for the same dashboard and **Export cases** downloads a JSONL selection. Links preserve options that identify the case. Each machine supplies its own launchers and endpoints.
4. Click **Load task** once. The first camera image enables control. **Stop** unlocks the selectors. A remote **Configured** status indicates that launch settings are present. Connectivity and resource checks run at launch.
5. Click the camera and use the displayed keys, or send a native action with **Apply one step**. Release the keys or switch focus to stop dispatch. Use **Reset** to restart the selected case and **Stop** to release the session.
6. **Recordings** plays local images or videos and exports trajectories offline. Interactive results are excluded from protocol reports. See [Record and play back](RECORDING.md).

### Local simulators

| Environment | Setup and selection |
| --- | --- |
| Dual Franka | Install `[pybullet]`. Choose Free play, Block transfer in either direction or a historical Composition program. The [ordered benchmark](FRANKA_BENCHMARK.md) has its own dev and eval programs. |
| Dual Flexiv | Install `[pybullet]`. T08 uses the prepared objects when present. A primitive fallback supports interface checks only. See [asset setup](SETUP.md#assets). |
| LIBERO Classic and LIBERO-Pro | Use the two [separate installers](LIBERO.md#install-and-run). Saved states are indexed offline. The Pro exploration card accepts a new seed. |
| RoboCasa365 | Install the [pinned runtime and assets](ROBOCASA.md#install-the-isolated-simulator). Use the exploration card for custom kitchens. The 48 tasks missing an upstream budget have a diagnostic cap. |
| ManiSkill | Use a separate environment with `[maniskill-replay]` and the example assets. Pass its Python to `--sim-python`. The examples and legacy control variants are live-only. |

Combine the installed runtimes in a single dashboard process. Omit the flags for any missing simulator. The launchers must import the same Alpha Gym version.

```bash
alpha-gym-dashboard --port 8000 \
  --libero-classic-python "$PWD/outputs/libero-classic-runtime/alpha-gym-libero-classic-python" \
  --libero-pro-python "$PWD/outputs/libero-pro-runtime/alpha-gym-libero-python" \
  --robocasa-python "$RC_PY"
```

For headless scripts use the [Python API](API.md) or [CLI](CLI.md). To submit a complete run, consult [the benchmark cards](BENCHMARKS.md).

### Autolife over SSH

For on-demand launch and exclusive access, set up a private [managed profile](REMOTE_WORKERS.md). Acquire the local index once per archive version. This command reads only the manifest from a POSIX SSH host, checks both groups of 20 and saves the original digest. It refuses to replace an existing index. Omit `--ssh lab-5090` for a local file.

```bash
alpha-gym-index-mobile --ssh lab-5090 /mnt/d/archive-v1/manifest.json --output mobile-index.json
export ALPHA_GYM_MOBILE_PUSH_INDEX="$PWD/mobile-index.json"
alpha-gym-dashboard --managed-profile "$HOME/.config/alpha-gym/workers.json"
```

Use `--sha256` on the indexing command to require a known archive digest. A complete local archive can also be configured with `--mobile-push-config`. Restart the dashboard after changing an index file manually. For a pinned managed archive, **Refresh layouts** reads and validates the full index in place. The bundled partial directory identifies two confirmed layouts. An unlisted layout requires the complete index. The worker must match the selected layout and archive. Run the optional [MobilePush diagnostic](MOBILE_PUSH.md) after a final hold and **Save recording**.



For a prestarted Windows worker, follow the [Windows host guide](MOBILE_PUSH.md#windows-overhead-recording) with `-Port 50053 -Camera topdown -KeepAlive`. Once it is ready, start the dashboard on the Mac. The example assumes `lab-5090` is a configured OpenSSH host alias with a known host key and noninteractive login.

```bash
uv sync --locked --extra pybullet --extra remote
.venv/bin/alpha-gym-dashboard \
  --autolife-endpoint 127.0.0.1:55053 --autolife-ssh-host lab-5090 --autolife-ssh-port 50053
```

The dashboard forwards local port `55053` to the Windows worker's loopback port `50053`. The latter is the RemoteSim service port. SSH login settings come from the alias. **Recheck worker** recreates a dropped forward and reads the worker configuration without starting or resetting Isaac. Closing the dashboard server closes its forward. If you already manage a tunnel, pass just `--autolife-endpoint` with its local address.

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
    "behavior_1k",
    task="turning_on_radio",
    split="public_test",
    instance=10,
    endpoint="127.0.0.1:50051",
) as env:
    obs, info = env.reset()
```

Public index 10 is useful for development. For reported evaluation, use public indices 0–9 and the official evaluator's native timeout and reporting protocol. [Official evaluation rules](https://behavior.stanford.edu/challenge/evaluation.html#running-evaluations)

For a prestarted worker add `--behavior-endpoint 127.0.0.1:50051` to the dashboard. To switch activities on demand use the [managed profile](REMOTE_WORKERS.md).

### Author a preset

Register a Python factory in the process that creates the environment. The factory receives the options passed to `make_env`. This example sets the destination on the left and retains the built-in stable-placement rule.

```python
from functools import partial

from alpha_gym import make_env, register_playground_preset

register_playground_preset(
    "dual_franka",
    "deliver_to_left",
    partial(make_env, "dual_franka", task="block_transfer", direction="right_to_left"),
)

with make_env("dual_franka", task="deliver_to_left") as env:
    obs, info = env.reset(seed=0)
    print(obs["instruction"])
```

For a new success rule, build on a free-play backend and supply `goal(backend, observation, info) -> bool` when registering. The predicate is evaluated after a native step. The backend can expose its own task state to that trusted Python code. Select Autolife assets and layouts in the host process and connect with the preset's endpoint.
