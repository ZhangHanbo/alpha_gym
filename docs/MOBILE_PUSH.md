# MobilePush on Isaac Sim

`mobile.mobile_push_v1` uses the original MobilePush v1 archive from revision `d926d470`, BEHAVIOR-1K through OmniGibson, and the original 36-DOF Autolife USD. It uses the standard Alpha Gym factories and the five RemoteSim v1 calls. Collision geometry and contact physics run in Isaac. The policy supplies each low-level command and owns collision checking, trajectory generation, IK, and planning.

The selected archive entry supplies the room configuration, initial scene and robot snapshots, and goal. The shared OmniGibson stage loads the layout and advances the physics clock. The Autolife module applies the robot's drive settings and motor targets. The MobilePush provider binds those pieces to the archived task and reports the state used for evaluation.

## Install and start the host

Run the installer on native Linux x86-64 with glibc 2.35+ and a supported NVIDIA Vulkan stack. `shared` installs the pinned simulator environment and ManiSkill 3.0.1. Use `service` for the MobilePush server alone. Each engine runs in its own process. The shell installer targets Linux. On Windows, use a dedicated Python 3.11 environment with Isaac Sim 5.1, OmniGibson 3.9.0, BDDL 3.7.0, and the Alpha Gym wheel with the `isaac-integration` extra. Run `python -I -m alpha_gym.simulations.isaac.mobile_push.serve --config mobile-push.yaml --task <instance> --preflight` in that environment before starting Kit. [Installer details](../tools/mobilepush/README.md)

```bash
bash tools/mobilepush/install.sh \
  --profile shared --prefix "$HOME/.venvs/alpha-gym-mobilepush"
```

Write a host config such as `mobile-push.yaml`. Relative values are resolved from the config file. The external BEHAVIOR directory contains `behavior_data/behavior-1k-assets`, `behavior_data/omnigibson.key`, and the prepared OmniGibson app data. The Autolife checkout must include the original USD and its referenced layers. If the dataset is already installed elsewhere, set optional `paths.behavior_data` to the directory containing the assets and dataset key. Kit app data still lives under `behavior_deps_root`.

```yaml
schema_version: 1
paths:
  archive_root: /data/MobilePush/data/benchmarks/v1
  behavior_deps_root: /data/behavior-deps
  autolife_sim_root: /data/Autolife_Sim
```

```bash
prefix="$HOME/.venvs/alpha-gym-mobilepush"
bash tools/mobilepush/launch.sh "$prefix" --config mobile-push.yaml --list-tasks
bash tools/mobilepush/launch.sh "$prefix" --config mobile-push.yaml \
  --task same_room_wainscott_living_room_1_setup_a --preflight
bash tools/mobilepush/launch.sh "$prefix" --config mobile-push.yaml \
  --task same_room_wainscott_living_room_1_setup_a --horizon 3600 --port 50051
```

On a host with the prebuilt wheel installed, the `alpha-gym-isaac-mobile-push` command accepts the same service arguments.

Set `OMNI_KIT_ACCEPT_EULA=YES` after accepting the Isaac license. The service listens on localhost. To reach it from another machine, forward the port with `ssh -N -L 50051:127.0.0.1:50051 <isaac-host>`. One server owns one task instance and one active episode. By default, `Close` shuts down the server. Use `--keep-alive` for a dashboard worker so **Stop** releases the current episode and **Start** resets the same case. On Windows, pass `-KeepAlive` to `launch_windows.ps1`. A fresh episode can take several minutes because Isaac reloads the scene. The horizon is an operational step limit. The v1 archive leaves the formal experiment budgets and repeat seeds unset.

Start with `--camera` for synchronized `base_0_rgb` frames, or `--topdown-camera` for the static overhead `topdown_rgb` view.

### Windows overhead recording

Use the dedicated Windows Python environment with the packaged Alpha Gym wheel and the pinned BEHAVIOR source from `tools/mobilepush/service.in`. On a host that requires D3D12, apply `tools/mobilepush/omnigibson-windows-d3d12.patch` from the root of the dedicated BEHAVIOR source checkout. Set `OMNI_KIT_ACCEPT_EULA=YES` in the server shell after accepting the Isaac license.

```powershell
.\tools\mobilepush\launch_windows.ps1 -PythonEnv D:\alpha-gym-mobilepush\venv `
  -Config D:\alpha-gym-mobilepush\mobile-push.yaml `
  -Task same_room_house_upper_living_room_0_setup_a -Camera topdown
```

Once the server announces readiness, run the recorder from the client environment with `remote` and FFmpeg installed. The selected overhead preset uses a near clipping plane matched to the three-object House Upper test scene. Inspect framing when using another layout.

```bash
python tools/mobilepush/record_topdown.py --endpoint 127.0.0.1:50051 \
  --instance same_room_house_upper_living_room_0_setup_a \
  --manifest /path/to/v1/manifest.json --output artifacts/mobilepush-topdown
```

The recorder writes an MP4, control trace, and JSON report, then the client closes the server. Its seeded movements exercise the transport, physics clock and RGB path. They do not measure task success.


## Use the environment

Install Alpha Gym with `isaac-integration` in the client environment for the task factories and terminal evaluator. Make the original archive available to the client. For direct RPC access, install `remote` and connect with `alpha_gym.remote.Client`.

```python
import hashlib
from pathlib import Path

import numpy as np

from alpha_gym.benchmarks import make
from alpha_gym.benchmarks.mobile_push import TASK_ID, register_mobile_push

register_mobile_push()
instance_id = "same_room_wainscott_living_room_1_setup_a"
manifest = Path("/data/MobilePush/data/benchmarks/v1/manifest.json")
spec, env = make(
    TASK_ID,
    sim_kwargs_override={
        "endpoint": "127.0.0.1:50051",
        "instance_id": instance_id,
        "archive_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    },
)
try:
    obs = env.reset(seed=0)
    hold = np.asarray(obs["executed_action"], dtype=np.float64).copy()
    hold[36:] = 0.0
    obs, reward, terminated, truncated, info = env.step(hold)
    robot = env.runtime.robot_state("autolife")
finally:
    env.close()
```

`make_runtime()` accepts the same configuration as keyword arguments and takes `ActionCommand` directly. Set `max_episode_steps` to the same value as the server when using a custom horizon with `make()`.

`autolife_joint_position_velocity_v1` is a flat `joint`-frame array with 36 position targets followed by 36 velocity targets. The first three indices in each half are base X, Y, and yaw, with units of m, m, and rad for position and m/s, m/s, and rad/s for velocity. Other entries are joints in archived order, including the independent fingers and knuckles. The server descriptor reports joint names and native clock rates. The reset observation reports the live actuator limits. A step issues one set of targets and advances one OmniGibson tick. The measured body and joint state is available in the observation and through Runtime V2 named accessors. The seed selects a fresh episode of the same frozen snapshot.

## Evaluate a terminal state

After the policy sends its final position hold with zero velocity feedforward, call `alpha_gym.benchmarks.mobile_push.evaluation.check_terminal_success(env.runtime, task, require_evaluation_ready=False)`. Load `task` using `ArchivedTaskCatalog(load_paths(...), verify_all=False).load(instance_id)`. Reserve at least one second of ticks within the transport horizon for this terminal check. It reuses the last motor targets, advances one second of native dynamics, and returns the original per-object pose and stability metrics. `record_history=True` includes the samples for offline verification.

All 40 original instances can be selected. The loader verifies the selected runtime inputs so checkouts missing derived archive previews can still run diagnostics. The original 20 same-room and 20 cross-room groups, five-repeat protocol, and draft evaluation thresholds are preserved. Formal evaluation requires the archive and task to be marked ready. The current v1 archive carries `evaluation_ready: false`.

## Native acceptance probe

The [fixed regression matrix](MOBILE_PUSH_TEST_PLAN.md) covers portable tests and the opt-in native Windows acceptance.

The SDK-only probe verifies two zero-step resets and can run the original base and arm motion checks. Set `mobilepush_manifest_sha` to the SHA-256 of the local v1 `manifest.json`.

```bash
python tools/mobilepush/probe.py \
  --instance same_room_wainscott_living_room_1_setup_a \
  --archive-sha256 "$mobilepush_manifest_sha" --motions --output wainscott-motion.json
```

Run the reset probe without `--motions` on `cross_room_beechwood_kitchen_living_0_setup_b`. Use `--trace motor_targets.npy` with a fresh server bound to the trace's task to replay an upper-level algorithm's `(ticks, 72)` motor commands. Compare the report's measured states with the source trace. To compare terminal metrics too, stream the trace through `make_runtime()`, then call the terminal evaluator before closing the session. Native Isaac execution and shared-profile GPU compatibility require separate live checks on a supported host.
