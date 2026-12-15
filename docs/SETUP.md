# Setup

For the public catalog, task selection and runtime launchers, begin with [Install and run](ENVIRONMENTS.md). This guide covers advanced host provisioning.

## One wheel for Ubuntu and Windows

Build with `uv build --wheel`. The resulting `alpha_gym-1.0.0-py3-none-any.whl`
installs on Ubuntu and Windows. Choose extras for the machine's role.

| Machine | Install or provision | Launch or connect |
|---|---|---|
| Policy machine, Ubuntu or Windows | `python -m pip install 'dist/alpha_gym-1.0.0-py3-none-any.whl[remote]'` | `alpha_gym.remote.Client(endpoint)` or `alpha_gym.remote.connect(endpoint)` |
| PyBullet host, Ubuntu | Install the same wheel with `[pybullet,remote]` | `alpha-gym-pybullet --port 50051` |
| Isaac Franka host, Windows | `tools/isaac/install_windows.ps1` or the wheel with `[isaac-render]` in a configured Isaac environment | `tools/isaac/launch_windows.ps1` |
| MobilePush host, native Ubuntu with glibc 2.35 or newer | `tools/mobilepush/install.sh` | `tools/mobilepush/launch.sh` with the environment prefix and task config |

The servers listen on loopback. Forward the port to the policy machine over SSH
when running across machines. The client extra installs no simulation engines.

## Locked development environment

Python 3.10 or newer is required. Both environments use CPU PyBullet DIRECT;
no ManiSkill, SAPIEN, Isaac Lab, Gymnasium or CUDA runtime is required.

```bash
uv sync --frozen --extra dev --extra data --extra video --extra flexiv-rearrangement
uv run --frozen pytest -q
uv run --frozen ruff check alpha_gym tests tools .github/scripts
uv run --frozen ruff format --check alpha_gym tests tools .github/scripts
uv run --frozen mypy alpha_gym
```

Optional extras:

| Extra | Purpose |
|---|---|
| `pybullet` | Local PyBullet tasks and the PyBullet service |
| `video` | MP4 recording and Franka acceptance videos |
| `flexiv-rearrangement` | MPlib planning and T08 recording |
| `asset-build` | Rebuild Flexiv visual LOD; unnecessary for shipped assets |
| `data` | Parquet datasets and video IO |
| `learning` | Torch BC training and checkpoint evaluation |
| `dev` | Tests, lint, typing and builds, with PyBullet, RemoteSim and SciPy |
| `isaac-integration` | Isaac provider dependencies, including RemoteSim and SciPy. Install Isaac Sim separately. |
| `isaac-render` | Isaac provider and recording dependencies for the Franka tools |
| `remote` | Synchronous gRPC transport and client |
| `remote-codegen` | Pinned protobuf and gRPC binding generator |
| `all` | Local simulation and learning features. Add `dev` or `remote` separately. |

The base package depends on NumPy, PyYAML and Pillow. Install `pybullet` for
the simulator and its Panda meshes. The Flexiv model and its visual LOD are
package data.

## T08 task planner

The environment itself does not need the task planner. Full T08 execution
requires PDDLStream and a Fast Downward release build. The authoritative
revisions and required local patch are in:

- `alpha_gym/benchmarks/flexiv_rearrange/pddl/pddlstream.lock.json`
- `alpha_gym/benchmarks/flexiv_rearrange/pddl/pddlstream_temp_dir.patch`

PDDLStream revision: `2c7d6f514b07ed018e18710192aa0f91c2e70ee2`.
Fast Downward revision: `11e98c555c58a44d42a28a76174620d421de2d3b`.
CMake and a C++ compiler are required. Prepare the locked submodules and apply
our packaged patch before building:

```bash
git submodule update --init --recursive
.venv/bin/python -m alpha_gym.benchmarks.flexiv_rearrange.dependencies \
  --checkout third_party/pddlstream --build
```

This checks both revisions, applies `temp_path = temp_dir` idempotently, and
builds Downward release. It refuses mismatched revisions or an incompatible
local patch; it does not reset your checkout. A fresh pinned local clone and
fresh Downward build were validated on 2026-10-07.

The default checkout is `third_party/pddlstream`. An external checkout can be
selected with `ALPHA_GYM_PDDLSTREAM_ROOT`; this is also the setup for a
wheel-only installation. No other third-party simulator checkout is used.

## Assets

Panda assets come from the pinned PyBullet wheel. Flexiv resolves the packaged
`alpha_gym/assets/r1_dual_flexiv_umi3_lod_v1` first unless an explicit override
is configured with `ALPHA_GYM_R1_DUAL_FLEXIV_ASSET_DIR`.

T08 uses optional prepared Google Scanned Objects assets from
`~/.cache/alpha_gym/dual_flexiv_tabletop_rearrangement/v1` (under XDG_CACHE_HOME
when configured). A clean installation can create and step the scene with
primitive fallback objects; the canonical physical T08 acceptance requires
the audited convex object assets. A fallback scene is not equivalent evidence
for the canonical acceptance run. See the task's `assets.py` and manifest.

## Running

```bash
uv run --frozen python -m tools.preflight_franka_dual_pnp --json
uv run --frozen python -m tools.validate_franka_dual_pnp --profile quick
uv run --frozen alpha-gym-flexiv-rearrange --output-dir artifacts/t08
uv run --frozen alpha-gym-eval --tasks all --episodes 1 --policy zero
```

The last command exercises the generic evaluation path with a zero policy.
Use dedicated experts for successful manipulation examples.

## Remote PyBullet (protocol v1)

The PyBullet service exposes Describe, Reset, Step, Render, and Close for both
registered PyBullet tasks. The server owns the physics loop. Waiting for another
request and rendering an image never advance the simulation.

Install from this checkout on the PyBullet host:

```bash
uv sync --inexact --extra pybullet --extra remote
.venv/bin/alpha-gym-pybullet \
  --task object_centric.franka_dual_pnp_v1 --port 50051 --horizon 100
```

The server binds loopback only. From a different machine, use a separate terminal:

```bash
ssh -N -L 50051:127.0.0.1:50051 user@simulation-host
```

Then run Python locally (including Windows/WSL; no local GPU or Isaac required):

```python
from alpha_gym.remote import connect
from alpha_gym.simulations.pybullet.action import hold_action

with connect("127.0.0.1:50051", timeout=30.0) as runtime:
    observation = runtime.reset(seed=0)
    result = runtime.step(hold_action())
    left = runtime.robot_state("left")
    image = runtime.render("base_0_rgb")
    print(result.truncated, left.qpos, image.rgb.shape, image.depth_m.shape)
```

The runtime client implements SimRuntimeV2 and can be wrapped using the existing
RuntimeV2SimBackendAdapter, factory.action_adapter, primary_robot and embodiment.
State reads use the latest Reset/Step response, so two arm reads do not add two
network round trips. Commands are typed ActionCommand values. The client must
use the server's action contract, frame, dimensions and arm order; the service
does not run the facade action adapter a second time. The existing `make` and
`make_runtime` APIs, evaluators, planners and dataset formats are unchanged.

The same Alpha Gym wheel supports the host and a client without simulator
packages. Select the extras in each environment:

```bash
uv build --wheel
# PyBullet server
pip install 'dist/alpha_gym-1.0.0-py3-none-any.whl[pybullet,remote]'
# Remote client
pip install 'dist/alpha_gym-1.0.0-py3-none-any.whl[remote]'
```

The low-level `alpha_gym.remote.Client` exposes `descriptor`, `reset(seed=...)`,
`step(values, contract=..., frame=...)`, `render(camera)` and `close()`. It returns
plain mappings, NumPy arrays and allowlisted `Record(kind, fields)` objects.
Reset returns `observation`, `robots`,
`entities`, `contacts`; Step returns `result` (a StepResult Record) plus the same
named state bundle. `control_step`, `physics_step`, `sim_time`, `boot_id` and
`episode_id` are available on the client. Sensor arrays retain their dtype and
shape. The wire format preserves integer precision and tuple/list distinctions.

Protocol limits and failure behavior:

- One service, one trusted controller, one world. Start a separate process for
  another world. Use the existing SSH boundary; no public unauthenticated API.
- Reset rebuilds the selected task with the requested nonnegative seed. Other
  construction parameters are fixed by the service launch. Only empty reset
  options are supported. Reset is required before state reads and actions.
- Only `base_0_rgb` is exposed initially. RGB is uint8 and depth is float32 metres;
  depth zero is reserved for invalid pixels. Render returns intrinsic/extrinsic
  matrices and actual capture step counts. No video streaming or compression.
- `descriptor["capabilities"]["contacts"]` declares contact support. PyBullet uses
  `global_pairs`. An adapter declaring `unsupported` returns null instead of an
  observed empty contact list; the Runtime proxy raises NotImplementedError.
- Messages are capped at 32 MiB; numeric tensors have at most 8 dimensions.
  No pickle, Python code, arbitrary factory or filesystem path crosses the API.
- Invalid or stale commands are rejected before stepping. A completed episode
  needs Reset. Reset/Step timeouts or transport loss invalidate the client:
  stop/restart the service, reconnect, then Reset. The server may already have
  executed the last action. No automatic retries, result replay or continuation.
- Closing the normal client ends the service and releases the world. Closing a
  failed client only closes its connection; explicitly stop the server with
  Ctrl-C/SIGTERM. Snapshot methods raise NotImplementedError.

Run the remote verification and record an MP4 entirely from RPC-returned RGB-D:

```bash
.venv/bin/pytest -q tests/remote
.venv/bin/python -m tools.examples.remote_sim.demo --steps 240 \
  --output artifacts/remote_pybullet_demo
```

The recording script launches one real server process per task, sends nonzero
Cartesian and gripper commands from the client, and records step-aligned frames,
JSONL traces, server logs, a run manifest and a contact sheet. It demonstrates
communication and physical movement, not successful task planning or grasping.
The video runs at the simulation control rate (20 fps); rendering and network
wall time can be slower. This script uses the `pybullet`, `remote` and `video`
extras plus system ffmpeg / ffprobe. A loopback run validates the process and
network boundary.

RemoteSim servers started with `keep_alive=True` advertise `episode_lease_seconds`
in `Describe`. A matching client opts in at reset and renews its episode while
connected. On disconnect, the lease expires after 60 seconds by default. A new
client can then reset the same worker, and the previous episode ID cannot move
it. If the worker observes a disconnect while completing a write, it revokes
that episode when the write settles. A provider fault still requires a worker
restart. Older clients and servers keep their original close and reset behavior.

To regenerate checked-in protobuf code, use the pinned code generator:

```bash
uv run --frozen --extra remote-codegen python -m tools.remote.generate_proto
```

## Isaac Franka integration (Windows service, WSL client)

The Isaac integration targets Isaac Sim 5.1.0 / Python 3.11 and uses RemoteSim.
It runs CPU PhysX and RTX RGB-D rendering on native Windows; WSL runs
the client. Single and dual Franka diagnostic scenes contain a falling cube and
a fixed camera. They are separate from the task benchmark and the
OmniGibson/BEHAVIOR task lifecycle. See the
[real hardware acceptance record](ISAAC_REMOTE_ACCEPTANCE_20261002.md).

On the validated workstation, the dedicated Python environment is
`C:\Users\admin\alpha-gym-isaac-remote`. Its package set passes `pip check` and
does not import the full BEHAVIOR package set. Existing Isaac binaries were reused
through NTFS hardlinks; the venv still uses the base Python/DLLs in the original
`behavior` environment. Keep that base environment installed. The package
manifest and provisioning evidence are in the acceptance artifacts.

The launchers use `python -I -m alpha_gym.simulations.isaac...` with the
`isaac-render` extra. The Windows host runs its own Python environment.

PowerShell paths cited under `integrations/isaac/` in dated reports now live
under `tools/isaac/`. Python commands cited as `integrations.isaac` or
`alpha_gym_isaac` use `alpha_gym.simulations.isaac` in this checkout. Provision
the integration into an isolated environment:

```powershell
.\tools\isaac\install_windows.ps1 -BasePython C:\path\to\Python311\python.exe
# To install the engine as well, after reading NVIDIA's EULA:
# add -InstallEngine -AcceptNvidiaEula
```

The installer installs Alpha Gym with the `isaac-render` extra, applies the
Windows constraints, and runs `pip check` and preflight. Installing the
integration into the existing engine environment
and running them in isolated mode were tested; a brand-new engine download on
a second machine has not been tested. GPU/driver suitability is still required.

For wheel distribution, use the Alpha Gym wheel with `isaac-render`:

```bash
uv build --wheel
# In the separate Isaac Python 3.11 environment:
pip install 'dist/alpha_gym-1.0.0-py3-none-any.whl[isaac-render]'
```

From the repository root in Windows PowerShell:

```powershell
.\tools\isaac\launch_windows.ps1 -Dual -Horizon 600
# Optional: -PythonEnv C:\path\to\dedicated-env -Port 50051
# Omit -Dual to use one Franka.
```

The launcher configures native DLL paths. The server selects D3D12 on Windows
(`--/app/vulkan=false`), which avoids the Vulkan startup crash observed on this
RTX 5090 workstation. Linux keeps its normal graphics backend. Physics remains
on CPU; rendering still uses the GPU.

From this checkout in WSL with `isaac-render` installed:

```bash
.venv/bin/python -m alpha_gym.simulations.isaac.probe \
  --endpoint 127.0.0.1:50051 --steps 400 --record-video \
  --output artifacts/isaac_dual_franka
```

This records a 20-second MP4 from 400 RPC-returned RGB frames, plus JSON results,
a per-step trace and the last RGB-D frame. Each command advances 12 physics
substeps at 240 Hz; the video plays at the 20 Hz simulation control rate, even
when wall-clock execution is slower. The probe closes the service on completion;
restart the launcher for another run. It rejects the CPU unit-test engine double.

The workstation's mirrored WSL networking permits loopback access to the native
Windows server. For other network layouts, retain the loopback listener and use
an SSH tunnel to the simulation host. No public listener or TLS service is set up.

Action/state rules:

- Single: `franka`, eight values (seven absolute joint angles in radians and
  gripper width in metres), contract `franka_joint_position_width_m_v1`.
- Dual: `franka_left` then `franka_right`, each with those eight values, flattened
  to 16; contract `dual_franka_joint_position_width_m_v1`. Both targets are
  validated and applied before the shared physics substeps. This is one world
  containing two robots, not a batch of environments.
- Read the descriptor for joint order, limits and camera dimensions. Dual camera
  resolution is 800x600. Reset is in place; idle/render never advance physics.
- Contacts remain explicitly unsupported. Snapshot/restore, automatic reconnect,
  successful manipulation policies and BEHAVIOR tasks are outside this interface
  acceptance. CPU unit tests and real hardware probe results are reported separately.

## Capability and acceptance boundaries

See [SIMULATION_SUPPORT.md](SIMULATION_SUPPORT.md) for registered tasks versus
independent integrations. Installed simulator packages do not register tasks.
The [MobilePush guide](MOBILE_PUSH.md) covers Linux Isaac host setup and the
MobilePush benchmark probe.

The dataset recorder requires `--inputs` explicitly. For real action simulation:

```bash
python -m alpha_gym.simulations.isaac.physx_dataset_actions --inputs /path/to/prepared/inputs \
  --output /path/to/output --episode 0 --control-mode cartesian-delta
```

`cartesian-delta` executes the original source actions relative to measured
PhysX state. `joint-reference` instead uses recorded joint positions as motor
commands, still stepping real physics; it is a different diagnostic experiment.
Neither mode overwrites later object states or certifies original benchmark
safety. State playback in `render_dataset_replay` is explicitly a rendering
reference. Record the mode with every result.

The historical standalone recorder and CPU-test animation are under `.legacy`.
The `alpha_gym.simulations.isaac` package contains the scene, provider, and
rendering implementations. The PowerShell tools launch those implementations.
