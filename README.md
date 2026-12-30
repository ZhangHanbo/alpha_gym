# Alpha Gym 1.0

A common episode interface for robot simulation, demonstration collection and reproducible evaluation.

**Playground** lets you change the scene, controller or seed. **Benchmark** binds a versioned protocol to a population of cases, native action and observation contracts, stopping rules and a scoring procedure. Both use the same simulator adapters. You can inspect any public benchmark case in the dashboard. Interactive runs and recordings are always exploratory.

[Install and run](docs/ENVIRONMENTS.md) · [Python API](docs/API.md) · [CLI](docs/CLI.md) · [Recordings](docs/RECORDING.md) · [RUA training data](docs/DATA_ENGINE_RUA.md) · [Data engine](docs/DATA_ENGINE_V2.md) · [Paired decisions v2.1](docs/DATA_ENGINE_V21.md) · [Pilot workflow](docs/DATA_ENGINE.md) · [Benchmark cards](docs/BENCHMARKS.md) · [Migration](docs/MIGRATION.md)

## Start locally

From a checkout with Python 3.11, install into a fresh environment. The core package can enumerate cases without simulator dependencies. The PyBullet extra adds local Franka and Flexiv simulations.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[pybullet]'
alpha-gym-rollout --list-benchmarks
alpha-gym-dashboard --port 8000
```

Open [the workspace](http://127.0.0.1:8000/). In **Simulator**, choose **Playground → Dual Franka → Block transfer** and click **Load task**. Once the camera appears, click it and hold **R** briefly to move. Choose **Reset & record** to capture a fresh run, or **Start recording** if you are still at the initial state. **Save recording** returns control in the same scene. **View recording** opens [offline playback](docs/RECORDING.md).

## Select a case

<!-- alpha-gym:environments -->
| Environment | Robot | Playground | Benchmark |
| --- | --- | --- | --- |
| `dual_franka` | Dual Franka Panda | Free play, block transfer, 258 historical programs | `franka_dual_pnp_compose/v1` · 24 programs |
| `dual_flexiv` | Dual Flexiv R1 + UMI3 | free play, t08 | — |
| `autolife` | Autolife | free play, mobile push | — |
| `libero_classic` | Franka Panda | — | `libero_classic/v1` · 130 tasks |
| `libero_pro` | Franka Panda | Seeded reset | `libero_pro/v1` · 160 tasks |
| `robocasa365` | PandaOmron | Custom kitchens and 48 exploration tasks | `robocasa365/v1` · 317 tasks |
| `behavior_1k` | R1Pro | Train and public development | `behavior_1k/2026` · 100 tasks |
<!-- alpha-gym:end -->

The 258 historical Franka programs stay in Playground. The ordered composition benchmark uses separate development and evaluation programs. The external benchmarks have independent runtime installations. [Runtime support and verification scope](docs/BENCHMARKS.md) details the available cases and current limitations.

```python
import alpha_gym as gym

tasks = gym.list_tasks("libero_pro", suite="goal", perturbation="task")
states = gym.list_instances("libero_pro", task=tasks[0])
case = gym.resolve_case("libero_pro", task=tasks[0], instance=states[17])
print(case.record())
```

The same object can be passed to `gym.make_env(case)` in the [matching LIBERO-Pro runtime](docs/LIBERO.md). Try a complete local control tick with PyBullet.

```python
import alpha_gym as gym
from alpha_gym.simulations.pybullet.action import hold_action

case = gym.resolve_case("dual_franka", task="block_transfer", seed=3)
with gym.make_env(case) as env:
    observation, reset_info = env.reset()
    observation, reward, terminated, truncated, info = env.step(hold_action().values)
    print(info["success"], terminated, truncated, env.render()["rgb"].shape)
```

## Evaluate a policy

For [Dual Franka ordered composition](docs/FRANKA_BENCHMARK.md), start with development cases. The [hold baseline](alpha_gym/baselines/hold.py) demonstrates the action contract. It is designed to hold position and makes no attempt to solve the task.

```sh
alpha-gym-rollout --env franka_dual_pnp_compose/v1 --split dev --export-cases dev.jsonl
alpha-gym-rollout --batch dev.jsonl --policy alpha_gym.baselines.hold:franka \
  --policy-version hold-v1 --max-steps 1 --output dev-check.jsonl
```

The short check above is diagnostic. Use `alpha-gym-franka-eval` for a complete Franka split and `alpha-gym-benchmark` for [external protocols](docs/EXTERNAL_EVALUATION.md). Both preserve failed attempts. A rollout budget, manual correction or privileged planner result cannot substitute for protocol scoring. Use the [report template](docs/REPORT.md) to disclose the split, policy, coverage and failures.

## Project guide

- [Architecture](docs/ARCHITECTURE.md) explains how the catalog, simulators and evaluation code interact.
- [Remote workers](docs/REMOTE_WORKERS.md) covers private SSH deployment and prestarted workers. [MobilePush](docs/MOBILE_PUSH.md) describes the archive and terminal diagnostic.
- [Installation details](docs/SETUP.md), [native controls](docs/CONTROL_AND_EVALUATION_CONTRACT.md) and [batch diagnostics](docs/BATCH_EVALUATION.md) cover advanced workflows.
- [Asset and dependency notices](docs/THIRD_PARTY.md) list upstream code, task metadata and resources that require separate access. Read these before redistribution.

Use `uv sync --locked --extra dev --extra video --extra data` for development. Run `python -m pytest -q -m 'not gpu'` inside that environment. Native optional integration suites require their own runtimes. Rebuild the table with `python -m tools.support_matrix` after a catalog change.
