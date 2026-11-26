# risegym

Multi-sim robotics research framework targeting four directions:
**dexterous grasping**, **object-centric manipulation + sim2real**,
**interactive articulated object modeling**, and
**long-horizon mobile manipulation**.

Built around three real-robot embodiments — **Franka Panda**,
**LEAP Hand**, **Stretch-3** — and three simulator backbones —
**ManiSkill3** (primary), **Isaac Lab**, **PyBullet** (tertiary).

## Architecture

```
risegym/
├── third_party/          # vetted upstream repos (git submodules)
│   ├── ManiSkill          haosulab/ManiSkill (Apache-2.0)
│   ├── LEAP_Hand_Sim      leap-hand/LEAP_Hand_Sim (MIT)
│   ├── LIBERO             Lifelong-Robot-Learning/LIBERO (MIT)
│   ├── RoboCasa           robocasa/robocasa (MIT)
│   └── stretch_mujoco     hello-robot/stretch_mujoco (Apache-2.0)
├── risegym/
│   ├── sim_adapters/     SimBackend ABC + ManiSkill / IsaacLab / PyBullet
│   ├── embodiments/      Franka / LEAP / Stretch specs (cross-sim)
│   ├── tasks/            TaskSpec schema + per-direction suites
│   ├── assets/           registry resolves URIs → third_party/ paths
│   ├── domain_randomization/   light/texture/dyn DR scaffold
│   ├── sim2real/         calibration, action remap, deploy (dry-run)
│   ├── policies/         LeRobot-shaped dataset I/O + BC reference
│   └── evaluation/       runner emits sim×robot×task CSV
├── surveys/              alpha_review outputs (4 directional surveys)
├── docs/                 design docs (REPO_INTEGRATION, BENCHMARK_TABLE, ...)
└── tests/                pytest — sub-trees for ABC, third_party, tasks
```

## Quick start

```bash
# 1. Clone with submodules
git clone <this-repo> risegym
cd risegym
git submodule update --init --recursive

# 2. Two conda envs (because alpha_review needs Python 3.12 and ManiSkill needs 3.10)
#    a. Survey env (alpha_research) — already set up if you have alpha_review installed.
#    b. Sim env:
conda activate maniskill        # or: conda create -n risegym python=3.10
PYTHONPATH= pip install -e ".[dev,pybullet]"

# 3. Verify
PYTHONPATH= pytest -q tests/    # all 14+ tests should pass

# 4. Eval matrix (zero-policy smoke; will report 0% success with status=ok)
PYTHONPATH= python -m risegym.evaluation.runner --episodes 1
```

> **PYTHONPATH gotcha:** the user's shell sets `PYTHONPATH` to the `arobot`
> conda env's site-packages. Always prefix `PYTHONPATH=` when running risegym
> in the `maniskill` env, or unset it in your shell.

## Local dashboard

From the repository root, start the local server.

```bash
python3 -m tools.replay_server
```

Open the dashboard at [127.0.0.1:8000](http://127.0.0.1:8000/).

### Recordings

**Recordings** opens at `outputs/`. Browse folders in **Files**, select an MP4 to play it, and use **Refresh** after generating new files. Use **Choose folder** to browse elsewhere, including the older `output/` directory, or **Open recording** to pick a single MP4. Playback only requires standard Python and a browser.

To generate recordings, activate the simulation environment from the quick start and install the video dependencies with `PYTHONPATH= pip install -e ".[data]"`. Run the examples from the repository root.

| Command | Recording |
| --- | --- |
| `PYTHONPATH= python examples/offline_render_tabletop.py` | `outputs/tabletop_render_output.mp4` |
| `PYTHONPATH= python examples/offline_render_uplook.py` | `outputs/uplook_render_output.mp4` |
| `PYTHONPATH= python examples/dual_view_render.py` | `outputs/uplook_dual_view.mp4` |
| `PYTHONPATH= python examples/offline_render.py` | `outputs/offline_render_output.mp4` |

### Live control

Start the dashboard with the command above. In **Live control**, choose an environment and a control mode, then click **Start**. Focus the camera to use the keyboard. Tap a movement key for one nudge or hold it to keep moving. Combine keys to move diagonally, drive and turn, or move the arm while driving Fetch. Opposite directions cancel. Releasing the keys or leaving the camera stops sending movement commands. **Reset** restarts the scene, **Stop** releases the simulator, and `Esc` releases keyboard focus.

| Control mode | Keyboard |
| --- | --- |
| End effector | `↑` / `↓` move forward or back, `←` / `→` move left or right, `R` / `F` move up or down. Movement uses robot-base axes and holds orientation. |
| Joints | `1`–`7` select a joint, `↑` / `↓` nudge it. |
| Both modes | `[` / `]` open or close the gripper. In Fetch ReplicaCAD, `W` / `S` drive and `A` / `D` turn the base. |

The dashboard can launch an executable configured through `--sim-python` or `RISEGYM_SIM_PYTHON`. It also discovers a checkout-local `.risegym/sim-python` launcher, the current Python, or a compatible local virtual environment. A launcher can set renderer and asset environment variables before invoking Python. For example, from the repository root run `python3 -m tools.replay_server --sim-python /path/to/maniskill/bin/python`.

Live control uses ManiSkill and Pillow. The `[data]` extra installs Pillow through `imageio`. See the [ManiSkill macOS setup guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/macos_install.html) for Vulkan setup. Download `ycb` for Franka Uplook and `ReplicaCAD` for Fetch in the simulator environment.

```bash
PYTHONPATH= python -m mani_skill.utils.download_asset ycb
PYTHONPATH= python -m mani_skill.utils.download_asset ReplicaCAD
```

## Adding a new sim backend

1. Subclass `risegym.sim_adapters.base.SimBackend` in a new file under
   `risegym/sim_adapters/<name>_backend.py`.
2. Implement the ~10 abstract methods. Use lazy imports for any heavy deps
   so an uninstalled backend never breaks `import risegym`.
3. Add a `tests/sim_adapters/test_<name>.py` with `pytest.importorskip` for
   the optional dep.

## Adding a new robot

1. Add a Python factory under `risegym/embodiments/<name>.py` returning an
   `EmbodimentSpec`. The `urdf_path` should resolve into `third_party/`.
2. Register it in `risegym/embodiments/__init__.py::REGISTRY`.

## Adding a new task

1. Add the upstream repo to `third_party/` via `git submodule add`, after
   recording its license + maintenance status in
   `docs/REPO_INTEGRATION.md`.
2. Add a Python module under `risegym/tasks/<direction>/<name>.py` defining
   a `TaskSpec` and calling `risegym.tasks.register(SPEC)`.
3. Add a smoke test under `tests/tasks/test_<direction>.py`.

## Status by milestone

- [x] M0 — install + skeleton
- [x] M1 — alpha_review surveys (`surveys/{dexterous_grasping,object_centric_sim2real}/`)
- [x] M2 — synthesis (long-horizon survey at `~/research/research_projects/surveys/long-horizon-manipulation-benchmarks/`)
- [x] M2.5 — `docs/REPO_INTEGRATION.md` + 5 submodules under `third_party/`
- [x] M3 — `SimBackend` ABC + ManiSkill + PyBullet + IsaacLab (skeleton)
        + Franka / LEAP / Stretch embodiments + asset registry
- [x] M4 — `TaskSpec` + 1 task per direction
- [x] M5 — sim2real shims + BC reference + eval runner
- [x] M6 — taxonomy + LeRobot v2 data format + data_gen pipeline +
        teleop drivers + COLOSSEUM perturbations + 5-tier test layout +
        new embodiments (allegro, fetch, dual_franka, trifinger) +
        long_horizon task tier; see `docs/{TAXONOMY,DATA_FORMAT,EVAL_PROTOCOL}.md`
- [ ] M7 — RL teacher + scripted + MimicGen generators; per-direction
        predicates + splits + COLOSSEUM perturbations wired through DR;
        BC + diffusion policy in eval runner; data scale to per-task targets
- [ ] M8 — CALVIN, FurnitureBench, GemBench, FMB, MoDeSuite, DexGraspNet,
        DexArt submodules + tasks; Quest3 + GELLO drivers; HF dataset mirror
- [ ] M9 — sim2real on Franka + LEAP; ALOHA driver; leaderboard

See `~/.claude/plans/misty-snuggling-noodle.md` for the full roadmap.
