# alpha_gym

Multi-sim robotics research framework targeting four directions:
**dexterous grasping**, **object-centric manipulation + sim2real**,
**interactive articulated object modeling**, and
**long-horizon mobile manipulation**.

Built around three real-robot embodiments — **Franka Panda**,
**LEAP Hand**, **Stretch-3** — and three simulator backbones —
**ManiSkill3** (primary), **Isaac Lab**, **PyBullet** (tertiary).

## Architecture

```
alpha_gym/
├── third_party/          # vetted upstream repos (git submodules)
│   ├── ManiSkill          haosulab/ManiSkill (Apache-2.0)
│   ├── LEAP_Hand_Sim      leap-hand/LEAP_Hand_Sim (MIT)
│   ├── LIBERO             Lifelong-Robot-Learning/LIBERO (MIT)
│   ├── RoboCasa           robocasa/robocasa (MIT)
│   └── stretch_mujoco     hello-robot/stretch_mujoco (Apache-2.0)
├── alpha_gym/
│   ├── scenes/           SceneSpec (YAML) + per-sim interpreters + projection
│   │   ├── library/              owned scene definitions (one per task)
│   │   ├── interpreters/         maniskill / pybullet / isaaclab loaders
│   │   └── support.py            capability gate (UnsupportedRobotError + suggestions)
│   ├── planning/         mplib motion planner + per-sim executors + experts
│   ├── simulations/      SimBackend ABC + ManiSkill / IsaacLab / PyBullet adapters
│   │   ├── obs_utils.py          shared torch→numpy / qpos / zero-policy helpers
│   │   ├── headless.py           software-Vulkan (lavapipe) fallback for WSL/CI
│   │   ├── embodiments/          Franka / LEAP / Stretch / … specs (cross-sim)
│   │   ├── domain_randomization/ LIVE DR: 12/14 COLOSSEUM axes on ManiSkill
│   │   └── sim2real/             calibration, action remap, deploy (dry-run)
│   ├── envs/             interactive envs: ManiSkillEnv / TableEnv / UplookEnv
│   │   └── uplook_scenes/        saved YCB-clutter scene records (JSON)
│   ├── assets/           registry resolves URIs → third_party/ paths
│   ├── benchmarks/       TaskSpec schema + per-direction task suites
│   │                     (implementation_status enforced: implemented /
│   │                      smoke_placeholder / spec_only)
│   │   └── evaluation/           runner + splits (train/test seed partitions)
│   └── baselines/        LeRobot-shaped dataset I/O + BC reference
│       ├── data_gen/             demo-generation pipeline + format adapters
│       └── teleop/               keyboard / spacemouse / quest3 / … drivers
├── surveys/              alpha_review outputs (4 directional surveys)
├── docs/                 design docs (REPO_INTEGRATION, BENCHMARK_TABLE, ...)
└── tests/                pytest — sub-trees for ABC, third_party, tasks
```

## Quick start

```bash
# 1. Clone with submodules
git clone <this-repo> alpha_gym
cd alpha_gym
git submodule update --init --recursive

# 2. Two conda envs (because alpha_review needs Python 3.12 and ManiSkill needs 3.10)
#    a. Survey env (alpha_research) — already set up if you have alpha_review installed.
#    b. Sim env:
conda activate maniskill        # or: conda create -n alpha_gym python=3.10
PYTHONPATH= pip install -e ".[dev,pybullet]"

# 3. Verify
PYTHONPATH= pytest -q tests/    # 210+ tests, all green (live sim tests
                                # run headless via the lavapipe fallback)

# 4. Eval matrix on the implemented core (zero-policy smoke)
PYTHONPATH= python -m alpha_gym.benchmarks.evaluation.runner --episodes 1 \
    --filter "implementation_status=implemented" --out-dir eval_out
```

> **PYTHONPATH gotcha:** the user's shell sets `PYTHONPATH` to the `arobot`
> conda env's site-packages. Always prefix `PYTHONPATH=` when running alpha_gym
> in the `maniskill` env, or unset it in your shell.

## Adding a new sim backend

1. Subclass `alpha_gym.simulations.base.SimBackend` in a new file under
   `alpha_gym/simulations/<name>_backend.py`.
2. Implement the ~10 abstract methods. Use lazy imports for any heavy deps
   so an uninstalled backend never breaks `import alpha_gym`.
3. Add a `tests/unit/test_<name>.py` with `pytest.importorskip` for
   the optional dep.

## Adding a new robot

1. Add a Python factory under `alpha_gym/simulations/embodiments/<name>.py` returning an
   `EmbodimentSpec`. The `urdf_path` should resolve into `third_party/`.
2. Register it in `alpha_gym/simulations/embodiments/__init__.py::REGISTRY`.

## Adding a new task

1. Add the upstream repo to `third_party/` via `git submodule add`, after
   recording its license + maintenance status in
   `docs/REPO_INTEGRATION.md`.
2. Add a Python module under `alpha_gym/benchmarks/<direction>/<name>.py` defining
   a `TaskSpec` and calling `alpha_gym.benchmarks.register(SPEC)`.
3. Add a smoke test under `tests/unit/test_task_specs.py`.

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
- [x] M6.5 — deep-refactor hardening: real success predicates via state
        projection; LIVE COLOSSEUM DR (12/14 axes) with per-reset re-apply;
        train/test seed splits (novel_* error until implemented per task);
        LeRobot-v2 layout fixed (timestamp seconds, depth/contact/tactile
        persisted, next.success); one success definition for demos + eval;
        seeded/normalized BC v2 checkpoints; implementation_status enforced
        (8 implemented / 1 smoke / 22 spec-only); Allegro + TriFinger
        in-hand tasks now real
- [x] M6.75 — scene-description architecture: owned YAML SceneSpecs for
        all 8 implemented tasks; per-sim interpreters (ManiSkill +
        PyBullet live 8/8; Isaac translation layer, assembly
        verify-on-Isaac-box); unified middleware state API + declarative
        projection (per-env-id projectors deleted); capability gate with
        actionable errors; mplib planning layer + per-sim executors;
        PLANNED PICK-CUBE EXPERT: 3/3 on both sims, 1.00 through the
        runner — first real success numbers; see docs/SCENE_SPEC.md
- [ ] M7 — action-chunking/diffusion policy (single-frame MLP BC is
        measurably closed-loop unstable on contact tasks — see
        docs/SCENE_SPEC.md findings); RL teacher + MimicGen generators;
        per-task novel_* splits; data scale to per-task targets
- [ ] M8 — CALVIN, FurnitureBench, GemBench, FMB, MoDeSuite, DexGraspNet,
        DexArt submodules + tasks; Quest3 + GELLO drivers; HF dataset mirror
- [ ] M9 — sim2real on Franka + LEAP; ALOHA driver; leaderboard

See `~/.claude/plans/misty-snuggling-noodle.md` for the full roadmap.
