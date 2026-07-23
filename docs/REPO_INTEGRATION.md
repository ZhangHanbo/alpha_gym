# M2.5 — Upstream Repo Integration

This doc records the upstream sim/benchmark/dataset repos vetted for `alpha_gym` and how each is integrated. The plan is "build on upstream, never reimplement". Default integration path is **git submodule under `third_party/` + thin wrapper in `alpha_gym/`**. Vendor-copying is forbidden.

**Self-approved at GATE-2** by the user's instruction to push through without waiting.

## Selection Criteria (every entry below passes)

1. Permissive license (MIT / Apache-2.0 / BSD).
2. Maintenance signal — recent commit, or stable + no known critical bugs.
3. Big-org or research-group backing.
4. Clean import surface — `pip install -e .` or path import.
5. Compatible with our `SimBackend` ABC (gym envs / URDF / programmatic API).
6. Asset license also passes #1.

## Vetted Repos

### Common simulators

#### haosulab/ManiSkill
- URL: https://github.com/haosulab/ManiSkill
- License: Apache-2.0
- Owner: Hillbot Inc. / UCSD (Hao Su's group)
- Status: very active (RSS 2025)
- Pinned: tracking `main` HEAD at submodule add time; users should `git submodule update` deliberately
- Why: primary GPU-parallel sim backbone; alpha_gym already wraps `mani_skill` v3
- How we use it: **submodule** (also pip-installed for the runtime) — submodule gives us source access for URDFs, demo scripts, and reading task internals when wrapping
- Wrap target: `alpha_gym/simulations/maniskill_backend.py`
- Assets shipped: many demo scenes; YCB and PartNet-Mobility are downloaded on demand by ManiSkill's asset registry

#### isaac-sim/IsaacLab
- URL: https://github.com/isaac-sim/IsaacLab
- License: BSD-3-Clause
- Owner: NVIDIA
- Status: very active (multi-team)
- Pinned: lazy — we do **not** submodule by default (repo is multi-GB and requires Isaac Sim runtime which is gigabytes more). Document install in `docs/SETUP.md`; wrap via `pip install` discovery + lazy import.
- Wrap target: `alpha_gym/simulations/isaaclab_backend.py`
- How we use it: **pip-discover** (no submodule). Tests use `pytest.importorskip("isaaclab")`.

#### bulletphysics/bullet3 (PyBullet)
- URL: https://github.com/bulletphysics/bullet3
- License: zlib (permissive)
- Owner: Bullet community
- Status: stable, low velocity but maintained
- Pinned: pip-install only. PyBullet via pip (`pybullet>=3.2`) is canonical.
- Wrap target: `alpha_gym/simulations/pybullet_backend.py`
- How we use it: **pip-only** (no submodule).

### Dexterous grasping

#### leap-hand/LEAP_Hand_Sim
- URL: https://github.com/leap-hand/LEAP_Hand_Sim
- License: MIT
- Owner: Kenneth Shaw (CMU); LEAP Hand project (RSS 2023)
- Status: stable (paper-companion code). Active for sim2real reference.
- Why: ships LEAP Hand URDF + IsaacGym envs + sim2real deployment pipeline. URDF is the canonical source (used by HANDFUL, DexGraspNet evaluations).
- How we use it: **submodule**. We use the URDF + the `assets/` mesh files. The IsaacGym envs are reference only.
- Wrap target: `alpha_gym/simulations/embodiments/leap.py`; URDF resolved into `third_party/LEAP_Hand_Sim/assets/`.
- Risks: repo is geared at IsaacGym — for ManiSkill/SAPIEN we only need URDF; document the USD collision-filter caveat for any Isaac Lab use.

#### PKU-EPIC/DexGraspNet (and DexGraspNet 2.0 follow-up)
- URL: https://github.com/PKU-EPIC/DexGraspNet
- License: MIT
- Owner: PKU EPIC group
- Status: maintained, follow-up DexGraspNet 2.0 in 2024
- Why: largest open dexterous grasp dataset; widely used for evaluation
- How we use it: **submodule** for the grasp generation utilities + dataset loader; the actual grasp database is large and lazy-downloaded via `assets/registry.py`.
- Wrap target: `alpha_gym/benchmarks/dexterous/grasp_dexgraspnet.py`

#### Kami-code/dexart-release (DexArt)
- URL: https://github.com/Kami-code/dexart-release
- License: MIT
- Owner: Chen Bao / DexArt CVPR 2023 team
- Status: paper-companion; stable
- Why: canonical dexterous-articulated benchmark on SAPIEN with seen/unseen object splits
- How we use it: **submodule** — read task definitions (Faucet, Bucket, Laptop, Toilet) and reuse asset ids; reimplement env wrapping in our TaskSpec layer.
- Wrap target: `alpha_gym/benchmarks/dexterous/cabinet_open.py` and friends

### Object-centric manipulation + sim2real

#### Lifelong-Robot-Learning/LIBERO
- URL: https://github.com/Lifelong-Robot-Learning/LIBERO
- License: MIT
- Owner: UT Austin (Roberto Martín-Martín, Yuke Zhu group) + community
- Status: very active; the de-facto VLA evaluation suite
- Why: 130+ language-conditioned tasks; standard for VLA papers; cleanly factored task suites (LIBERO-Goal, LIBERO-Object, LIBERO-Spatial, LIBERO-10, LIBERO-Long)
- How we use it: **submodule**; pull task BDDL files; wrap envs through ManiSkill backend.
- Wrap target: `alpha_gym/benchmarks/object_centric/libero_pick.py`

#### huggingface/lerobot
- URL: https://github.com/huggingface/lerobot
- License: Apache-2.0
- Owner: Hugging Face
- Status: very active; standard policy + dataset format for the open community
- Why: dataset I/O standard (LeRobotDataset), datasets hub, BC/Diffusion/ACT references
- How we use it: **pip-install** (`pip install lerobot`). Don't submodule — too heavy and the API is what matters. For dataset I/O only.
- Wrap target: `alpha_gym/baselines/dataset_io.py`

### Articulated objects

#### PartNet-Mobility / SAPIEN
- URL: https://sapien.ucsd.edu (PartNet-Mobility dataset; loaded natively by SAPIEN/ManiSkill)
- License: CC-BY-NC 4.0 for assets — **NON-COMMERCIAL**, flag for user
- Owner: UCSD / Hao Su group
- Status: stable
- Why: ~2000 articulated objects across 46 categories; native SAPIEN loader
- How we use it: **NOT a submodule** — assets are hosted on SAPIEN's server. Asset registry pulls per-id zips on demand into `~/.maniskill/data/` (ManiSkill convention).
- Wrap target: `alpha_gym/benchmarks/articulated/door_open.py`, `drawer_pull.py`
- License risk: asset license is **CC-BY-NC** — research use OK, commercial use is **not**. Recorded in `docs/LICENSES.md`. Follow-up: confirm with user if commercial use ever needed.

#### PKU-EPIC/GAPartNet
- URL: https://github.com/PKU-EPIC/GAPartNet
- License: MIT (code) + asset licenses inherited
- Owner: PKU EPIC
- Status: maintained
- Why: combines PartNet-Mobility + AKB-48 with part-level affordance labels
- How we use it: **submodule** for the loader + part annotations; assets pulled separately.
- Wrap target: `alpha_gym/benchmarks/articulated/` shared utilities

### Mobile manipulation

#### robocasa/robocasa
- URL: https://github.com/robocasa/robocasa
- License: MIT
- Owner: Stanford + NVIDIA (Yuke Zhu, Roberto Martín-Martín)
- Status: very active (RoboCasa365 follow-up)
- Why: 120+ kitchens, 2500+ household objects, cross-embodiment (Stretch + humanoids), strong demonstration generation
- How we use it: **submodule** — repo is large but assets are the asset registry's source of truth for kitchens. Direct use of the scene wizard.
- Wrap target: `alpha_gym/benchmarks/mobile/robocasa_pickplace.py`
- Risks: robosuite/MuJoCo native; ManiSkill port is non-trivial (see plan risk #2). Initial use is mujoco backend through robosuite; ManiSkill migration is a stretch deliverable.

#### hello-robot/stretch_mujoco
- URL: https://github.com/hello-robot/stretch_mujoco
- License: Apache-2.0
- Owner: Hello Robot Inc.
- Status: active
- Why: official Stretch-3 MuJoCo simulation stack with calibrated cameras + Lidar + RoboCasa kitchen wizard integration
- How we use it: **submodule**; URDF + MuJoCo XML resolve from here.
- Wrap target: `alpha_gym/simulations/embodiments/stretch.py`; `alpha_gym/benchmarks/mobile/`

#### facebookresearch/home-robot (HomeRobot)
- URL: https://github.com/facebookresearch/home-robot
- License: MIT
- Owner: Meta FAIR
- Status: active
- Why: open-vocabulary mobile manipulation reference stack; HSSD scene support; Stretch-aligned
- How we use it: **submodule** (selectively — agents folder for the OVMM evaluation reference; we won't depend on full Habitat at first)
- Wrap target: `alpha_gym/benchmarks/mobile/nav_then_pick.py`

## Repos referenced but NOT integrated yet

- `roboverseorg/RoboVerse` — referenced for inspiration (multi-sim abstraction); we do **not** depend.
- `StanfordVL/OmniGibson` (BEHAVIOR-1K) — heavy Isaac Sim dependency; defer to a later milestone unless a survey strongly motivates it.
- `ArticulateAnything/articulate-anything` — research code, less maintained; we use the conceptual idea (auto-articulation from VLM) but don't integrate yet.
- `huggingface/Open6DOR`, `Lightwheel/Arena` — surveys may or may not surface; revisit at M2 review if user requests.

## Submodule additions actually performed (this session)

| Repo | Path | Pinned to |
|---|---|---|
| haosulab/ManiSkill | `third_party/ManiSkill` | branch `main` HEAD at submodule-add time |
| leap-hand/LEAP_Hand_Sim | `third_party/LEAP_Hand_Sim` | branch `master` HEAD |
| Lifelong-Robot-Learning/LIBERO | `third_party/LIBERO` | branch `master` HEAD |
| robocasa/robocasa | `third_party/RoboCasa` | branch `main` HEAD |
| hello-robot/stretch_mujoco | `third_party/stretch_mujoco` | branch `main` HEAD |

The remaining vetted repos (DexGraspNet, dexart-release, GAPartNet, home-robot) are listed in this doc but **not yet** added as submodules — they will be added at the start of their respective M4 task suites to limit clone size and keep the initial check-out fast.

## Wrap-not-fork policy

- Default: submodule + thin Python wrapper in `alpha_gym/<layer>/`. Never edit code inside `third_party/`.
- Allowed exception: if a submoduled repo blocks a critical interface, fork to `<your-gh>/<repo>-alpha_gym`, point the submodule at the fork, document the patch here, and open an upstream PR.
- Pin discipline: every submodule should be pinned to a known-good commit; CI runs `git submodule status`.

## License Aggregation (`docs/LICENSES.md` to follow)

| Component | License | Notes |
|---|---|---|
| ManiSkill | Apache-2.0 | code + most assets |
| LEAP_Hand_Sim | MIT | URDF + meshes |
| LIBERO | MIT | code + BDDL task descriptions |
| RoboCasa | MIT | code + most assets |
| stretch_mujoco | Apache-2.0 | code + Stretch URDF |
| PartNet-Mobility (assets) | CC-BY-NC 4.0 | **research-only**; flag for commercial use |
| YCB | CC-BY 4.0 | non-restrictive |

User-flag follow-up: PartNet-Mobility's NC clause means any commercial deployment of alpha_gym must either (a) avoid PartNet-Mobility assets or (b) negotiate licensing.
