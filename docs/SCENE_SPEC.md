# Scene Architecture: SceneSpec → Interpreters → Middleware → Planning

alpha_gym owns its scenes. A task is no longer a simulator env-id: it is a
**SceneSpec** (YAML) loaded by a **per-simulator interpreter**, driven
through **one middleware API**, with **sim-agnostic motion planning** on
top. The same scene + seed produces the same named entities and the same
initial placements on every backend.

```
scenes/library/*.yaml   (L1: unified description; robots stay standard URDF)
        │
scenes/interpreters/    (L2: maniskill / pybullet / isaaclab loaders)
        │
SimBackend middleware   (L3: reset/step + named-entity state API + projection)
        │
alpha_gym/planning/     (L4: mplib planner + per-sim executors + experts)
```

## L1 — SceneSpec (`alpha_gym/scenes/spec.py`)

Format decision: **own YAML schema referencing standard URDF robot files**.
URDF alone cannot describe worlds/cameras/task semantics; SDF has no SAPIEN
path; USD is unreadable by PyBullet — so the scene schema is ours and the
robot leaves stay URDF (per-backend variants where mesh formats force it:
PyBullet loads obj/stl/dae only, so e.g. Franka uses `pybullet_data`'s
obj-mesh panda via `extras["urdf_variants"]["pybullet"]`).

A scene declares: `workspace` (owned table with top at z=0 + ground, robot
base at the ORIGIN — an mplib planning constraint), `robots` (embodiment
references), `entities` (box/sphere/cylinder/mesh/urdf/site with seeded
`spawn` distributions), `cameras`, and the **task bindings**:

```yaml
task:
  success: {name: cube_lifted_to_target, extras: {lift_threshold_m: 0.10}}
  projection:                       # predicate keys ← NAMED entity state
    cube_pose: {entity: cube, attr: pos}
    target_xy: {entity: goal, attr: pos.xy}
    object_to_target_dist: {distance: [cube, goal]}
    door_qpos: {entity: cabinet, attr: joint_qpos, joint: joint_0}
    rot_error_rad: {rot_error: [cube, goal]}
```

Spawn sampling runs in the middleware with the episode seed
(`sample_spawns`) — every simulator receives the SAME concrete poses.
Quaternions are wxyz everywhere, canonicalized to the qw≥0 hemisphere
(PyBullet canonicalizes; SAPIEN returns as-set; q ≡ −q).

Asset URIs: `partnet://<id>`, `maniskill_asset://<rel>`,
`maniskill_data://<rel>`, `pybullet_data://<rel>`, `submodule://`,
`file://`, `http(s)://` — resolved by `alpha_gym/assets/registry.py`.

## L2 — Interpreters (`alpha_gym/scenes/interpreters/`)

- **maniskill.py** — one generic registered env `AlphaGymScene-v1` builds
  any spec (`scene.actors` / `scene.articulations` are the handles).
- **pybullet.py** — direct construction; xyzw↔wxyz confined to this file.
- **isaaclab.py** — TWO layers: `translate_scene` (pure-python cfg plan,
  unit-tested everywhere) and `assemble` (**verify on Isaac box**). Isaac
  Sim does not install on this WSL2 machine — the documented pip attempt
  (`isaacsim-core` from pypi.nvidia.com, isolated venv) fails at the
  package level, as NVIDIA does not support WSL2. Finish `assemble` +
  `IsaacLabBackend.reset/step` on an Isaac-capable machine; every Isaac
  claim in the code is marked.

## L3 — Middleware

`SimBackend` (unchanged reset/step/close/apply_dr contracts) gains the
**named-entity state API**: `entity_names`, `get_entity_pose` (7D wxyz),
`set_entity_pose`, `get_joint_qpos`, `get_joint_open_frac`,
`get_robot_qpos`. `scenes/projection.py` evaluates a spec's bindings
through that API into `info` each step — success evaluation is therefore
IDENTICAL code on every simulator (the per-ManiSkill-env-id projector
system was deleted).

`make(task_id, backend=...)` / runner `--backend {maniskill,pybullet,isaaclab}`
runs any owned-scene task on any backend that passes the **capability
gate** (`scenes/support.py`): robot registered/loadable, assets present,
mesh formats valid — otherwise `UnsupportedRobotError` naming which
backends DO support the robot and what to install/convert (with
close-match suggestions for uid typos).

## L4 — Planning (`alpha_gym/planning/`)

`MotionPlanner` wraps mplib 0.1.1 (URDF in → joint trajectories out; the
simulator is not involved, so ONE planner serves every backend). Executors
turn trajectory rows into per-sim joint-position targets 1:1 with control
steps. Baked-in mplib gotchas: explicit SRDF required (autogeneration is
refused), `current_qpos` copied (in-place mutation), move-group-only rows,
robot base at origin.

Bindable experts (`planning/experts/`) get `bind(backend, spec)` per
episode from the generator/runner and read exact state through the
middleware. `PickCubeExpert` (plan → screw-descend → grasp → lift-to-goal):

- succeeds 3/3 on ManiSkill AND 3/3 on PyBullet at the same scene/seed;
- scores **1.00** through the runner CLI over random train-split seeds
  (`--policy scripted:pick_cube_expert`);
- open-loop replay of a recorded demo reproduces success with 0.0000 qpos
  drift (determinism pin, tested).

## Honest findings (measured, tested, documented)

- **Single-frame MLP BC is closed-loop unstable on contact-precise tasks**:
  qpos-error feedback with gain > 1 (exponential divergence from t≈20),
  not fixed by tight fitting, a time feature, or input-noise augmentation
  (`train_bc --qpos-noise`). This is the known motivation for
  action-chunking/diffusion policies — the M7 roadmap item. BC is asserted
  mechanically end-to-end; no success-rate is claimed for it.
- **Cross-sim physics differs** even with identical geometry, thresholds,
  and initial states: cross-backend rows measure sim transfer, never the
  "same experiment" (per-cell `sim` column records the engine).
- In-hand tasks' success switched from the upstream envs' criteria to
  alpha_gym's rot-error predicate on OWNED sampled goals — a benchmark
  version change, recorded in the task metadata.

## Adding a scene / running cross-backend

```bash
# any owned-scene task, any backend
python -m alpha_gym.benchmarks.evaluation.runner \
    --filter "implementation_status=implemented" --episodes 5 \
    --backend pybullet --out-dir eval_out/pb

# expert demos on either sim
python -m tools.data_gen.collect --task object_centric.franka_tabletop \
    --method scripted --out demos/pick  # + collect(policy=PickCubeExpert(), backend=...)
```

New scene: drop a YAML in `alpha_gym/scenes/library/`, reference an
embodiment + predicates that exist, and every interpreter can load it —
`tests/unit/test_isaac_translation.py::test_every_library_scene_translates`
and the cross-sim parity suite pick it up automatically.
