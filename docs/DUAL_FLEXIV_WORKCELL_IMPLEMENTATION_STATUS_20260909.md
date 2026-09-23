# Dual-Flexiv Workcell Composition Benchmark — Implementation Status

Date: 2026-09-09  
Status: software preflight implemented; canonical physical data generation intentionally blocked at G0

## 1. Delivered scope

The implementation lives in
`alpha_gym/benchmarks/causal_dual_flexiv_workcell/` and implements the
software-side contracts from the benchmark plan:

- 8 meaningful workcell mission schemas, 28 parameterized mission bindings,
  and a finite ontology of 36 atomic subgoals (`z_id`).
- State-conditioned Goal Graph generation, including concurrency, branches,
  holds, resource constraints, and multiple legal topological orders.
- PDDL 2.1 problem generation from full simulator state, Tamer planning, and an
  independent Unified Planning validation pass. Mission-specific transfer
  predicates prevent a planner from taking semantically invalid shortcuts.
- Exact 14,100-episode selection population with deterministic IDs and random
  streams: train 6,600; validation 300; and six 1,200-episode test splits for
  ID, composition OOD, graph OOD, state OOD, language OOD, and visual OOD.
- Dual-Flexiv IK-to-14-DOF RRTConnect motion planning, dense edge collision
  checking, synchronized bimanual execution, and PyBullet joint-position
  servo execution.
- Analytic skills for door arcs, drawers, buttons, and evidence-based grasps,
  plus a PushNet/GRP-inspired push proposer with cloned short-horizon trials,
  tabu memory, reduced-step/contact-point recovery, and failed-probe action
  masking.
- Full-observability physical state extraction and effect verification. Full
  simulator state is restricted to planner/expert/label/scoring code and is
  not part of the model observation contract.
- H16/stride-4 sample construction that cannot cross subgoal, route-stage, or
  branch boundaries, with exact action/mask/zero-padding auditing.
- Executable mission/graph/execution metrics, paired ID-to-shift composition
  gaps, sim-to-real retention, Wilson intervals, and a frozen evaluation
  protocol that blocks unfrozen checkpoints and blinded test results.
- A fail-closed release preflight. Generic dynamics priors can run module
  tests, but cannot authorize canonical contact rollouts.

## 2. Execution path

```text
full PyBullet state
  -> hysteretic/debounced symbolic state
  -> PDDL problem + state-conditioned Goal Graph
  -> validated symbolic plan / legal partial order
  -> dual-arm resource scheduler
  -> analytic skill or GRP push/recovery expert
  -> dual-Flexiv IK + joint-space RRTConnect
  -> dense collision audit + 240 Hz PyBullet execution
  -> measured effect predicate
  -> temporal labels and H16 training windows
```

An action is committed only after both arm solutions pass their joint-limit,
FK residual, and path-collision checks. Symbolic completion is based on the
new measured workcell state, not on the expert's intent.

## 3. Open asset cache

Assets are copied into a content-addressed local cache rather than vendored
into the Git repository:

`~/.alpha_gym/cache/dual_flexiv_workcell/v1`

The frozen cache currently contains:

| Asset | Purpose | Files | Bytes | Tree SHA-256 | Canonical use |
|---|---:|---:|---:|---|---|
| SAPIEN/PartNet-Mobility StorageFurniture 1063 | articulated-import and collision stress test | 237 | 5,244,668 | `9e9702d91fbee08402a83d3235eef83846098699ff958f8515112983f0fba73c` | No; research terms and missing trusted inertias |
| YCB 036 wood block | portable visual/collision reference | 6 | 1,048,234 | `f44d1904ebda5a82979c29aba72292533b04e7a981b7894aae197acb73b0b7e5` | Yes, with CC-BY-4.0 attribution |

The cached PartNet URDF was loaded headlessly in PyBullet and exposed three
articulated joints. Its missing inertial records are treated as an explicit
reason not to use it as canonical contact dynamics. The exact real-world
mirror continues to use dimensioned, project-owned workcell panels and simple
parts, while suitable open meshes may be used for appearance or proxy stress
tests only after license and scale admission.

Reproduce the cache checks with:

```bash
uv run --extra flexiv-workcell python tools/cache_dual_flexiv_workcell_assets.py --verify-only
```

## 4. Collision, inertia, and calibration contracts

- Critical contact geometry uses primitive boxes or separate convex hulls.
  CoACD invocation freezes real-metric mode, seed, hull count, preprocessing
  resolution, per-hull vertex limit, and split output. A merged concave OBJ is
  rejected for Bullet collision use.
- Primitive surface proxies have metric p95/max deviation gates.
- Homogeneous box/cylinder inertia is calculated from density, supports
  parallel-axis assembly, and enforces positive mass and positive-definite
  inertia. Scaling follows mass `s^3` and inertia `s^5`.
- Generic door, drawer, button, table, and fingertip parameters carry explicit
  ranges and provenance; they are priors, not measurements.
- Calibration promotion requires a content hash for the calibration dataset,
  a deterministic 20% holdout, complete family coverage, correct units, and
  matched-sim/real limits: door 3 degrees, drawer 5 mm, push endpoint 10 mm,
  and button force 0.5 N.

## 5. Frozen symbolic population

The complete task catalog (282 definitions) and selection population (14,100
episode identities) have been materialized without launching canonical
contact rollouts:

- `artifacts/dual_flexiv_workcell_v1/task_definitions.jsonl`  
  SHA-256: `dd9e0ba159c1b6b94597ea7bd30bb5be5a2cd0d5c6047c5c8afcd3191d8d2898`
- `artifacts/dual_flexiv_workcell_v1/selection.jsonl`  
  SHA-256: `6d0f007faf3f0f61bd64ae4cba4f85c822e62e4174c200a446aac60171e1be75`
- PDDL domain SHA-256:  
  `6a595747cac29a650e231fc1943c459bb65900fffd5f45786564b05356769629`

Training uses 132 graph definitions x 25 independent source scenes x 2
trajectory variants. The second variant is assigned an exact 60/30/10 mix of
alternate legal route, state correction, and contact retry. Language and
visual OOD tests preserve matched scene, physics, and expert random streams so
that only the declared factor changes.

Generate or verify these manifests with:

```bash
uv run --extra flexiv-workcell python tools/generate_dual_flexiv_workcell.py \
  --output artifacts/dual_flexiv_workcell_v1
```

Passing `--canonical-rollout` currently raises before writing output because
G0 has not been proven on hardware.

## 6. Test and release-gate result

The focused benchmark suite covers catalog invariants, state extraction,
graph planning, PDDL parse/solve/validate, population leakage, deterministic
seeds, augmentation support, temporal labels, collision proxies, inertias,
calibration promotion, motion planning, bimanual scheduling, analytic skills,
GRP recovery, failed-attempt masks, actual Flexiv IK/RRT execution, camera
observations, open-asset loading, and initial robot/workcell penetration.

Focused result on 2026-09-09: `41 passed`.

```bash
uv run --extra flexiv-workcell pytest -q \
  tests/unit/test_dual_flexiv_workcell_catalog.py \
  tests/unit/test_dual_flexiv_workcell_state_planner.py \
  tests/unit/test_dual_flexiv_workcell_plans_dataset.py \
  tests/unit/test_dual_flexiv_workcell_pddl.py \
  tests/unit/test_dual_flexiv_workcell_motion_experts.py \
  tests/unit/test_dual_flexiv_workcell_physics_contracts.py \
  tests/unit/test_dual_flexiv_workcell_metrics_protocol.py \
  tests/integration/test_dual_flexiv_workcell_world.py
```

Original full repository regression: `329 passed, 1 skipped`.  After the v2
scene remediation and its seven focused tests, the 2026-09-10 regression is
`336 passed, 1 skipped`, with Ruff passing over `alpha_gym`, `tests`, `tools`,
and `examples`.

Current preflight:

| Gate | Result | Meaning |
|---|---|---|
| G0 | BLOCKED | hardware contact calibration and matched sim-real holdout required |
| G1 | PASS | 28 missions / 36 z / 282 definitions |
| G2 | PASS | representative of all 8 mission schemas parsed, solved, and validated in PDDL |
| G3 | PASS | motion, expert, predicate, and physical-contract module tests |
| G4 | PASS | augmentation support, exact selection population, and label preservation |
| G5 | BLOCKED | calibrated physical pilot not run |
| G6 | BLOCKED | full-population visual evidence and independent audit not run |
| G7 | BLOCKED | 14,100 physical rollouts intentionally not generated |

## 7. Meaningful-scene v2 remediation (2026-09-10)

The initial long-horizon visual was retained only as a unit-level contact rig.
It failed scene-semantic acceptance because its conveyor regions were invisible,
the safety door did not change reachability, the jam was a table-top primitive,
PLC state changes lacked visible production consequences, the task was not
necessarily bimanual, and the video devoted too much area to debug UI.

`workcell_benchmark_v2` fixes those failures with:

- a dimensioned conveyor plinth, inspection nest, output throat/photo-eye,
  20 mm extrusion cage, transparent guarding, three material drawers, PASS and
  REJECT bins, an external four-button console, and a visible three-color stack
  light;
- cached YCB 036 textured wood-block geometry under CC-BY-4.0 for the parts and
  jam object, while retaining auditable primitives on critical collision faces;
- a spring-return sliding safety guard whose closed geometry blocks the measured
  service ray and whose open geometry exposes it without sweeping the jam;
- a PLC whose STOP, RESET and START transitions require debounced physical
  0--4 mm button travel; the modeled return force is 3.8 N and solver residuals
  are projected onto explicit mechanical hard stops before debouncing;
- a true `Guard(hold_door, clear_photoeye)` interval: the right arm applies a
  compliant force through the handle while the distinct left arm applies a
  bounded GRP planar push; the runtime rejects same-arm hold/push attempts;
- an 8 mm optical ground-truth sheet aligned with the rendered beam, a stable
  clear hold, door-interlock checks, and a visible carrier displacement after
  START;
- a full-canvas 1280x720 main view and two synchronized wrist insets.  Every
  camera frame carries the same PyBullet physics-step ID; no sparse wrist-frame
  repetition is used.

The PDDL 2.1 ground-truth program contains eight nodes: physical STOP, open,
begin hold, guarded clear, release/close, physical RESET, physical START, and
observable carrier arrival. Tamer solves it and Unified Planning independently
validates it. Simulator full observability is used only for the initial-state
fingerprint, graph/PDDL generation, success predicates, and audit, never as a
policy observation.

The released prototype evidence is under
`artifacts/dual_flexiv_workcell_v2/evidence`:

- 367 synchronized frames, 1280x720 at 12 fps, 30.584 s;
- 72 frames of measured distinct-arm Guard overlap;
- exactly one STOP, RESET, and START edge, each reaching but not exceeding the
  4 mm hard stop;
- zero unexpected penetrating contacts, zero unsafe clear attempts, zero hidden
  door-joint commands, and zero jam-object teleports;
- stable final photo-eye clear, closed interlock, RUNNING state, 0.44 m visible
  carrier displacement, and one completed production cycle;
- MP4 SHA-256
  `8f269ec81346cfb6e34428e735eabd4ed6e5a78efb992f8f90faaec39077a89b`.

This closes the scene-layout, causality, camera, and evidence-quality defects.
It does not waive G0: contact values remain documented generic priors until the
matched physical workcell calibration and untouched holdout are complete.

## 8. Required next physical steps

Canonical dataset generation must remain blocked until the following evidence
exists:

1. Measure mass/center of mass and identify door, drawer, button, table, and
   fingertip contact parameters on the real mirror.
2. Freeze calibration data and pass the untouched 20% sim-real holdout.
3. Run a physical pilot that includes nominal and recovery trajectories for
   every primitive family.
4. Audit synchronized cameras, collisions, effect predicates, action masks,
   branch labels, and sample boundaries.
5. Only then promote the dynamics profile and generate the frozen 14,100
   rollouts, followed by independent G6/G7 release audits.

This boundary is deliberate: the software implementation is usable for
planning, integration, and prototype simulation now, but it does not claim
that unmeasured generic physics is a validated sim-to-real benchmark.
