# Prospective Franka layout screen

Exploratory feasibility study, 2026-12-20. These are private proposals with no benchmark identity or split assignment. No evaluation policy ran. No controlled action was dispatched.

```sh
.venv/bin/python -m alpha_gym.data_engine.cases.franka_shift .git/engine-review/census
.venv/bin/python -m pytest -q tests/unit/test_data_engine_franka_shift.py
```

The first command emits JSON and exits 1 if any proposal lacks a complete static witness. The reference digest for this run was `d03fa9cc626b09167781c1311ce40eb3a1f878276701f5fa7f41d812577e70f3`. The loader checks the complete set of 150 historical audit paths, train scope, safety, nine centres and fingerprint. Preserve and compare the digest independently. No outcome files enter generation.

## Design and measured result

For a given seed the native semantic generator still controls object identities, source membership, colours, sizes and yaw. Only XY changes. On each source pad the three centres occupy a staggered triangle mirrored by a separate low seed bit. This creates eight coarse mirror patterns. Reusing one with different jitter can produce near duplicates. The screen compares the proposed and settled layouts to every historical reset and every earlier accepted geometry in this invocation, using optimal unordered matching and strict distance above 50 mm. Separate invocations require a joint rescreen.

Circumscribed discs must fit inside their original source pad and the table, with at least 10 mm gap between discs. At the native PyBullet reset, each block must have positive support force and zero robot contact force. The existing private Franka grounding routine then checks static waypoint paths with the other arm parked, under the native supervisor and its contact permissions. It returns at most three alternatives. The control clock must remain zero.

| Program | Seed | Nearest historical reset | Distance (mm) | Edge margin (mm) | Disc gap (mm) | Static witnesses |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| train_atomic_18 | 20261220 | 00-014 | 106.86 | 8.56 | 99.00 | 3 |
| train_any_00 | 20261221 | 01-034 | 131.68 | 11.85 | 90.94 | 3 |
| train_pair_00 | 20261222 | 00-002 | 126.20 | 7.55 | 89.00 | 0 |

The command exited 1. Keep the third case unresolved. A finite search can miss feasible paths. A witness does not verify grasp, handover, sequential collision safety as objects move, or task completion. No inference about generalization follows from three proposals or this distance threshold. The unit suite for this module passed all three checks, including one PyBullet reset.

During development an incorrect contact-force accessor stopped the initial attempt. After correction, independent random mirror choices produced three static witnesses each for the first two layouts and a third geometry within 50 mm of the second. The current bit schedule prevents that immediate pattern repeat. Treat all these seeds as exposed development data. For a prospective experiment, predeclare new seeds, assign entire layout families independently of the solver, balance programs across families, freeze the complete inventory and retain all rejections in coverage reporting. Keep hardware and policy execution outside this reset-only screen.

## Follow-up design after inspecting the third rejection

The failed relay started at block 8, XY (−0.462, 0.145) m. The private waypoint planner could not produce a vertical pickup there for either start configuration or any of the four yaw choices, before attempting placement. A change in relay destination alone cannot fix that pickup. The nominal left mount is (−0.67, 0) m, about 0.253 m away. This motivates an engineering control based on the 0.29 m radial-seed threshold in the existing [vertical solver](../../../alpha_gym/data_engine/harness/adapters/franka.py). It does not establish a universal reachability radius.

Freeze a second generator version that projects every close centre horizontally away from the nearest mount to a radius of 0.29 m, preserving its pad and Y coordinate. Keep all original clearance and separation checks. First compare the same three exposed development seeds. Then test three prespecified additional seeds 20261224–26, each crossed with all three programs. Count each of the nine outcomes, including missing witnesses. Repeated programs on a common seed are paired, not new layouts. No policy outcomes, no benchmark or hardware execution.

## Follow-up results

```sh
.venv/bin/python -m alpha_gym.data_engine.cases.franka_shift "$RUN/census" --shoulder-clearance
.venv/bin/python -m alpha_gym.data_engine.cases.franka_shift "$RUN/census" --shoulder-clearance --cross --seed 20261224
```

On v2, each of the three exposed development pairings returned three witnesses. The previously rejected case passed. On the next three seeds the native resets were identical across the three programs for each seed. Each of the nine program–scene pairs produced three paths. The minimum separations from the reference pool, augmented with earlier accepted proposals within this run, were 127.9, 103.3 and 129.8 mm respectively. Both commands exited 0. The three layouts and the nine static outcomes provide feasibility evidence only. See [physical simulation](dynamics.md) for the subsequent failure on a statically feasible scene. No controller was tuned on that failure here.
