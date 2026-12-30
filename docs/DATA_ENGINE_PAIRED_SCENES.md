# Matched scenes and private teacher comparison

The v2.1 experiment asks whether a public program should choose a different route when a single physical condition changes. The unit of comparison is a **pair** with one instruction, one underlying scene and two interventions. This is a training experiment on known tasks. It measures generalization to new layouts, with no claim of transfer to unseen tasks.

## What changes in each pair

| Task | Member A | Member B | Held constant |
|---|---|---|---|
| `dual_franka/composition/train_atomic_18@paired` | Largest block on the left | Largest block on the right | XY slots, object identities, sizes, yaw angles, initial robot configuration, left target |
| `libero_classic/libero_goal/3@paired` | Top drawer closed, slide at 0 m | Top drawer open, slide at −0.150 m | Other generalized positions and velocities, bowl, cabinet, instruction |

Franka swaps the two planar positions of the largest block and a same-color peer. Their heights remain appropriate to their individual sizes. The teacher tests an arm assignment and, when appropriate, a two-leg transfer via a staging point. A side assignment alone does not establish physical reachability.

Classic sets only the top drawer slide after seeded settling and refreshes the cameras. The paired verifier requires the native bowl-in-drawer predicate, an open drawer at the end, a finite bowl above the lower workspace limit and no contact penetration beyond 10 mm at a sampled control step. The native episode can end while the gripper still holds the bowl. A win therefore establishes insertion with the drawer open. It does not establish a stable placement after release. The private planner reads the initial slide, skips opening if appropriate and samples inclined rim pinches to keep the wrist clear of an extended drawer.

The [scene bindings](../alpha_gym/data_engine/tasks/paired_scenes.py) are part of the experiment identity. The embedded Case v2 identifies the native parent. Franka's parent points to historical train instance 0 solely to select the composition program. The scene comes from a separate registered seed. Restore a pair using the **whole row**, including its intervention. A bare Case loses the treatment.

```python
from alpha_gym import make_env
from alpha_gym.data_engine import DataEngine
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.tasks import bind_task

manifest = DataEngine.generate_pairs()
row = manifest["records"][0]  # first Franka search member
with make_env(validate(row)) as parent:
    episode = bind_task(parent, row)
    observation, info = episode.reset()
    print(observation["instruction"])
```

The host keeps all rows, interventions, teacher data, physical fingerprints and native scores private. The public worker gets the instruction, projected sensor streams, proprioception and tool history. Neither the A/B member nor the planned route is a public observation.

## Registered population

| Split | Pairs per family | Total initial states across both families | Allowed use |
|---|---:|---:|---|
| Search | 4 | 16 | Discovery and route comparison |
| Validation | 16 | 64 | Selection, including the fixed policy |
| Production | 16 | 64 | Collection after freeze |
| Test scene | 16 | 64 | One execution per arm after freeze |
| Total | 52 | 208 | 104 distinct base layouts |

The [schedule](../alpha_gym/data_engine/tasks/pairs.py) is deterministic. Matching includes the measured layout, instruction, split, task and the state with the intervention removed. Each member must have its own physical state digest. A missing member rejects the pair. Reordering a schedule, changing a treatment or relabeling a split fails canonical reconstruction.

## Reproduce the reset audit

Use the local PyBullet environment and the [pinned Classic and Pro installations](LIBERO.md). The Classic interpreter runs MuJoCo. It also checks the Pro state archive without importing that runtime. Set `AUDIT_HISTORY` to a previous run with original host-side `audit.json` files. Repeat `--history` for other runs. The full independence audit requires at least one historical directory. Curated training examples lack these private journals. For new experiments, first collect a [reference run](DATA_ENGINE_V2.md) and scope claims to the history actually checked.

```sh
RUN=outputs/paired-reproduction
PY=.venv/bin/python
CLASSIC="$PWD/outputs/libero-classic-runtime/alpha-gym-libero-classic-python"
export ALPHA_GYM_LIBERO_PRO_ROOT="$PWD/outputs/libero-pro-runtime/libero-pro"
export ALPHA_GYM_TAMP_MOTION=direct
unset ALPHA_GYM_PDDLSTREAM_ROOT
"$PY" -m alpha_gym.data_engine.tasks.pair_audit \
  --classic-python "$CLASSIC" --workers 3 \
  --history "${AUDIT_HISTORY:?Set AUDIT_HISTORY to a completed reference run}" \
  --output "$RUN/qualification"
"$PY" -m alpha_gym.data_engine generate-pairs --output "$RUN/manifest.json"
cmp "$RUN/manifest.json" "$RUN/qualification/cases.json"
```

Use a fresh run directory. The [audit](../alpha_gym/data_engine/tasks/pair_audit.py) performs reset, one hold and a second reset for every member. It requires equal measured physical digests before and after resetting. It checks all 9,420 historical and frozen Franka layouts and the 14,500 saved LIBERO states across both editions. Franka compares planar slots rounded to 0.1 mm. LIBERO searches for a match of all sampled planar positions within 1 mm in any one saved state. Historical audit comparisons additionally use exact physical and layout digests.

The local run produced 208 valid resets, 104 independent base layouts, 208 distinct measured states and no conflicts with 642 historical fingerprint keys. A second full run reproduced the qualification file byte for byte. The schedule digest was `0f74b6c070597f18c4c43552a400f788272bec1a7cc857402a16ca37747da57f`. The audit digest was `96020cfeea47229c282eae200d5423180ecb203cc818c2bccf71bf1f153814c1`. Other historical inventories or runtime versions can change the latter.

A valid reset and eight passing predicate fixtures qualify the physical input for the next stage. Discovery still requires independently replayed teacher witnesses in both initial conditions. Publication additionally requires qualified public traces and negative evidence.

## Run the private comparison alongside the public arms

Each interpreter runs one family. In a fresh run, `compare-programs` produces discovery journals under the family directory by default. The private runner imports those original journals and independently replays successful search witnesses. If the journals are elsewhere, pass that directory as `--teachers` to public development and `--source` to private development.

```sh
run_family() {
    local python="$1" env_id="$2"
    "$python" -m alpha_gym.data_engine compare-programs "$RUN" \
      --environment "$env_id" --stage develop || return 1
    "$python" -m alpha_gym.data_engine.execution.pair_teacher "$RUN" "$env_id" \
      --stage develop || return 1
    "$python" -m alpha_gym.data_engine compare-programs "$RUN" \
      --environment "$env_id" --stage evaluate || return 1
    "$python" -m alpha_gym.data_engine.execution.pair_teacher "$RUN" "$env_id" \
      --stage evaluate
}
run_family "$PY" dual_franka
run_family "$CLASSIC" libero_classic
```

Arms A–D operate on public RGB-D inputs. Arm E is a separate [privileged TAMP diagnostic](../alpha_gym/data_engine/execution/pair_teacher.py). On development scenes it permits up to three physical trials, stopping at the first success. On production and test scenes it permits **one** trial. The ordinary teacher and replay entry points continue to reject those held-out rows. The private comparison verifies all four public locks, their bundle, discovery approval, qualification, implementation and expected reset digests before opening a held-out environment.

Each `<environment>/<split>/E/<id>/private/` contains an exclusive reservation in `claim.json`, a [teacher journal](DATA_ENGINE_TAMP.md) under `teacher/` and a `seal.json` with file checksums and a summary. An interrupted reservation is incomplete. Re-entering the same run checks sealed results and does not resend a command. Keep failures, missing rows and uncertain executions in the denominator. Use `reports/<split>-E.json` for the E summary. Counting all teacher files recursively across the run would count original discovery and imported search evidence twice.

Private wins measure feasibility under a different information budget. They cannot provide public Agent decisions, raise the paired decision score or fill gaps in a failed public trajectory.

## Audit the four public locks and private reference

After all E journals for a family have been sealed, run its offline audit in the regular project interpreter.

```sh
"$PY" -m alpha_gym.data_engine.evaluation.teacher_pairs "$RUN" dual_franka
"$PY" -m alpha_gym.data_engine.evaluation.teacher_pairs "$RUN" libero_classic
```

The [offline audit](../alpha_gym/data_engine/evaluation/teacher_pairs.py) reconstructs the registered schedule, checks the four public locks and ties every discovery witness to its verified initial state. It reads the original 200 development episodes per family to recompute validation wins, costs and selection of B0 or B1. It then checks the private plan, attempts, control indices, solver cadence, applied values, final outcome, seal and per-split report for all 104 scheduled E cases. A missing row prevents the final audit report. Use the main decision audit for an incomplete campaign.

Each family writes `reports/teacher-audit.json`. The `applied_differences` field counts ticks on which the applied vector differs from the prepared native command. The Franka controller can rate-limit finger width and joint movement. Recording both signals preserves this distinction.

### Local teacher measurements

Columns A and B below refer to **initial-state treatments**. Only the private teacher ran these trials. Steps include all confirmed attempts, including failures. Median planning time includes geometric grounding, excludes execution and was measured during concurrent collection. Timing is machine-specific.

| Environment | Split | A wins | B wins | Solved | No plan | Execution losses | Steps | Median planning time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dual Franka | search | 4/4 | 4/4 | 8/8 | 0 | 0 | 2,378 | 0.927 s |
| Dual Franka | validation | 16/16 | 16/16 | 32/32 | 0 | 0 | 9,158 | 1.026 s |
| Dual Franka | production | 16/16 | 16/16 | 32/32 | 0 | 0 | 9,307 | 0.978 s |
| Dual Franka | test_scene | 16/16 | 16/16 | 32/32 | 0 | 0 | 9,022 | 0.930 s |
| LIBERO Classic | search | 4/4 | 4/4 | 8/8 | 0 | 0 | 1,354 | 0.254 s |
| LIBERO Classic | validation | 10/16 | 15/16 | 25/32 | 6 | 1 | 4,635 | 0.296 s |
| LIBERO Classic | production | 5/16 | 8/16 | 13/32 | 18 | 1 | 2,237 | 0.370 s |
| LIBERO Classic | test_scene | 6/16 | 10/16 | 16/32 | 15 | 1 | 2,689 | 0.309 s |

All 104 Franka cases and 62 of 104 Classic cases succeeded on the first physical attempt. All 39 Classic cases with no feasible plan exhausted candidate grounding at `carry`. Three more cases produced plans but failed in simulation. One such validation case exhausted all three physical trials. The remaining two were single-attempt production and test cases. The finite geometric search can reject routes that public closed-loop control finds feasible, so the teacher score is a reference. It provides no upper bound on public performance.

The audit accounted for **40,780 confirmed control steps**. Applied values differed from the prepared action on 19,634 of 29,865 Franka steps and none of 10,915 Classic steps. The fixed public route selected from validation was B1 for Franka (16 wins vs. 15) and B0 for Classic (18 wins vs. 14). Recomputing these rankings and replaying all 16 successful discovery journals reproduced the registered evidence.
