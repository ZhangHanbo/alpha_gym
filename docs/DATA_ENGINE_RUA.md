# RUA training data from paired TAMP rollouts

Use this path for training. [Data engine v2](DATA_ENGINE_V2.md) and [v2.1](DATA_ENGINE_V21.md) describe research protocols. See the [information flow audit](DATA_ENGINE_RUA_AUDIT.md) before granting access to any artifacts.

A slot names one training reset. A frozen policy acts from a task instruction, public sensors and tool receipts. A separate TAMP expert solves the same reset with simulator access. The two policies can issue different maneuvers and finish at different steps. A pair means both succeeded on that reset. Its unit of correspondence is the initial scene. Within each rollout, decision IDs, call IDs and half-open control intervals link the upper and lower levels.

## Inspect the retained examples

On the collection host, `outputs/success/tasks.csv` identifies one successful example per task. The index contains reset fingerprints, seeds and private paths. Keep it off the public mount. See [measured coverage and storage](DATA_ENGINE_RESULTS.md) for the selection limits. Review from a source checkout with the engine extra installed.

```sh
root="$PWD/outputs/success"
alpha-gym-rua verify-corpus "$root/paired"
alpha-gym-rua verify "$root/standalone/public/robot_rgbd/libero"
alpha-gym-rua verify "$root/standalone/public/robot_rgbd/dual_franka"
python -m tools.rua.review "$root/paired" --port 8792
```

Open [the paired viewer](http://127.0.0.1:8792/) and search for `@service` or `@restock`. It opens a sealed corpus without the acquisition runs. The viewer can access private teacher actions. Give a learner just one `paired/public/<profile>/<robot>` directory. The separate `standalone/public` groups lack verified partners. The historical examples lack complete current-schema timing or state evidence. Keep these sets separate.

## Reproducing RoboCasa training layouts

For an explicit RoboCasa pretraining layout and style, the native adapter records `counter_region_order=offset_size/v1` in its private runtime identity. Upstream builds countertop regions from an unordered collection of XML elements. Resolving an integer sample against different iteration orders can place objects on opposite sides of the sink and trigger different reset retries. For these training kitchens, each reset enumerates the same native regions by position and size before the native sampler draws an index. This leaves the candidate population, probabilities, object split and success predicate intact. Frozen benchmark scenarios and target kitchens keep upstream ordering.

Run `ALPHA_GYM_TEST_ROBOCASA365=1 python -m pytest -q tests/integration/test_rua_kitchen_reset_native.py` in the isolated RoboCasa runtime to compare physical reset digests across RGB, RGB-D and state-only runs. Keep historical runs with their original deployment. A newly ordered training kitchen can produce a different valid layout for an old seed. Never merge across differing reset digests.

## Install and verify

Use Python 3.11, `uv`, the pinned [LIBERO runtimes](LIBERO.md#install-and-run), [RoboCasa assets](ROBOCASA.md#install-the-isolated-simulator) and a new prefix on a local disk. Both LIBERO archives are required for cross-suite split checks, even with a single LIBERO worker type. The deployer creates a host interpreter and a separate environment for each simulator ABI. It does not install proprietary assets or accept licenses.

```bash
prefix="$PWD/outputs/rua-install"
python3 tools/rua/deploy.py "$prefix"
rua="$prefix/rua"
"$rua" doctor
"$rua" catalog
"$rua" coverage --details > "$prefix/coverage.json"
"$rua" catalog --task libero_classic/libero_goal/8 --scenes
```

Use `--runtime libero_classic` to limit installation. Repeat `--runtime` to add others. See `tools/rua/deploy.py --help` for alternate checkout paths. `--offline` uses cached packages. For another wheel, pass `--reuse-deps "$prefix"` to the deployer with a new destination. Keep both prefixes in place. Dependency resolution, package locks, installed versions, imports, archive counts and codec round trips are checked. Run `doctor` again before long collections. Use a fresh run root when the wheel, program or strategy changes.

BEHAVIOR uses an existing [managed simulator](ENVIRONMENTS.md) and one worker. Check `"$rua" doctor --managed .alpha_gym/managed-5090.json` before collection. The probe checks admission without starting Isaac. The host must already have licensed data and runtime permissions. A successful probe alone establishes no task success.

The managed doctor returns a nonzero status when remote admission fails. Inspect `runtimes.host.behavior_admission` for the reason. The JSON still reports installed local runtimes so a missing remote prerequisite can be diagnosed without repeating local setup. A reported admission does not start a simulator.

## Check controllers with limited scratch space

Use a development pilot to exercise the installed ABI before a campaign. The default ordinal is 3. Only 0 through 3 are available. On a valid reset, the check runs the TAMP teacher, replays a successful teacher on a fresh reset, and runs the first public program for each supported profile. Public execution still runs when the teacher cannot find a plan. Each success must pass raw verification, archive packing, decoding, and action and decision count checks.

```bash
"$rua" pilot libero_classic/libero_90/88 --root "$PWD/outputs/scratch" --reserve-gib 72
python3 tools/rua/check_pilots.py "$rua" libero_classic \
  --root "$PWD/outputs/pilots-classic" --ordinal 3 --reserve-gib 72
```

The POSIX grid also accepts `libero_pro` or `robocasa365`. It visits training-eligible tasks with bound controllers, one installed process at a time. Pass `--profile benchmark_rgb` to restrict it to RGB. The total upstream count includes unbound tasks. The counts in `summary.json` separate upstream tasks from training annotations. A pilot measures one starting scene. Only a production campaign qualifies a new training set. Pilot results never enter the production coverage numerator.

To retest one family, use a fresh grid root and add `--controller basket_transfer` for example. To pin a list, repeat `--task` with exact references. Use the full training reference including `@language` where applicable. The grid rejects unbound, excluded, duplicate and mismatched tasks before launching workers. The denominator in each result group is the selected population. The top-level upstream count remains the entire catalogue.

Both tests delete only the temporary traces they create. The grid keeps the plan and one checksummed result per task. Repeat the same command to resume. Exit 3 indicates workers with technical errors. Inspect each result for negative outcomes even when the command exits successfully. Exit 5 preserves the completed prefix when space is low. Leave room for simultaneous workers and choose the reserve to suit the machine.

## First batch

```bash
root="$PWD/outputs/rua-first"
"$rua" run libero_classic/libero_goal/8 --root "$root" \
  --profile robot_rgbd --start 0 --count 8 --workers 2 --branches 1
```

The first run performs search and validation on separate pilots, freezes the public program, collects both tracks and verifies a local training snapshot. Use `prepare` with the same root and settings to screen ahead of time. A rejected screen produces no training data. `--bundle FILE` requires its adjacent manifest, locks and screening evidence. `--teacher-attempts 1` sets one geometric refinement attempt per reset. Report first-attempt and eventual success separately when increasing it. `--retries` covers infrastructure interruptions from an identical fresh reset.

Stdout is a JSON result. Stderr contains simulator logs and progress. Check `metrics.total`, `accepted`, `private_success`, `paired_success`, `infrastructure`, `resumed` and `training.path`. Count all slots including rejects. A qualified public success can be trained even if its expert failed. When nothing qualifies, training is null. A completed run with zero pairs exits 4, infrastructure failures exit 3 and invalid inputs or failed screening normally exit 2. Exit 0 can include unsuccessful slots.

- Keep the **whole root private**. It includes preparation evidence, privileged states, reset identities, slot journals, logs and reports. Give the public learner only the verified `training` directory.
- `--profile benchmark_rgb` excludes depth and camera matrices from policy input. Use a different root for each profile. `robot_rgbd` includes calibrated depth where recorded. Some skills use only RGB even under that profile.
- Reissue the identical command after interruption. OS locks guard reservations. A sealed result is checked and reused. Do not delete failures or retry them as fresh slots. Use `--start 8` for the next eight. A slot index maps deterministically to a simulator seed or a finite BEHAVIOR instance. The same slot in two profiles can refer to the same scene.
- To partition a range across workers on a filesystem with working OS locks, run the same command with `--shard 0/2` and `--shard 1/2`. A worker owns every second index. Avoid multiple launchers competing for one GPU. `--raw-only` defers public packaging.

## Continuous collection

The checked-in [starter manifest](../tools/rua/libero.json) uses three short training families. Inspect the generated ranges before starting.

```bash
plan="$PWD/tools/rua/libero.json"
campaign="$PWD/outputs/rua-libero"
"$rua" campaign "$plan" --root "$campaign" --start-batch 0 --batches 2 --reserve-gib 16 --check
"$rua" campaign "$plan" --root "$campaign" --start-batch 0 --batches 2 --reserve-gib 16
```

The first index of batch *i* is `first_slot + i * batch_size`. Resume a range unchanged or start the next range with `--start-batch 2`. The plan and wheel are locked to the root. Per-job logs and results are in `batches/`, task artifacts in `jobs/` and consolidated reports in `reports/`. A job that fails screening or infrastructure checks stops for the remaining batches of that invocation. Other jobs can continue. A batch with zero pairs still counts.

### Disk pressure and recovery

Set `--reserve-gib` on `campaign`, `run`, `prepare`, `export`, `assemble` or `rigo`. The default is 4 GiB. Choose a larger reserve on a shared workstation. The campaign dry run returns `free_bytes`, `reserve_gib` and `above_reserve` for the target filesystem without creating a directory. This measures current headroom. It cannot predict the space a new task will require.

Workers check before new rollouts, public action dispatch, private state recording and archive writes. Allow extra room for concurrent workers, buffered frames and writes already underway. Rigo checks between demonstrations. Exit 5 stops the campaign on a capacity interruption. Free space and repeat the original interval with the same wheel, root and seeds. The collector retains incomplete capacity-interrupted attempts under `.capacity-*` in the private slot, restarts them from the same reset and reuses sealed results. Capacity stops do not consume the policy's retry allowance. Keep the screening evidence and run manifest together when moving data. Public consumers only need the verified public training mount.

To target a minimum number of pairs per job, add `--min-pairs 30 --batches 10` for a plan with at least three slots per job and batch. Each job stops after the first whole batch that meets its own target within the requested range. The batch limit remains binding. Starting the same interval again recounts the sealed results only once. A new interval starts a new quota. `paired_by_job` counts verified pairs and `shortfalls` records any deficit. Exit 4 means an unmet target or a zero-pair batch without a target. Exit 3 reports screening or infrastructure failures. Zero-pair results and all original denominators remain available in both modes.

For a different portfolio, copy the manifest and edit jobs. The allowed fields are `task`, `profile`, `batch_size`, `first_slot`, `workers`, `branches`, `teacher_attempts`, `retries`, `bundle` and `managed`. Paths in the manifest are relative to the file. Validation of ranges and runtimes with `--check` does not qualify a controller. Use `coverage` for bindings, then collect a small batch. Keep published benchmarks, held-out scenes, unverified tasks and training runs distinct.

When a macOS training writer finishes the private `world.jsonl` journal, it requests transparent filesystem compression for files of at least 256 KiB. The writer requires room for a temporary copy above the disk reserve. It checks file identity, permissions and the full byte digest before replacing the original. Unsupported filesystems keep the ordinary journal. The raw path, checksum and JSONL format are portable. Copying to another volume can expand the storage allocation. The published training readers do not depend on macOS tools.

### Storage from capture through training

All regular Data Engine rollouts use the same blocked recorder. Before commit, the recovery spool journals at most 16 observations with a separate index and lossless Zstandard deltas. A flush writes Zarr v2 chunks before publishing their observation references. Oversized camera sets use the single-frame path. Keep a pending spool with its episode. Each row selects its own frame, even when several rows share a file.

Zarr and RUA v3 use the same `alpha_gym.rgb.v1` codec. Each block independently stores either RGB or its temporal byte differences using lossless WebP. Tall stacks use checksummed Zstandard. Install the package with the engine extra for the Zarr codec entry point. The deployment check exercises RGB, depth and private records. A normal export checks every referenced frame and reuses complete aligned chunks. It encodes only partial, differently aligned or older chunks. No observation crosses the episode boundary.

Private state and training streams use `states.ruat` and `teacher-*.ruat`. Both contain bounded MessagePack batches in checksummed Zstandard frames, followed by a required end marker. They have distinct record schemas. The raw world journal remains separate for native replay. Use `TeacherDataset` on the private mount. Legacy JSONL gzip records and RUA v1/v2 archives remain readable.

### Reading raw depth

Blocked training traces write one `depth-SSSSSS.dz` observation at each distinct tool boundary. The journal is `public/calibration.jsonl` for RGB-D and `private/calibration.jsonl` for RGB. Never mount the latter for an RGB learner. For training, use the packed dataset API below. To inspect raw data on a trusted host, load each entry by step and digest.

```python
from pathlib import Path
from alpha_gym.data_engine.datasets import load_depth
from alpha_gym.data_engine.util import rows

public = Path("path/to/a/robot_rgbd/rollout-0/public")
for entry in rows(public / "calibration.jsonl"):
    arrays = load_depth(public, entry["artifact"], entry["step"])
    print(entry["step"], [(k, v.shape) for k, v in arrays.items()])
```

The reader also accepts original NPZ records. AGD1 stores a bounded camera table and a lossless depth block. The encoder takes horizontal differences on the original bit patterns, arranges bytes into planes and compresses with Zstandard. The exporter checks geometry, masks, calibration and physical validity before reusing that block. Integer device codes can be recorded for diagnostics. A public training archive requires floating-point metric depth. RGB-only policies never receive the private calibration.

## Assemble multiple jobs into separate public and private mounts

Assembly rechecks the raw episodes and generates the public bytes again. On supported APFS and Linux filesystems, it can give a byte-identical public archive its own copy-on-write clone of the matching snapshot. A missing, stale or unsupported snapshot falls back to freshly generated bytes. Source and destination have separate inodes. Each export can still be moved independently. Plan for the full logical size when copying off the volume. Space savings depend on filesystem support. Per-episode in-memory spooling rolls to disk above 16 MiB.

Use the installed launcher that generated the job reports. The raw verifier checks private planning and public program identities. The output must be a new directory outside the acquisition root.

```bash
corpus="$PWD/outputs/rua-corpus"
"$rua" assemble "$campaign"/reports/00000000-00000001.json --output "$corpus"
"$rua" verify-corpus "$corpus"
export TRAIN="$corpus/public/robot_rgbd/libero"
"$rua" verify "$TRAIN"
```

You can supply multiple nonoverlapping coordinator reports or individual job reports as positional arguments. A failed coordinator job requires passing the successful individual reports explicitly. The original denominators are retained. Within each observation profile and robot family, the default keeps every accepted public success and every successful teacher, including unpaired episodes. `--pairs-only` selects the intersection. This selection is useful for paired experiments and changes the training distribution. It must never be used to estimate success rates.

For a stricter check on the collection host, compare a paired export against its original raw journals. Repeat `--against` once per source report. This reads the actual training views, including every camera frame, calibrated depth sample, decision input, issued request, controller window and private teacher sample. It also checks that observations and history end at the right step. The trusted host must retain the raw jobs until this check finishes.

```bash
report="$campaign/reports/00000000-00000001.json"
"$rua" assemble "$report" --output "$corpus-pairs" --pairs-only
"$rua" verify-corpus "$corpus-pairs" --against "$report"
```

Mount only `public/<profile>/<robot>` for a public learner. The robot directory is `libero`, `robocasa365` or `behavior_1k`. A group with no successes has no corresponding mount. Keep the root manifest and `private/` on the trusted side. All outputs are local training artifacts. Do not mix them with official leaderboard or generalization evaluations. The private actions and public actions have independent clock lengths even when the initial state matches.

On the trusted side, set `TEACHERS` to the matching private directory and `TRAIN` to its public sibling. Passing `public=` checks that the link targets the correct public snapshot. A private-only worker can omit it and read its own mount without public data.

```python
import os
from alpha_gym.data_engine.rua.private_store import TeacherDataset

teachers = TeacherDataset(os.environ["TEACHERS"], public=os.environ["TRAIN"])
print(teachers.verify())
context = next(teachers.samples("context"))
transition = next(teachers.samples("actions"))
print(context["target"]["plan"], transition["target"].shape)
print(teachers.public_index(context["episode"]))  # None for an expert-only success
```

### Combine paired corpora from multiple installations

After each frozen collector has verified its raw reports, use a compatible reader to consolidate trusted training corpora. Keep the source digests, collector versions and original reports on the trusted host. Each input must have been assembled with `--pairs-only`.

```bash
"$rua" merge "$first_pairs" "$second_pairs" --output "$combined" --reserve-gib 72
"$rua" verify-corpus "$combined"
```

Input order determines episode order within each profile and robot group. Each private index is shifted by the number of preceding public episodes in its group. The command copies the original episode bytes, using independent copy-on-write files when supported. It decodes and validates all copied episodes before exposing the final directory. A new manifest binds each private group to the new public digest. The public mount receives no task identifiers, host paths, resets or private indices.

Use disjoint acquisition ranges. The merger rejects repeated successful task/reset pairs and repeated public payloads within a group. Source corpora retain only counts for failed attempts, so a retry of a failed slot cannot be detected across inputs. For a new sample population or a success-rate study, check ranges on the original reports first. Treat multiple profiles of the same task and reset as a single split unit. Checksums detect changed files but do not authenticate the producer. Merging does not confer publication status.

### Compact an existing collection

```sh
# Use one or more non-overlapping, verified, pairs-only corpora.
alpha-gym-rua merge "$corpus-pairs" --compact --output "$PWD/outputs/compact"
alpha-gym-rua verify-corpus "$PWD/outputs/compact"
# Optional curated examples. Put the preferred batch first.
alpha-gym-rua merge "$PWD/outputs/compact" --one-per-task --output "$PWD/outputs/examples"
alpha-gym-rua verify-corpus "$PWD/outputs/examples"
```

`--compact` upgrades older public and teacher bytes without changing the control clocks, sensor precision, task or reset. Current files can be cloned on copy-on-write filesystems. Both flags may be combined. Inputs stay intact and the output must be a new directory outside all input trees. The last command verifies the complete output without loading a simulator.

`--one-per-task` verifies all inputs before selection. One full task ID (including its extension) gives one pair across profiles and seeds. RGB-D takes precedence, then input and teacher order. Only use pre-screened inputs when admission requires a contact or quality filter. The CLI returns original attempt and pair counts separately under `selection`. Counts in the curated manifest describe examples only. Compute success rates from the original reports. Omit both flags for byte-preserving consolidation. Independent public-only samples and incomplete historical records cannot be merged as pairs.

## Train and inspect

Set `TRAIN` to the returned `training.path`. Use a new destination for each export.

```bash
"$rua" verify "$TRAIN"
"$rua" inspect "$TRAIN" --episode 0 --decision 0
"$rua" rigo "$TRAIN" --output "$PWD/outputs/rua-rigo"
```

The Rigo bridge uses the sibling `alpha_agent` checkout or `ALPHA_AGENT_ROOT`. It expects one root call per turn. Nested calls retain their original parent. The training label contains the issued request, plan, supporting evidence and a short deterministic rationale. This annotation describes the public decision. It is not a model's internal reasoning. The Rigo depth PNG stores millimetres as `256*R + G` when B is 255. Use the original archive for floating-point values or multi-call turns.

**Keep packed depth at its native size.** Resampling the three channels independently can change the depth value, including at object boundaries. For the two long tasks use the current Rigo `_configure_max_pixels` implementation supporting both dict and dataclass processor sizes. Set `image_history=1`, `receipt_history=3`, `max_prompt_tokens=16384`, `max_response_tokens=512`, `max_calls=64` and `max_controls_per_call=400`. Use `enable_thinking=true` when training the public annotation as part of the target. Apply the remaining overrides per group.

| Long task | Camera limit RGB | Camera limit RGB-D | max_pixels per view | max_controls |
|---|---:|---:|---:|---:|
| LIBERO Classic service | 2 | 4 | 16384 | 3300 |
| RoboCasa restock | 3 | 6 | 65536 | 2600 |

These are tested input budgets for the local Qwen processor on the current camera profiles. They do not define a policy's success condition. Keep the RGB and RGB-D groups separate. A camera limit of two would silently omit views for three of the four groups. Check the actual encoded tensor after a processor upgrade. For other camera shapes validate that the processor patch and merge dimensions divide each side and that min/max area limits preserve all views.

```python
import os
from alpha_gym.data_engine.rua import Dataset
from alpha_gym.data_engine.rua.actions import batches

data = Dataset(os.environ["TRAIN"])
print(data.verify())
turn = next(data.samples("context", history_limit=8))
window = next(data.samples("actions", window=16))
layout, batch = next(batches(data, batch_size=3, horizon=16))
print(turn["target"]["plan"], window["target"].shape)
print(layout.fps, batch["actions"].shape, batch["action_is_pad"].shape)
```

Run Python in a project environment with the data dependencies and PyTorch. Use `rank` and `workers` for disjoint episode partitions, including DataLoader workers. Windows never cross a controller boundary. Pad positions have `action_is_pad=True` and are excluded from loss. The Hive adapter uses RGB, observed robot state and native controls. Depth is available through the archive reader. RGB and proprioception include the final observation. The archive retains measured depth at recorded decision and control segment boundaries. Never fill an absent camera value with a future observation.

For privileged training on a trusted machine, read from a **single job's original report**. Export `REPORT` as the absolute path to that job's report. Start Python outside the checkout with `PYTHONPATH="$prefix/site" python3 -P`, using the **exact deployment that collected the job** and a project interpreter. The raw verifier checks the frozen implementation. Do not bypass an identity mismatch by editing the lock. The public training snapshot is independently versioned. Keep privileged examples and checkpoints separately labelled.

```python
import os
from alpha_gym.data_engine.rua.evidence import verified_report
from alpha_gym.data_engine.rua.teacher import private_samples

for run, slot, _, item in verified_report(os.environ["REPORT"]):
    if item["accepted"] and item["teacher_success"]:
        args = slot / item["rollout"], slot / item["expert"]
        context = next(private_samples(*args, k=run["k"], view="context"))
        actions = private_samples(*args, k=run["k"], view="actions")
        print(context["target"]["source"], sum(1 for _ in actions))
        break
```

### Rebuilding the grocery RGB calibration

Use dedicated training pilots. The calibration process uses labelled examples. Inference has access only to the selected public sensors, instruction and tool results. Use separate roots for reset observations and the six-step open-gripper hold. Both LIBERO runtimes must use their corresponding pinned simulator dependencies. Set `CLASSIC` and `PRO` to those Python executables and make this source tree importable.

```bash
reset="$PWD/outputs/rua-calibration-reset"
settled="$PWD/outputs/rua-calibration-hold"
for edition in libero_classic libero_pro; do
    exe="$CLASSIC"
    if [ "$edition" = libero_pro ]; then exe="$PRO"; fi
    "$exe" -m tools.rua.collect_pilots "$edition" --root "$reset" --pilots 1
    "$exe" -m tools.rua.collect_pilots "$edition" --root "$settled" --pilots 1 --settled-baskets
done
python -m tools.rua.fit_grocery_rgb "$reset" --settled-root "$settled" --output "$PWD/outputs/grocery-check.npz"
```

The fitter uses ordinal zero for both editions. It uses settled views for baskets and initial views for trays. Store the fitted artifact with its provenance. An evaluation cohort must use a frozen installation. Never refit on validation or production frames.

### Rebuilding the countertop appliance detectors

Set `RC` to the RoboCasa Python executable for the pinned pretraining installation. Run the commands in the repository root with an empty output directory. They use fixture geometry, procedural camera projections and the pretraining style registry. They do not launch an episode or consume any rollout.

```bash
out=$(mktemp -d)
for bank in appliances mechanisms contours; do
    "$RC" -m "tools.rua.fit_$bank" "$out/$bank.npz" || exit 1
    cmp "$out/$bank.npz" "alpha_gym/data_engine/harness/adapters/data/$bank.npz" || exit 1
done
```

Retain the installation and compare hashes before reusing a lock. The RGB-D path fits candidate surfaces to the camera point cloud. The RGB path scores contour normals in both fixed images and refines the estimated position. Several mechanisms also require a visible switch or a piece of bread to distinguish the correct control. A detector can refuse a view. A localization receipt does not establish contact or task success.

For development only, `tools.rua.kitchen_development.diagnostic_case(task, index)` generates a diagnostic reset. Its `holdout=True` option selects a separate layout group and seed range. Keep both groups outside fitting on collected episodes, production counts and published benchmark results. Never insert a diagnostic reset into a production report.

## Excluded training layouts

The RoboCasa pretraining sampler can fail before the first observation. Only the exact upstream 50-attempt initialization exhaustion for an ordinary search or validation row permits a reserve draw. The host checks the original failure receipt and attempts at most four deterministic reserve draws. It retains each loss in `reset_losses` and includes each in the screening denominator. The reserve layouts are separate from the original campaign manifest and development groups. A motion failure, uncertain perception, unrelated exception, extended task or production slot cannot request a reserve. When reserves run out, preparation fails.

During production, `reset_exhausted` records that exact initialization failure as one attempted slot with no actions. The same slot cannot be redrawn. Later batches can proceed. Exit 4 from a batch without a training example is still a shortfall. Keep the failed slot in the denominator. Unexpected simulator errors remain infrastructure failures.

For `robocasa365/AdjustWaterTemperature`, RGB-D estimates the handle contact from the observed faucet in the robot frame. The instruction binds the requested direction. The public controller uses position and rotation errors from the robot, including wrist roll. The expert searches the two-axis lever on a detached model. The private verifier checks water flow at reset and every control tick. Turning the water off temporarily disqualifies the attempt even if it ends at the desired temperature. The public worker never receives the flow flag or the native temperature angle. This controller is experimental. Inspect both heating and cooling on new kitchens before using it at scale.

For the red mug annotation `libero_pro/libero_10_object/9@language`, original search seed `54934258` matched a protected Classic layout. The original failed cohort remains invalid. A new manifest records its identity in `excluded_reset`, uses a new case ID and draws seed `2015415514` from a separate range. The permitted exclusion is keyed by the original Case digest and its pinned physical fingerprint. Qualification must first reproduce the cross-edition hit with no actions. It then independently checks the replacement against both archives, repeats the reset and verifies a no-op. Failure at either stage blocks the cohort.

This mechanism applies only to a reviewed, denied search reset for an annotated training task. It does not replace difficult or unstable scenes, failed policies, validation slots or production seeds. Inspect the private qualification report and manifest together. Regenerate with the pinned Pro runtime and both archives using `ALPHA_GYM_TEST_LIBERO_PRO=1 python -m pytest -q tests/integration/test_rua_exclusions_native.py`.

## Measuring long episodes

The tenfold target applies to LIBERO and RoboCasa. BEHAVIOR-1K uses its original tasks. The two extended training environments have their own clocks and physical checks. Report them separately from scores on the upstream benchmark.

| Training task | Required operations | Final check |
|---|---|---|
| `libero_classic/libero_goal/8@service` | Three bowls each visit red, green, blue and yellow, then one distinct destination. Each cycle has five pickups and releases. | All three destinations still hold their bowls and the native plate goal is true. |
| `robocasa365/CloseDrawer@restock` | Three spice jars each visit six colored stations and one white square. After all 21 placements, close the drawer. | All jars remain on the assigned squares and the native drawer goal is true. |

Use a baseline job for the part before `@`, the same sensor profile and corresponding production slots. Run `rua scale` with the two original job reports from the collector installation that produced them. The reports include unsuccessful attempts. The clock for each track starts at its own reset. Active time includes only measured robot movement, excluding failed top-level retries on the public track. For each successful pair, compare both active times and the verified operation count with their respective medians on successful baseline pairs. All three ratios must reach ten for that pair to count.

The `plan` section separates ordered constraints from dependencies on an object's position or an empty station. The longest chain of state dependencies spans 9 operations in the 15-placement task and 12 operations in the 22-operation task. The former uses one manipulation skill, the latter two. Neither number implies a tenfold increase in the number of different skills.

### Run a bounded paired batch

Run the host commands from this repository with the same source revision as the
installation. Keep the entire output directory private. A new directory pins
the wheel, the interval, both sensor profiles and the task list. The dry run
writes the request and plans and validates the collector without starting any
simulator. The following Bash example reserves 72 GiB on the output filesystem.

```bash
batch="$PWD/outputs/long-20000"
args=(--installation "$prefix" --output "$batch" --first-slot 20000
      --batch-size 4 --batches 1 --reserve-gib 72 --screen-contacts)
.venv/bin/python -m tools.rua.long_batch "${args[@]}" --check
.venv/bin/python -m tools.rua.long_batch "${args[@]}" || test "$?" = 3
.venv/bin/python -m tools.rua.long_batch "${args[@]}" --verify-only || test "$?" = 3
cat "$batch/result.json"
```

By default, four slots produce 16 long attempts and 16 parent controls.
`--family libero` or `--family robocasa` narrows the family and
`--profile robot_rgbd` or `--profile benchmark_rgb` restricts the sensor suite.
Omit `--screen-contacts` for a LIBERO-only run. Choose these before the dry
run. Repeating the launch resumes interrupted
work. Once `result.json` exists it verifies the sealed output without starting
collection. For a new range, advance the first slot by the batch size times
the number of batches and use a new directory. Use repeated
`--collection /path/to/completed-collection` arguments for previously
collected inputs from a single matching installation. In this mode `--check`
reopens the journals for the requested interval. It never starts workers.

A completed batch returns 0 when every control paired and every long attempt
qualified. Exit 3 reports exclusions. Inspect `result.json` for actual
`controls_paired`, `long_paired` and `eligible` counts. Zero eligible pairs
produce `exclusions.json` and a null public path. Other errors require
investigation before training. Never select samples from an incomplete output.
`--verify-only` checks the sealed reports, per-slot native replay evidence,
training round trip and indexes. To run the physics checks afresh use a
separate replay directory with the commands below.

For a full-data smoke test, mount only a single
`strict/corpus/public/<profile>/<robot>` directory for the student. For
training with held-out episodes, partition the data first as shown below.
The corresponding private controller evidence, failure rows,
`private-index.json`, and `order-bias.json` stay on the host. The temporal
order baseline needs at least two different training resets after each
holdout. A one-slot smoke run cannot estimate policy generalization.

#### Separate the two sensor views by reset

Use the host command after checking that `eligible` is positive. It reads the
paired corpus and rebuilds the private index. Each exact initial world belongs
to one fold across sensor profiles, even when collecting additional batches.
A reset whose hexadecimal digest is divisible by five goes to validation.
Small groups may have no example on one side. Inspect the counts before
training. This prevents shared resets from crossing folds. It provides no
guarantee of generalization to other layouts, instructions or task families.

```bash
parts="$batch/parts"
split_args=("$batch/strict/corpus" --output "$parts" --reserve-gib 72)
PYTHONPATH="$prefix/site:$PWD" .venv/bin/python -P -m tools.rua.split_pairs "${split_args[@]}"
PYTHONPATH="$prefix/site:$PWD" .venv/bin/python -P -m tools.rua.split_pairs "${split_args[@]}" --verify-only
```

Mount one `parts/public/train/<profile>/<robot>` leaf for training and the
corresponding `parts/public/validation/<profile>/<robot>` leaf separately for
evaluation. Both have the normal Dataset format for context and actions.
The host keeps `parts/private/partitions.json` with the original indices and
the per-reset teacher deduplication flags. Use the same fold and sample each
byte-identical expert once. The command clones archives when supported and
falls back to copying. The views are subsets of the original data. Including
the input corpus in training would reintroduce held-out episodes.

#### Inspect RoboCasa contacts

The optional `--screen-contacts` flag applies an additional RoboCasa filter.
It checks logged contacts between the arm or
gripper and the board or other scene bodies. The checker rebuilds the native
scene, matches its reset digest, and reads the existing control-tick logs.
It counts distinct ticks and points separately, including the last attempt
for failed pairs. It excludes self contacts and separates the moving drawer
and jars. It does not measure force, see between ticks or prove swept-path
clearance. This conservative screen excludes a pair on any recorded board or
other scene contact in either track, including a brief touch. Keep this result
with the private evaluation records. Run the following command to recompute
the audit against a screened batch. Omit `--verify-only` to create a report
on a prior batch collected without screening.

```bash
PYTHONPATH="$prefix/site:$PWD" .venv/bin/python -P -m tools.rua.check_contacts \
  --installation "$prefix" --horizon "$batch/horizon.json" \
  --output "$batch/contacts.json" --verify-only
```

To keep the original selection frozen, provide this result to
`tools.rua.select_long` with `--contacts "$batch/contacts.json"` and use a
new output directory. The screen applies to RoboCasa only. The core time
and stability gates still apply to every pair.

### Reproduce each verification step

Each `events` entry records when the evaluator first confirmed a transition. The host checks contact after a lift and release, upright orientation, displacement, target proximity and the final conjunction. `supported_steps` and `following_steps` measure support in up to ten subsequent observations. A zero-length window means the episode stopped at confirmation. Null means the event has no support relation or the old recording lacks these measurements. Do not infer sustained contact across either gap. The public controller never receives the host's transition list, verdict or support log.

### Run a fixed long-horizon audit

See the [measured long-task results](DATA_ENGINE_RESULTS.md) and [decision plan](RUA_SWARM_PLAN.md). The plan and rationale labels derive from the instruction, request and earlier public receipts. They do not establish independent model planning.

On a RoboCasa island the native nearest edge can face away from the target drawer. The packing extension aligns the initial anchor and the parked base together before compilation. The board, reset jitter and contact checks then run in that frame. A changed fixture digest requires a new cohort. The private executor checks key poses above the loaded board and uses measured slide velocity to brake. The public program can request a single raised wrist view when side cameras resolve the supply row but leave a station ambiguous. The wrist camera uses factory optics and measured hand pose. A missing side-view jar requires a visible lid in the search region. Competing detections stay unresolved. The public terminal push reduces forward effort from the measured hand and image-derived target. Neither arm receives extra frames after native termination.

Start at the repository root. Use a fresh host-only work directory. Set `FIRST` and `COUNT` before collection. Supply completed collection roots from the same release covering both lengths and both sensor profiles. For a single task or profile use `--extension` or `--profile`. Avoid shell exit-on-error around the two diagnostic commands. Exit 3 means the program wrote a complete report with a missed gate. Other nonzero codes require investigation before using the result.

```bash
py="$PWD/.venv/bin/python"
work=$(mktemp -d "$PWD/outputs/rua-evaluation-XXXXXXXX")
export PYTHONPATH="$prefix/site:$PWD" PYTHONNOUSERSITE=1
# COLLECTIONS is a Bash array of absolute collection roots.
"$py" -P -m tools.rua.check_horizon --installation "$prefix" \
  --first-slot "$FIRST" --count "$COUNT" --output "$work/horizon.json" "${COLLECTIONS[@]}"
"$py" -P -m tools.rua.check_replay "$work/horizon.json" \
  --installation "$prefix" --output "$work/replay"
"$py" -P -m tools.rua.select_long "$work/horizon.json" --installation "$prefix" \
  --replay "$work/replay" --output "$work/strict"
corpus="$work/strict/corpus"
"$py" -P -m tools.rua.index_pairs "$corpus" --output "$work/private-index.json"
"$py" -P -m tools.rua.check_order_bias "$corpus" --output "$work/order-bias.json"
```

The replay worker runs in the installed native runtime. It recomputes expert commands, checks each physical state and runs a detached terminal probe for ten ticks. The strict export rechecks the original horizon report, replay summaries and raw journals. It requires both terminal goals and all placements during the last three probe ticks, including a maximum 5 mm drawer displacement at those checks. All applicable duration and operation comparisons must reach ten, including the conservative expert clock, slowest control and any available same-slot control. All attempted slots remain in `strict/selection.json`. A zero-yield selection cannot produce a training mount. Use `--verify-only` on an existing replay or selection to detect a mismatch.

Keep the index and selection receipt on the host. Group resets across profiles before a train/validation split. Equal uncompressed expert streams for the same task and reset share one training example. Preserve both public sensor inputs. Avoid counting a selection again in its parent corpus.

The order diagnostic measures the shortcut available to a policy that follows a script. Within a long task and sensor profile, hold out one reset at a time. Predict each root request using the most frequent request at that ordinal among the other resets. Count missing support, fewer than two other examples and ties as misses. The tool-name vote is separate from the full request vote. Previous outcomes define a reporting slice only. No image, receipt, action or joint value enters either vote. Run on the paired corpus and the strict subset separately. A high exact match rate tells you how predictable the training targets are. It cannot establish task success or the ability to recover. Use `--verify-only` to compare a stored result.

The installed collector and the public policy checker must come from the same release. Retain the checker alongside the installation when comparing versions. Current service recovery can make a zero-motion location request on an existing frame. A retry requires a verified source or the unique isolated bowl measured between two stations in that frame. A genuine change of viewpoint has intervening controls and a new observation tick. The v8 annotation distinguishes frame reuse from camera motion. Older labels retain their original version and wording for verification.

For a review snapshot, use `python -m tools.rua.check_decisions "$REVIEW" --output "$work/decisions.json"`. It distinguishes root selections from nested invocations. The following public-only replay uses exactly one long-task sensor/robot group. For RoboCasa change `group` and `runtime` to the relevant profile and `robocasa365`. Its offline receipt perturbations are diagnostic and never written as demonstrations.

```bash
group=robot_rgbd/libero
runtime=libero_classic
TRAIN="$corpus/public/$group"
runner=$("$py" -P -c 'import json,sys;print(json.load(open(sys.argv[1]))["runtimes"][sys.argv[2]]["python"])' "$prefix/deployment.json" "$runtime")
PYTHONPATH="$prefix/site" "$runner" -P tools/rua/check_public_policy.py "$TRAIN" --out "$work/public-replay.json"
```

## Acceptance and limitations

```bash
"$rua" coverage --report "$REPORT" --details
"$rua" scale "$BASELINE_REPORT" "$EXTENDED_REPORT"
python3 tools/rua/check_deployment.py "$rua" --root "$PWD/outputs/rua-fault-test"
python3 tools/rua/check_training.py "$TRAIN" --installation "$prefix" --all-inputs --native-pixels \
  --output "$PWD/outputs/rua-fit-test"
```

- Pass original job reports to `coverage`, repeating `--report` for non-overlapping ranges. It reopens successful and rejected slots. An upstream goal, a candidate method, an allowed training split, a controller binding and a measured dual success are different levels of evidence. Use only paired observations and their denominators for measured coverage.
- Three LIBERO-Pro descriptions conflict with the pinned goal and one is ambiguous. `libero_pro/libero_10_task/8` refers to the left pot while the goal binds the right pot. `libero_pro/libero_10_object/5` names a book for a black bowl. `libero_pro/libero_10_object/9` names a two-tone mug for a red mug. In `libero_pro/libero_10_object/6` the alternate text specifies the yellow and white mug instead of an ambiguous white mug. Use `catalog --task` to inspect the reviewed instruction, then check `training_annotation.profiles` under `coverage --details`. An empty list means the controller is unavailable. Choose an explicit training ID ending in `@language` for these tasks. Every variant requires its own verifier qualification, pilot replay and screening. Original benchmark results and upstream coverage exclude these annotations.
- The LIBERO host examines free-body motion after the ten native settling ticks. It flags displacement above 0.20 m, speed above 0.25 m/s or angular speed above 8 rad/s. A rejected reset counts as a zero-action loss for a frozen program. Inspect `audit.json` for `unstable_reset`. The separate `safe` field checks protected benchmark membership.
- Some Pro grocery packages are still falling almost vertically at reset. For single-item and two-item basket tasks only, a detached 300 ms simulation must show a short drop with less than 3 mm lateral drift and a stable final 100 ms for this case to be admitted. The audit keeps the original measurements under `passive_drop`. Both public camera profiles hold the hand open before detecting the groceries. For a flagged drop, the expert also holds. Both traces must show settled objects at steps 5 and 6. All six commands count toward the original horizon and appear in the data. The native reset, success predicate, protected layouts and seed stay unchanged. Version 4 of the public decision labels describes this hold and the conditional packing order for wide cans. Existing v3 labels retain their original plans.
- For `OpenOven` and `OpenDishwasher`, the expert searches handle contacts against a detached model. The independent RGB-D controller estimates a horizontal ridge and its backing panel from the robot cameras. A missed pinch stops the pull. On the oven, the controller releases before pressing the panel down from above. Only native verification establishes completion.
- Top drawer insertion uses the public image to estimate the opening and bowl independently. Mirrored drawers reverse the approach. A failed or stale localization stops the transfer. The expert searches rim angles, contact heights and wrist poses on the isolated model. A geometric solution still has to pass native contact dynamics and reset replay. Decision annotations from version 7 describe the drawer approach and the visible recovery steps while preserving the original labels for older recordings.
- The stove controller uses the requested burner, a public estimate of the control panel and measured gripper width. It skips chassis motion for a high rear panel. The RGB path uses two fixed robot cameras and rejects other fields. Only the simulator can confirm ignition. Decision labels from version 6 distinguish the two approaches. The reader reproduces both archived version 5 burner plans and rejects changes of plan or label version within an episode.
- The POSIX deployment rehearsal interrupts only its own test process group, reopens the interrupted work, verifies both slots and tampers with a disposable copy. The training check requires compatible `alpha_agent` and `alpha_policy` environments. By default it builds a small random CPU network with the full local processor from `../alpha_agent/outputs/rigo-qwen35-4b`. To reuse it, run `../alpha_agent/.venv/bin/python tools/rua/build_training_fixture.py "$PROCESSOR" "$FIXTURE"` once and supply `--model "$FIXTURE"` to subsequent checks. Use `--policy-extra` for extra Hive dependencies. The verifier rejects empty, lossy or truncated responses before optimization. With `--all-inputs` it matches each exported call, observation, receipt, public annotation, RGB image and millimetre depth value to the public source. It also checks every Rigo prompt and every ACT window. Add `--native-pixels` to invert the Qwen processor output and compare every camera byte after tokenization. Omitting this flag runs a reduced-resolution compatibility test, which cannot establish that packed depth survived preprocessing. For a completed run with both flags, use `PYTHONPATH="$prefix/site:$PWD:$PWD/../alpha_agent" .venv/bin/python -P -m tools.rua.check_projection "$TRAIN" "$PWD/outputs/rua-fit-test"` to join the saved tensor counts back to the source and read the image files again. Re-run the full check in a new directory to retest the processor itself. The short optimization, restart and sampling tests establish interface compatibility only.
- Local snapshots are labelled `published=false`. Research release additionally requires `export --publish` with independent `--teacher` and `--evidence` directories. Require this flag at read time with `verify --require-published` or `Dataset(..., require_published=True)`. Retain all supporting originals. No automatic upload is performed.
