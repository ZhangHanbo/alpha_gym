# Alpha Gym Data Engine v1

For configuration-driven runs, see [Data Engine v2](DATA_ENGINE_V2.md) and its [example YAML](data-engine-v2.yaml). This guide covers the numbered pilots and shared runtime setup.

See the [research map](roadmap.md) for planned experiments and evidence limits.
The [Franka audit](experiments/engine-audit-v2/record.md) includes reproduction commands and measured limits. The current release supports within-layout feasibility only. Near-identical layouts across splits and constant root tool labels block claims about scene transfer and learned tool selection.

Use this engine to collect simulator demonstrations for learning **which tool to call and with what arguments**. A public program chooses a tool, a separate simulator executes its commands, and an offline evaluator checks the outcome. A single `carry` decision can generate hundreds of controller actions. Its children remain in the trace without becoming additional agent labels.

The engine covers a bounded set of training tasks. A freeze identifies a candidate for independent trials. It does not certify a success rate, transfer to another robot or an official benchmark score.

## Development experiments

The [route pilot](experiments/route-pilot/record.md) tests direct and staged pickup under a fixed largest-block instruction. The [reproduction commands](experiments/route-pilot/reproduce.md) generate a private schedule, record every RGB acquisition, fit matched feature controls, check native rollouts and replay the [new-family study](experiments/route-pilot/replication.md). These commands use research-only cases. Do not merge them into a benchmark release or reuse their layout families for confirmation. Camera calibration is opt-in and leaves the standard locator unchanged.

## Install and inspect

Use Python 3.11 from the repository root. Manifest creation, registry inspection, verification, reporting and export work without a simulator. Add the corresponding native runtime for search and collection.

```sh
python -m pip install -e '.[engine]'
alpha-gym-data manifest --role pilot --output pilot.json
alpha-gym-data tools --task 3 --profile benchmark_rgb --output tools.json
```

On macOS, the bundled zlib in PyBullet 3.2.7 can conflict with the SDK declaration of `fdopen` when building from source. If that error occurs, retry with `CFLAGS="-include stdio.h" CXXFLAGS="-include stdio.h" uv pip install -e '.[engine,pybullet]'`. The flags apply only to this install.

Use the same source revision throughout a run. Invoke `"$PY" -m alpha_gym.data_engine` to select an interpreter explicitly. The dashboard interpreter may lack the simulator packages.

| Task number | Training parent | Interpreter and sensor support |
|---|---|---|
| 0, 1, 2 | Dual Franka composition `train_atomic_18`, `train_any_00`, `train_pair_00` | Install `.[engine,pybullet]`. RGB and RGB-D |
| 3, 4 | LIBERO Classic `libero_goal/0`, `libero_goal/8` | [Classic launcher](LIBERO.md). RGB and RGB-D |
| 5, 6 | LIBERO-Pro `libero_goal_swap/0`, `libero_goal_swap/8` | [Pro launcher](LIBERO.md). RGB and RGB-D |
| 7, 8 | RoboCasa365 `CloseDrawer`, `PickPlaceCounterToDrawer` | [RoboCasa interpreter and assets](ROBOCASA.md). RGB-D manipulation |
| 9 | BEHAVIOR-1K `turning_on_radio` | Install `.[engine,remote]`. [Managed Isaac worker](REMOTE_WORKERS.md), RGB-D and a segmenter. Experimental qualification only |

Install the engine dependencies into each selected runtime, respecting its pinned simulator dependencies. Keep Classic and Pro separate. For PDDLStream, follow the [locked build instructions](SETUP.md), then set `ALPHA_GYM_PDDLSTREAM_ROOT="$PWD/third_party/pddlstream"` in the process environment. With that variable set, the teacher runs a subprocess to bind motions over bounded geometric candidates. Without it, search uses the geometric candidates directly. Check the solver and scope in the private plan. Neither proposal method establishes physical success.

## Inspect and replay existing data

Run `alpha-gym-dashboard --port 8000` from the checkout and open [Data Engine](http://127.0.0.1:8000/#view=data-engine). Offline inspection works with the local dashboard and the engine dependencies above. Keep the original directory structure below `outputs/`. Use **Refresh catalog** after adding a run or export.

1. Open **Tasks** and expand a task to see all its episodes across runs. Tasks use the environment and task IDs in `metadata.json`. Each recording directory has its own identity, including repeated cases and separate search branches. Search by instruction, case ID or path, filter by environment, run, role, phase, profile, outcome or stream, and step through the matching episodes. The link button copies a URL for the current episode and step.
2. Choose one to four streams. Link cameras to inspect the same view, switch mask candidates and opacity, adjust the depth range in meters, or drag the point cloud to orbit. The cloud uses valid depth, calibration and color from the same camera and step, sampled to at most 70,000 points. **Hold last frame** keeps segmentation, depth and point clouds on their latest recorded step until the next sample. For example, **Held #16** identifies a view from step 16. The mask stays on its original RGB image while the separate RGB and simulation streams advance. Before the first sample the pane stays empty. Turn off the hold to show gaps, or select **Depth frames** or **Mask frames** to visit only recorded steps. The timeline and inspector always reflect the original recordings.
3. Use Space to play or pause, the arrow keys to step, and F for fullscreen. Playback follows control steps. The clock shows ≈ when a missing control period requires the 20 Hz fallback. Skipping between sparse observations uses a fixed half-second interval at 1×.
4. In **Overview**, compare the episode metadata with the current observation, outgoing action, calls and receipts. Action t connects observation t to observation t+1. The final observation has no outgoing action. Click a file link to inspect that record, or click a stream's step number to open its recorded array. A held view links to the earlier measurement. **Tool calls** shows the call hierarchy. **State & action** plots selectable dimensions of the recorded vectors.
5. **Exports** lists real export directories. Open `manifest.json` or `samples.jsonl` even when there are no trajectories. Select a trajectory and open **Samples** to review its training rows and switch between the chosen and rejected assets of a preference pair. Overview links matching originals and exports in both directions when the public journals identify a unique source.

### Review the files

**Files** lists the selected episode's files and shared files separately. Expand a series to inspect a single frame or search by relative path. The default raw view includes metadata, a result summary and public data. Enable **Private diagnostics** for the complete result, audit, failure details, private state and shared run files. This setting clears on episode changes and is unavailable for exports. **Verify** checks the episode or release. The file inspector distinguishes missing references, empty files, read errors and checksum mismatches from files without an expected checksum.

- **Table** pages through JSONL records, 50 at a time by default. Select a row to inspect its fields and click a step to seek. Follow the timeline or pin the selection while playing. Steps start at zero and source line numbers start at one.
- **Document** expands nested objects and arrays. Search for fields or switch to **Raw** to inspect and copy the original record, including integer timestamps at full precision. **Schema** lists field paths, types, shapes, known units and examples.
- **Visual** opens NPZ arrays individually. Select a camera, mask or prediction, inspect an offset and length, or switch calibrated depth to a point cloud. Enlarge the workspace or enter fullscreen for large tables and arrays.

The read-only endpoints under `/api/data-engine` use IDs from `/catalog`. Fetch an episode's summary with `/episodes/{id}`, source rows with `/episodes/{id}/steps/{step}`, and file lists with `/episodes/{id}/files` or `/groups/{id}/files`. Request `/files/{fileId}` for details, `/files/{fileId}/records` for text records and `/files/{fileId}/arrays/{arrayId}` for a slice or preview. Each diagnostic request must opt in with `private=1`. The switch controls visibility on this local dashboard. It does not authenticate users.

### Replay in simulation

**Replay in sim** launches a separate local simulator for Dual Franka, LIBERO Classic, LIBERO-Pro or RoboCasa365 using the [dashboard runtime configuration](ENVIRONMENTS.md). BEHAVIOR-1K remains available for offline inspection. Replay requires a sealed original. For an export the dashboard matches the public journals against indexed originals and requires a single match. Use **Open matching raw episode** to inspect the source.

Replay checks the seal, reset identity and action contract, then executes each recorded native action in sequence. The action at step t produces observation t+1. Compare the recorded and simulated camera views at the same step. **Matched** covers measured proprioception, control step, instruction and recorded action effects through the reported progress. Numeric values use an absolute tolerance of 0.0001. Images are for visual comparison. The first difference links to its step, and the maximum numeric error tracks the entire replay so far.

For a headless check, run `alpha-gym-data replay-audit EPISODE --check-rgb` in the collection interpreter. The audit and the dashboard use the same simulator loop. The audit also checks each private world state and compares the actual camera pixels to the recorded NPZ or Zarr frames. A matching replay of a failed task still counts as a failed task.

The simulation controls pause, restart or stop the worker independently of playback. Seeking ahead shows the original frame until the simulator reaches it. Only one replay runs per dashboard. Stopping, switching episodes or closing the tab releases its temporary frames. Replay leaves source files and the Simulator session intact.

## Collect a first batch

This example uses the default Classic installation path. Substitute the launcher printed by the installer. Use a fresh output directory per task, profile and search version. Each branch writes a full trace, so budget storage for all trials before increasing parallelism.

```sh
PY="$PWD/outputs/libero-classic-runtime/alpha-gym-libero-classic-python"
RUN="$PWD/outputs/engine/classic-goal-0-rgb"
mkdir -p "$RUN"

# Optional one-scene diagnostic. Never used by the default training export.
"$PY" -m alpha_gym.data_engine collect --task 3 --profile benchmark_rgb \
  --diagnostic --shard 0/4 --output "$RUN/debug"

# Search four scenes, then compare surviving programs on sixteen other scenes.
"$PY" -m alpha_gym.data_engine search --task 3 --profile benchmark_rgb \
  --workers 2 --output "$RUN/search"

# Continue only if search wrote frozen.json.
"$PY" -m alpha_gym.data_engine collect --task 3 --profile benchmark_rgb \
  --frozen "$RUN/search/frozen.json" --workers 2 --output "$RUN/pilot"
alpha-gym-data verify "$RUN/pilot"
alpha-gym-data report "$RUN/pilot" --profile benchmark_rgb --output "$RUN/report.json"
alpha-gym-data export "$RUN/pilot" --profile benchmark_rgb \
  --view agent_tool_call --output "$RUN/agent"
```

The default profile is `robot_rgbd`. Pass the same explicit profile and optional `--models` file to search and collection. For a production shard, run

```sh
"$PY" -m alpha_gym.data_engine collect --task 3 --profile benchmark_rgb \
  --role production --shard 0/8 --workers 2 --resume \
  --frozen "$RUN/search/frozen.json" --output "$RUN/production-0"
```

Use shard indices 0 through 7 in separate directories, then pass multiple roots to `report` or `export`. Each shard takes every eighth row of the selected task, starting at its index. Resume verifies sealed episodes, case identity and lock identity. A partial episode needs separate investigation. Preserve failed attempts and use a fresh destination for retries. The report includes missing cases across the selected role, so a single-task run also shows the other tasks as missing.

## Splits and selection

| Role | Ordinals per parent | Use |
|---|---|---|
| `pilot` | 0–3 | 40 fixed acceptance cases. Frozen runs can supply demonstrations |
| `search` | 4–7 | Discovery and initial screening |
| `validation` | 8–23 | Paired comparison on training scenes |
| `research_test` | 24–27 | Frozen program evaluation only. Always excluded from exports |
| `production` | 28 onward | 22 per Franka task, 972 per LIBERO or RoboCasa task and 232 radio candidates. 6,130 total before qualification |

The ordinal selects a manifest row. It need not match the native instance ID. Each row carries the parent, template, goal family and Case record. The host reconstructs the expected row before launch. Eligible sources include historical Franka training programs, independent seeded LIBERO scenes, non-Target50 Pretrain300 tasks in pretraining kitchens and official BEHAVIOR Train instances. No official benchmark Case is eligible. The host also audits reset fingerprints. A different seed alone does not establish physical independence. These roles share parent tasks, so research-test performance measures held-out scenes. Assessing transfer to new tasks requires a separate parent-level split.

1. The teacher proposes up to three alternatives from simulator state. Feasibility checks vary by adapter. A public program receives an effect and solves input dependencies using the registered tools and pilot-specific routines.
2. Search compares up to eight candidate programs per scene (`--branches`). Each branch resets a fresh simulator. Equivalent resets are checked before comparing alternatives. Local retries use public evidence. Search never concatenates histories across resets.
3. A candidate needs a success in screening to reach validation. Ranking considers Wilson intervals, worst-group performance, reuse, recovery and cost. The winner needs a validation success and 20 distinct layouts across both phases. Inspect `trials.json` and `ranking.json` before using a lock. Even a weak candidate can satisfy these minimum gates.
4. The lock binds the task, profile, program, implementation digest and trial evidence. Collection resolves arguments again from each scene and rejects overlaps with the lock's evidence. Changing tool implementations requires a new search.

## Independent evaluation

Use the same robot and an unchanged registry for transfer. This command runs the frozen program learned for task 1 on task 2. A changed task must have the same publicly inferable effect. The new task cannot borrow the source task’s qualification. For a stricter test, reserve entire parents before collecting any diagnostics.

```sh
alpha-gym-data collect --task 2 --profile robot_rgbd --transfer \
  --frozen runs/franka-1/frozen.json --output runs/transfer
alpha-gym-data collect --task 3 --profile benchmark_rgb --stress sensor-outage \
  --frozen "$RUN/search/frozen.json" --shard 0/4 --output "$RUN/stress"
```

The sensor-outage test zeroes the first ten ticks of RGB in the RGB profile, or depth and depth validity in the RGB-D profile. It preserves original measurements privately. A tool may abstain immediately. Neither stress nor transfer trials contribute to training exports or skill mining. Keep these tests separate from ordinary failures.

## Sensor and model boundary

The simulator host owns private state, telemetry, native success and scoring. A spawned worker receives the projected observation through IPC. This data boundary assumes trusted tool implementations. Untrusted code requires a separate OS sandbox.

- `benchmark_rgb` exposes instructions, policy-camera RGB, allowed proprioception and public history. Depth and calibration artifacts stay private.
- `robot_rgbd` additionally exposes measured depth and calibration. Export these runs separately.

The `tools` command lists enabled contracts and unsupported names. A model file can enable optional tools. Include only the providers in use and replace each placeholder with a 64-character lowercase hexadecimal digest.

```json
{
  "segment": {"url": "http://127.0.0.1:8114", "sha256": "<segmenter digest>"},
  "policy": {"url": "ws://127.0.0.1:8767", "sha256": "<checkpoint digest>"}
}
```

The segmenter accepts a JSON POST at `/segment` with `image_base64` (PNG) and `text_prompt`. Each element of `results` supplies `shape`, `score`, `box` and `mask_base64` (one boolean byte per pixel). The operator must verify the configured segmenter digest at deployment. The client checks shape and score. LIBERO mask quality is checked offline. A Classic policy server must provide the [client's MessagePack handshake](../alpha_gym/data_engine/harness/providers/inference.py), including checkpoint identity, normalized seven-dimensional actions and a ten-step raw chunk at 20 Hz. Disconnected requests fail the attempt. Model services and weights are provided separately.

Run the radio qualification with a segment-only model file and a managed worker profile. The worker requires the matching training telemetry implementation. This path has no released training program.

```sh
alpha-gym-data collect --task 9 --diagnostic --qualification --profile robot_rgbd \
  --models segment.json --managed "$HOME/.config/alpha-gym/workers.json" \
  --shard 0/4 --output outputs/engine/radio-check
```

## Read and release traces

Each episode stores `metadata.json`, a reset audit, a public trace and private evaluator data. The sealed result includes checksums. Execution errors may produce `failure.json`. For T actions expect T + 1 observations, including step zero. Public calls link to parents and receipts by ID. Boundary artifacts deduplicate repeated reads of the same tick. Inspect controller measurements separately from requested actions. A successful controller command alone says nothing about object placement.

Give learners the selected export directory only. Its `manifest.json` describes the view and profile. Each row in `samples.jsonl` references public assets. At decision time read only the indicated observation and past receipts. Future frames and internal calls are available for other training views.

| View | Supervision |
|---|---|
| `agent_tool_call`, `agent_recovery` | Explicit root decisions, or those following adverse feedback |
| `program`, `skill_execution` | Reusable public program or nested executions |
| `policy`, `perception` | Action-aligned observations or perception calls and receipts |
| `preference`, `feasibility` | Different programs with contrasting outcomes from a matching reset and first observation, or individual call outcomes |

Default exports require qualified public-only frozen collections. Failure-oriented views can retain unsuccessful trials. The `--diagnostic` export flag allows exploratory analysis of additional qualified traces. Keep those exports outside training releases. A preference export can be empty when only one program ran per scene.

```sh
alpha-gym-data mine "$RUN/search" "$RUN/pilot" --batch 1 --output "$RUN/skills.json"
alpha-gym-data release "$RUN/skills.json" --batch 2 --output "$RUN/library.json"
```

Mining looks for parameterizable call sequences. Promotion requires two discovery layouts plus independent validation spanning at least three parents and two templates. Supply additional task roots to build that evidence. Release freezes eligible skills for a later batch. An empty library is valid. The runtime must explicitly integrate a released skill under its parent contract.

## Research release checks

Generate a private inventory in each task's simulator runtime before fitting the learner. Each task uses 4 search, 16 validation and 4 research-test resets. The command takes no actions and reads no policy outcomes. Reset-only directories stay out of episode reports. Keep these directories with the evaluator.

```sh
alpha-gym-data audit-resets --task 0 --output "$RUN/private-resets/0"
alpha-gym-data export "$RUN/production-0" --profile benchmark_rgb \
  --view agent_tool_call --split-audits "$RUN/private-resets" \
  --output "$RUN/release-audited"
```

Supply all task inventories together to catch cross-task reuse. The strict path requires coverage for every exported task, agreement with frozen evidence, unique inventory fingerprints, and no exact match with training layouts. Archive the expected digest independently and compare it with the release manifest. Regenerating both from modified inputs provides no authenticity guarantee. Identical hashes test the recorded representation only. Review near-duplicates and simulator versions separately.

Without `--split-audits`, export checks supplied excluded episodes and each program's own evidence. An omitted split can still hide overlap. Both paths stage files beside the requested destination and publish after validation. A failed export leaves the destination available for a clean retry.

Numbered pilot reports count one status per scheduled case. If a directory also contains counterfactual continuations, the default report lists them under `excluded_phases`. Pass `--phase branch` to inspect them separately. Registered v2 tasks use the observed-attempt metrics described in [Data Engine v2](DATA_ENGINE_V2.md). `multiple_attempts` means the case needs adjudication. `attempt_counts` counts every distinct attempt directory. Sort order cannot select a winning retry. Repeated aliases of one directory count once. Preserve the original report and document any retry policy before computing comparative metrics. Search branches are intentionally multiple attempts.

Offline verification of numbered v1 pilots requires the archived lock for collection, transfer, test and stress phases. It checks program identity, permitted roles, the original twenty screening and validation records and exclusion of the current layout. Launch additionally compares installed implementation identity. Older receipts without an explicit observation reference use their end step. Explicit references must agree with that step.

## Paired RGB studies

Use `bundle` for the matched learner experiment. For numbered v2 recordings it materializes only referenced RGB frames in the study’s NPZ format. Each decision must correspond to one call. For multi-call turns and paired teacher trajectories use the [RUA export](DATA_ENGINE_RUA.md). The original `export` command remains a single-view inspection path. Its manifest reports the audit scope and always has `paired_study_eligible=false`. The [current run](experiments/engine-audit-v2/record.md) is **within-layout only**. [Measurement definitions](formulation.md) describe the estimand and limitations.

1. Before production, enumerate every intended task and prefix using `audit-resets --production-count N`. This adds pilot and the first N production resets to the original 24. Keep the inventories private. Create a `cohort` over the complete intended population. Dedicate one root per task. Duplicate assignments, missing cases, aliases to conflicting layouts or an unrecognized geometry stop assembly. Planar comparisons currently cover Franka and LIBERO RGB tasks 0–6. Only Franka has native evidence here.
2. Retain the full search directories, including candidates, trials, ranking and rejected branches. Pass one `--freezes` file per selected task to make a collection lock. Pin earlier exposures with repeatable `--ancestor PATH PIN`. Keep independent copies of all printed digests. The same filesystem cannot establish custody or completeness.
3. Run `collect --role production --cohort ... --expected-digest ... --frozen ...`. A lock can restrict a larger census to a prespecified `--collect-count N`. Only scheduled cases run. Mismatched resets stop the attempt. Preserve failed attempts and never silently replace one with a retry.
4. Run `replay-audit EPISODE --check-rgb --output FILE` with the original simulator for **every** production attempt. State-only diagnostics omit the flag. Exact images are checked only in the explicit mode. Keep independent reports with the evaluator. The comparison uses exact RGB, the native world digest and a numeric tolerance of 0.0001. A renderer change can legitimately fail this same-runtime test.
5. Run `bundle` with all production roots, the private cohort and pin, and `--replays` files. Missing, partial or ambiguous attempts and replay disagreements stop assembly. Verified native failures remain in the private denominator. Every selected task must yield a paired episode. The optional `--within-layout` permits a restricted feasibility artifact when the screen flags overlap. It cannot authorize E1.
6. Mount only `OUTPUT/learner/` for training. `OUTPUT/private.json` contains the exclusion ledger and source identities. The learner subtree contains `manifest.json`, `actions.jsonl`, `decisions.jsonl` and shared RGB files. Read a row's archive at `assets/observation.frame.file`. The target is the native command or root call. Decision history contains earlier root actions and statuses. There is no teacher program, raw call log, future duration or private outcome column. Restrict the loader to the chosen view and current observation. The older dashboard's single-view Exports pane does not load this new format.
7. Check the learner copy with `verify-bundle --release PATH --expected-digest PIN`. Use `utility` with the same arguments for the fixed single-instruction smoke test. Review instruction and ordinal lookup counts. [Study planning and scoring](experiments/engine-v1/analysis.md) require linked artifacts, matched tasks, complete plan identity and independent adjudication hashes. Neither a valid digest nor a geometry screen proves scientific validity.

Reports support `--phase`. Ordinary research tests default to `test`, production to `collection`, and search and validation to their own phases. Pilot roots default to collection unless they contain exactly one ordinary phase. Transfer and stress always require explicit selection. Check `excluded_phases`, `freezes_by_task`, `mixed_freezes`, `multiple_attempts` and all missing cases before comparing rates.

See the [complete local command sequence](experiments/engine-audit-v2/record.md#reproduction) and [failures retained in the evidence record](experiments/engine-audit-v2/boundaries.md).
