# Data Engine v2 operations

Use the configuration workflow to turn a training-task manifest into a frozen public program and independent, auditable executions. A catalog entry means a task can be described. Physical qualification, teacher success, public success and publication each require separate evidence. See the [measured results](DATA_ENGINE_RESULTS.md) for tested coverage.

| Reference | Scope |
|---|---|
| [Paired decisions v2.1](DATA_ENGINE_V21.md) | Matched initial states, conditional tools, controller labels, failure branches and fixed-route controls |
| [Example YAML](data-engine-v2.yaml) | One Classic drawer task, 32 scenes, four production attempts |
| [Task factory](DATA_ENGINE_TASKS.md) | Recipes, parent splits, qualification evidence and verifier tests |
| [Simulation teacher](DATA_ENGINE_TAMP.md) | Geometric hypotheses, execution and Solve@K |
| [Episode runtime](DATA_ENGINE_RUNTIME.md) | Public sessions, frame storage and verified interventions |
| [Pilot workflow](DATA_ENGINE.md) | Native runtime installation, numbered tasks, optional models and legacy traces |

## Run one experiment

From the repository root, install `python -m pip install -e '.[engine]'` in the analysis environment. Install the [Classic and Pro runtimes](LIBERO.md) separately and ensure the selected simulator interpreter also has the engine dependencies. Use the paths printed by the installers if they differ from the defaults below. Both archives are needed to check 14,500 protected initial states. Only the selected simulator runs.

```sh
export ALPHA_GYM_LIBERO_CLASSIC_ROOT="$PWD/outputs/libero-classic-runtime/libero-classic"
export ALPHA_GYM_LIBERO_PRO_ROOT="$PWD/outputs/libero-pro-runtime/libero-pro"
PY="$PWD/outputs/libero-classic-runtime/alpha-gym-libero-classic-python"
CFG=docs/data-engine-v2.yaml
RUN=outputs/data-engine/classic-drawer
data_engine() { "$PY" -m alpha_gym.data_engine "$@"; }

data_engine generate --config "$CFG"
data_engine qualify --config "$CFG" --manifest "$RUN/cases.json"
```

Check `qualification.json` for invalid resets, conflicts, shortfalls and untested rows. The physical probe checks reset, a hold and another reset. A valid row alone establishes no solve. Use `--limit 1 --output "$RUN/probe.json"` for a separate smoke test. Manifest, qualification and bundle files use exclusive creation. Spawned simulator pool workers use a single BLAS thread by default when the engine extra is installed. Set the library environment variable, such as `OPENBLAS_NUM_THREADS`, before launch to override this default. Keep the working directory fixed and choose a new root and matching qualification path for another experiment.

Run the private teacher on one training pilot, then search and freeze. Inspect `private/teacher/evaluation.json` in the teacher output. Only a verified physical execution counts as a solve. The teacher command provides separate evidence for readiness. Search constructs its own proposals.

```sh
CASE=$("$PY" -c 'import json,sys; print(next(r["id"] for r in json.load(open(sys.argv[1]))["records"] if r["role"]=="pilot"))' "$RUN/cases.json")
data_engine teacher --manifest "$RUN/cases.json" --case "$CASE" --k 3 \
  --output "$RUN/teachers/$CASE"
data_engine search --config "$CFG"
data_engine freeze --run "$RUN/search"
data_engine collect --config "$CFG"
data_engine verify "$RUN/production"
```

Check `search/search.json` before freezing. Search compares candidate public programs on four training resets and runs survivors on sixteen validation scenes. Freeze rechecks the winning receipts, including failures, and writes `search/bundle.json` only for passing tasks. Preserve the whole search directory. The bundle references its neighboring manifest and per-task locks. A missing source produces an explicit unsupported record in the collection report. A freeze is permission to attempt independent scenes and gives no minimum deployment reliability.

## Configuration and isolation

`DataEngine.from_config(path)` loads a YAML mapping and rejects unknown options. The CLI reads paths relative to the process working directory.

| Keys | Meaning |
|---|---|
| `root`, `environment`, `families` | One batch directory and one of `dual_franka`, `libero_classic`, `libero_pro`, `robocasa365`, `behavior_1k`. Select family names, exact task IDs or `[all]`. Omit families for the starter selection |
| `scenes_per_task`, `holdout`, `transfer` | Maximum population per task and two disjoint lists of reserved parent IDs or fully qualified task references. Set these before generating cases |
| `profile`, `toolset` | `benchmark_rgb` or `robot_rgbd`, and `minimal`, `atomic` or `skills`. Keep the same combination throughout a run |
| `models`, `managed` | Optional provider mapping or JSON path and a [managed worker profile](REMOTE_WORKERS.md). Keep deployment paths out of exported observations |
| `workers`, `branches` | Parallelize independent scenes. Budget 1–8 search branches per scene. Use a single worker for Isaac |
| `manifest`, `qualification`, `run`, `frozen`, `output` | Override case index, signed-off qualification input, search root, bundle path and collection destination. When overriding `run`, update `frozen` too |
| `split`, `sources`, `shard` | Collection role, mapping from held-out task references to frozen source references, and zero-based partition such as `"0/4"` |

The first 28 ordinals on a training parent reserve 0–3 for pilot, 4–7 for search, 8–23 for validation and 24–27 for `test_scene`. Production starts at 28. Search needs at least 24 scenes. Finite populations report shortfalls. An unseen task or transfer parent is reserved in full as `test_task` or `test_transfer`. The factory groups LIBERO perturbations and identical goals and rejects known development parents as unseen. Evaluate held-out splits after freezing and never use those traces as training data.

For generated tasks, provide independent verifier examples and replayable teacher evidence to `qualify --evidence FILE`, then set the qualification path in YAML. See the [evidence format](DATA_ENGINE_TASKS.md). Some catalog entries lack executable operators. BEHAVIOR radio support is experimental and remains outside frozen search.

Use `collect --config "$CFG" --shard 0/4 --workers 2` for the first of four disjoint slices. Use the same partition and `--resume` to reuse sealed episodes after identity checks. Preserve incomplete attempts separately. Changing the scene set, implementation, model or public capability set warrants a fresh experiment.

## Analyze and publish

```sh
data_engine metrics "$RUN/production" --teachers "$RUN/teachers" \
  --index "$RUN/episodes.parquet" --output "$RUN/metrics.json"
data_engine failures "$RUN/production" --output "$RUN/failures.json"
data_engine readiness "$RUN/production" "$RUN/search" --teachers "$RUN/teachers" \
  --output "$RUN/readiness.json"
```

Read the per-shard reports alongside episode metrics. An unsupported case has metadata and a failure record, with no fabricated actions. Older reports can have unsupported rows without episode directories. The optional Parquet index belongs outside the raw episodes. `compare BASELINE CANDIDATE` compares paired trials. Use equivalent hardware and preserve timing provenance. `derive EPISODE` replays a verified, unmodified local training trace in its native simulator. It requires the matching runtime.

A publishable capability is scoped to task, profile, toolset and program. It needs a verified frozen production win, a confirmed public execution failure on another layout and an independent verified teacher solve. The failure must involve actual motion steps and belong to qualifying evidence. Infrastructure errors, uncertain steps and unrelated search failures do not count. Use `readiness --require-all` for a strict whole-pilot gate. The single-task example cannot establish readiness for all ten pilots.

Only run the following publication command after checking evidence. It can correctly reject an otherwise successful run with no qualifying failure.

```sh
data_engine export "$RUN/production" --profile benchmark_rgb --view agent_tool_call \
  --publish --teachers "$RUN/teachers" --evidence "$RUN/search" \
  --output "$RUN/release"
```

Additional search evidence is for verification only. Ordinary exports without `--publish` are local research artifacts. Give learners only a public export of one sensor profile. Never expose raw episode folders, teacher plans, private evaluation data or future observations as model inputs.

## Trace semantics

The simulator host owns privileged state and the native dispatcher. A separate public worker uses the projected observation, tool contracts and receipts. Run trusted implementations only. RGB-D runs may expose sensor depth and calibration. RGB runs keep both private. Model-derived outputs must originate from permitted inputs.

A decision can request several ordered calls. The trace ties the executed prefix to that decision and preserves nested tool invocations separately. Training labels use the explicit agent choices. A skill's internal calls remain available through `skill_execution`. Control steps have their own clock, with one initial observation and one observation for every confirmed action. V2 RGB frames use chunked Zarr storage. A reset or counterfactual branch starts a separate trace. Keep failed and interrupted attempts for analysis without splicing them into successful demonstrations.

### Interrupted writes

The host journals a requested action before dispatch. The bounded writer can compress frames during public inference. Before the next dispatch the host waits for preceding writes and checks free disk space. If less than one raw RGB set plus a 64 MiB reserve remains, the host suspends dispatch for up to 30 seconds. A timeout raises a storage error and ends that attempt. Capacity checks are advisory across workers. An interrupted write may leave one unresolved control step. Use `partial(path)` from `alpha_gym.data_engine.datasets.verify` to inspect the confirmed prefix. Never concatenate a restart onto this trace.

### Reading the local results

Use `alpha-gym-dashboard --port 8000` and open [Data Engine](http://127.0.0.1:8000/#view=data-engine). Select an episode to inspect decision targets, root calls, internal calls and camera frames. A public sample directory is sufficient for offline viewing. A raw episode can also show private state and failure details on the host. See the [inspection guide](DATA_ENGINE_TASKS.md#inspect-an-offline-run) and [measured results](DATA_ENGINE_RESULTS.md).
