# Python reference

Import the public surface with `import alpha_gym as gym`. The catalog and case operations below use the installed metadata and operator-selected local indices. Simulator imports occur at native checks or launch.

| Function | Return value and constraints |
| --- | --- |
| `list_envs(kind=None, legacy=False)` | Canonical environment IDs. Filter by `playground` or `benchmark`. Dual Franka serves both. |
| `list_benchmarks()` | Versioned protocol IDs. |
| `describe(name)` | Static name, embodiment, category and available protocols for an environment or protocol ID. |
| `list_tasks(name, **filters)` | Ordered native IDs. Choose `suite`, `perturbation`, `family`, `split`, `task_set`, `category`, `scene`, `room` or `search` where applicable. Composition v1 defaults to eval. |
| `list_instances(name, task=..., split=None)` | Native finite identifiers. An empty list means the preset uses a fixed scene or an operator-provided seed. For a programmed scenario the ID is a generator index. |
| `iter_cases(name, *, task=None, task_options=None, scope="all", **options)` | Yield validated cases in native order. Use `scope="selected"` for one explicit or default reset per task. |
| `resolve_case(name, task=..., instance=..., split=..., seed=..., **options)` | Validated, immutable `Case`. Omit unused fields. Protocol IDs reject exploratory settings. |
| `Case.record()` and `Case.from_record(record)` | JSON-compatible identity and validated reconstruction. Mismatched manifest digests fail closed. |
| `case.bind(**runtime)` | Copy with runtime endpoints, timeouts or paths attached. These fields never enter the portable record. |
| `make_env(case, **runtime)` | Context manager over a single native episode. `case.open()` is equivalent when runtime settings are already bound. |
| `make_env(name, task=..., **options)` | Resolve and open in one call. Legacy environment IDs still support their original options. |
| `preflight(name, task=..., **options)` | Report the scope of the check, catalog or native case. This does not run a reset. |

Use `from alpha_gym.catalog import rows, task_entry` to read detached descriptors. For example, `task_entry("libero_pro", "libero_goal_task/0")["label"]` reads the BDDL-derived instruction. For valid kitchen pairs use `alpha_gym.benchmarks.robocasa365.kitchen_pairs(task, split)`.

## Ordered cases and complete cohorts

Use `task` to choose one ID or `task_options` to filter the catalog. The iterator validates the selected reset even when expanding every initial state. Fixed and explicitly seeded resets without a finite population appear once.

```python
import alpha_gym as gym
from alpha_gym.evaluation import cohorts

selection = dict(task="libero_spatial/0", instance=17)
one = list(gym.iter_cases("libero_classic", scope="selected", **selection))
all_states = list(gym.iter_cases("libero_classic", scope="all", **selection))
assert len(all_states) == 50 and one == [all_states[17]]
planned = cohorts.plan("libero_classic/v1", suite="spatial")
assert len(planned["cases"]) == 500
```

`cohorts.plan(protocol, **filters)` resolves an entire reporting population offline. Each plan entry extends a portable case record with `case_id` and, for Franka, `episode_id`. Export a bare portable record with `case.record()` when preparing diagnostic batches.

`cohorts.evaluate(protocol, filters=..., policy=..., policy_name=..., policy_version=..., output=Path(...))` delegates to the [Franka](FRANKA_BENCHMARK.md) or [external](EXTERNAL_EVALUATION.md) evaluator. Supply `endpoint_provider` only for BEHAVIOR. The output directory receives `manifest.json` and `results.jsonl` using exclusive writes. The result retains `native_summary` and ordered `trials`. Only a complete, error-free and comparable run receives `official_sr`. An interruption leaves the original journal prefix intact.

## Episode loop

`env.reset()` returns `(observation, info)`. A resolved seed is reused. Frozen cases reject conflicting seeds. Use the full reset identity to compare actual scenes. A public case describes the request. It does not prove a reset occurred.

`env.action_spec` describes the native `contract`, `frame`, `shape`, `dtype`, `components`, `units`, `low` and `high`. Bounds may be unspecified. Zero is not a valid hold for some absolute targets or rotation representations. `env.step(action)` returns `(observation, reward, terminated, truncated, info)`. Check `info["success"]` independently. A null success means no task result is available. Stop on either episode-end flag.

`env.camera_names` lists policy cameras. `env.render(name)` returns a frame mapping. `env.observe()` returns a detached copy of the latest confirmed observation. Check `env.capabilities` after reset to discover optional operations including an overhead viewer. A camera change does not issue a control step. Use `with` or call `env.close()` to release resources.

`StepRejectedError` means a step was rejected. Inspect `reset_required`. `StepUncertainError` means the last dispatched action may have executed. Preserve the confirmed prefix and reset or reconnect before any further motion.

## Case v2

`alpha_gym_case/v2` includes `env_id`, `task_id`, `instance`, `split`, `seed`, `protocol_id`, `manifest_sha256` and `options`. A protocol ID identifies an eligible configuration. Only a complete protocol evaluator report constitutes a score. Diagnostic takes also carry a verified reset and interactive purpose.

The runtime can use `endpoint`, `timeout`, `reset_timeout`, `source_root`, `config_root` and `robosuite_root` where supported. Bind them only from trusted operator settings. A portable case cannot select an SSH host, executable or credential.


## Paired data generation

Import `DataEngine` from `alpha_gym.data_engine`. The [paired runbook](DATA_ENGINE_V21.md) describes separate runtime interpreters, qualification and the private control.

| Method | Result |
| --- | --- |
| `DataEngine.generate_pairs()` | Fixed manifest of 104 layouts and 208 registered training-scene interventions. No simulator needed. |
| `engine.compare_programs(manifest, environment, output=run, qualification=checks, workers=1, stage="develop")` | Runs the public development groups and writes per-family locks. Use `stage="evaluate"` to run the frozen groups once. Returns the family directory. |
| `DataEngine.audit_decisions(run, workers=4, output=path)` | Recomputes the full schedule, matching and recovery evidence and confidence intervals. The default worker count is one. |
| `engine.export(root, "controller_segment", output=dest)` | Exports directly recorded controller intervals. Use the [publication options](DATA_ENGINE_CONTROLLERS.md) to require independent release evidence. |
