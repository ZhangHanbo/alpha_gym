# Python reference

Import the public surface with `import alpha_gym as gym`. The catalog and case operations below use the installed metadata and operator-selected local indices. Simulator imports occur at native checks or launch.

| Function | Return value and constraints |
| --- | --- |
| `list_envs(kind=None, legacy=False)` | Canonical environment IDs. Filter by `playground` or `benchmark`. Dual Franka serves both. |
| `list_benchmarks()` | Versioned protocol IDs. |
| `describe(name)` | Static name, embodiment, category and available protocols for an environment or protocol ID. |
| `list_tasks(name, **filters)` | Ordered native IDs. Choose `suite`, `perturbation`, `family`, `split`, `task_set`, `category`, `scene`, `room` or `search` where applicable. Composition v1 defaults to eval. |
| `list_instances(name, task=..., split=None)` | Native finite identifiers. An empty list means the preset uses a fixed scene or an operator-provided seed. For a programmed scenario the ID is a generator index. |
| `resolve_case(name, task=..., instance=..., split=..., seed=..., **options)` | Validated, immutable `Case`. Omit unused fields. Protocol IDs reject exploratory settings. |
| `Case.record()` and `Case.from_record(record)` | JSON-compatible identity and validated reconstruction. Mismatched manifest digests fail closed. |
| `case.bind(**runtime)` | Copy with runtime endpoints, timeouts or paths attached. These fields never enter the portable record. |
| `make_env(case, **runtime)` | Context manager over a single native episode. `case.open()` is equivalent when runtime settings are already bound. |
| `make_env(name, task=..., **options)` | Resolve and open in one call. Legacy environment IDs still support their original options. |
| `preflight(name, task=..., **options)` | Report the scope of the check, catalog or native case. This does not run a reset. |

Use `from alpha_gym.catalog import rows, task_entry` to read detached descriptors. For example, `task_entry("libero_pro", "libero_goal_task/0")["label"]` reads the BDDL-derived instruction. For valid kitchen pairs use `alpha_gym.benchmarks.robocasa365.kitchen_pairs(task, split)`.

## Episode loop

`env.reset()` returns `(observation, info)`. A resolved seed is reused. Frozen cases reject conflicting seeds. Use the full reset identity to compare actual scenes. A public case describes the request. It does not prove a reset occurred.

`env.action_spec` describes the native `contract`, `frame`, `shape`, `dtype`, `components`, `units`, `low` and `high`. Bounds may be unspecified. Zero is not a valid hold for some absolute targets or rotation representations. `env.step(action)` returns `(observation, reward, terminated, truncated, info)`. Check `info["success"]` independently. A null success means no task result is available. Stop on either episode-end flag.

`env.camera_names` lists policy cameras. `env.render(name)` returns a frame mapping. `env.observe()` returns a detached copy of the latest confirmed observation. Check `env.capabilities` after reset to discover optional operations including an overhead viewer. A camera change does not issue a control step. Use `with` or call `env.close()` to release resources.

`StepRejectedError` means a step was rejected. Inspect `reset_required`. `StepUncertainError` means the last dispatched action may have executed. Preserve the confirmed prefix and reset or reconnect before any further motion.

## Case v2

`alpha_gym_case/v2` includes `env_id`, `task_id`, `instance`, `split`, `seed`, `protocol_id`, `manifest_sha256` and `options`. A protocol ID identifies an eligible configuration. Only a complete protocol evaluator report constitutes a score. Diagnostic takes also carry a verified reset and interactive purpose.

The runtime can use `endpoint`, `timeout`, `reset_timeout`, `source_root`, `config_root` and `robosuite_root` where supported. Bind them only from trusted operator settings. A portable case cannot select an SSH host, executable or credential.
