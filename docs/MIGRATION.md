# Migration to 1.0

New callers should use canonical IDs. Version a reporting protocol independently of its simulator. Dotted IDs remain accepted for native compatibility and emit a deprecation warning when opened. Use `list_envs(legacy=True)` if an older consumer still indexes by dotted ID.

| Legacy ID | Environment | Protocol where applicable |
| --- | --- | --- |
| `playground.franka` | `dual_franka` | `franka_dual_pnp_compose/v1` for the independent population |
| `playground.flexiv` | `dual_flexiv` | Playground |
| `playground.autolife` | `autolife` | Playground |
| `benchmark.libero` | `libero_classic` | `libero_classic/v1` |
| `benchmark.libero_pro` | `libero_pro` | `libero_pro/v1` |
| `benchmark.robocasa365` | `robocasa365` | `robocasa365/v1` |
| `benchmark.behavior_1k` | `behavior_1k` | `behavior_1k/2026` |

A historical `composition` preset with `task_id="train_atomic_00"` and `replica_index=7` becomes `task="composition/train_atomic_00", instance=7`. The seven historical splits remain development data. Keep the independent v1 dev and eval populations separate. Never infer training membership from a missing split.

```sh
alpha-gym-rollout --migrate original.jsonl --dry-run
alpha-gym-rollout --migrate original.jsonl --output v2.jsonl
```

Keep originals and their fingerprints. A migrated request has a new identity. Existing batch histories and take journals retain their original schema. Continue an interrupted legacy batch with the original ordered case inputs and settings. The formal evaluators use exclusive output files and one attempt per case.

Import `Case`, `Env`, `ActionSpec` and `Observation` from `alpha_gym` or `alpha_gym.core`. The historical `alpha_gym.envs.cases.Case` constructor is retained for v1 requests. Use `gym.resolve_case` for new cases. `gym.Case.from_record` also migrates v1 JSON. Native adapters now live in `alpha_gym.benchmarks.<name>.adapter` and factories in `alpha_gym.playground.presets`. Compatibility modules retain the original imports. The earlier TaskSpec registry remains available for stored native tasks and historical tooling.

For agent and policy clients, pin the installed Alpha Gym version with the model and record the manifest hash. Evaluate every replica exactly once. Avoid a generic 1,000-step policy cap on benchmark episodes. Keep the unit of action, controller, reset instance, and policy-visible observations consistent with the selected protocol.
