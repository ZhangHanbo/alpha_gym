# Discover, export and run cases

Use [alpha-gym-data](DATA_ENGINE_V2.md) for training manifests, physical qualification, teacher trials, public program search, collection and release checks.

Use [paired decisions](DATA_ENGINE_V21.md) for `alpha-gym-data generate-pairs`, `compare-programs` and `audit-decisions`. The two aligned export views are `agent_tool_call` and `controller_segment`.

Use `alpha-gym-rollout` from an installed checkout or `python -m alpha_gym.envs.rollout` from the repository root. All discovery, resolution and migration commands run offline.

```bash
alpha-gym-rollout --list-envs
alpha-gym-rollout --list-benchmarks
alpha-gym-rollout --env robocasa365/v1 --list-tasks --task-options '{"task_set":"target50"}'
alpha-gym-rollout --env robocasa365/v1 --task OpenDrawer --split pretrain --list-instances
alpha-gym-rollout --env robocasa365/v1 --task OpenDrawer --split pretrain --instance 0 --resolve
```

Choose a versioned benchmark ID to enforce its protocol. Use the unversioned environment ID to explore other cases. Legacy IDs such as `benchmark.robocasa365` remain accepted. `--resolve` prints one JSON object including canonical IDs, split, instance, seed, options and manifest digest. An empty instance list indicates a preset without enumerated resets or a missing local archive.

## Export JSONL for batch evaluation

```bash
alpha-gym-rollout --env franka_dual_pnp_compose/v1 --split dev --export-cases dev.jsonl
alpha-gym-rollout --env libero_classic/v1 --task libero_spatial/0 --export-cases spatial.jsonl
alpha-gym-rollout --env behavior_1k/2026 --instance 0 --export-cases --output public-first.jsonl
```

Select a single task with `--task`, or filter the catalog with `--task-options`. Exports follow catalog order and expand all finite instance IDs on the selected split. Use `--instance` for one ID per task. Fixed presets and explicitly seeded RoboCasa kitchens each produce one row. Without a split, composition uses eval and RoboCasa uses target. An export without a destination prints JSONL to stdout.

To make the export choice explicit, pass `--scope selected` for one requested or default reset per task, or `--scope all` for every finite instance. The latter validates the selected reset before expanding. The dashboard uses the same iterator and defaults to all instances for an export.

## Migrate v1 cases

```bash
alpha-gym-rollout --migrate old.jsonl --dry-run
alpha-gym-rollout --migrate old.jsonl --output cases.jsonl
```

Supply one portable case per line, a single JSON object or a JSON array. The command resolves v1 rows and checks existing v2 rows against the pinned catalog. It validates all rows before writing, reports the line number on failure and refuses to overwrite files. Dry runs print the resulting JSONL. Machine-specific paths and endpoints belong in `--runtime-options` at evaluation time.

## Run a policy

Run evaluation with the simulator's interpreter and a trusted Python policy callable accepting `(observation, info, action_spec)` and returning one native action.

```bash
alpha-gym-rollout --env dual_franka --task block_transfer --seed 0 \
  --options '{"direction":"right_to_left"}' --policy my_policy:act --max-steps 25
alpha-gym-rollout --batch spatial.jsonl --policy my_policy:act --policy-version checkpoint-7 \
  --max-steps 220 --output attempts.jsonl
```

Single episodes default to diagnostic mode and batches to strict mode. Add `--resume` to continue the same batch with the original policy version, case order and step budget. See [batch evaluation](BATCH_EVALUATION.md) for scoring and retry behavior and [RoboCasa365](ROBOCASA.md) for kitchen setup.
