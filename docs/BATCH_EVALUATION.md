# Reproducible policy runs

Use the simulator's Python environment for the cases you plan to run. The installed entry point is `alpha-gym-rollout`. From a source checkout you can also use `python -m alpha_gym.envs.rollout`.

## Observation modes

| Mode | Inputs to the policy | Default use |
| --- | --- | --- |
| `strict` | Instruction, proprioception and configured camera frames, an empty info dictionary, and the native action specification | Batch evaluation |
| `diagnostic` | Full adapter observation and detached info, including privileged simulator data where available, and the native action specification | Existing single-case Python and CLI runs |

Set `--mode strict` or `--mode diagnostic` explicitly to override the default. Use strict runs when comparing policies. Record diagnostic runs separately. Both modes execute trusted Python code. Treat sensor arrays as read-only. The evaluator keeps its scoring information independent of the policy's info dictionary.

## Example

Save the following policy as `example_policy.py` on the Python import path. It holds a dual Franka robot in Cartesian mode.

```python
from alpha_gym.simulations.pybullet.action import hold_action


def act(observation, info, action_spec):
    return hold_action().values
```

Run one case and write the result to a new file.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
alpha-gym-rollout --env playground.franka --task block_transfer --seed 0 \
    --options '{"direction":"right_to_left"}' --policy example_policy:act \
    --max-steps 5 --mode strict --output result.json
```

Omit `--output` for JSON on stdout. The installed command and module entry point route native simulator and policy logs to stderr. The result contains the requested case, resolved reset identity, observation mode, confirmed steps, action contract, native outcome and stop reason. A runner step limit is separate from native truncation. A missing success result remains unknown.

For a batch, save one JSON object per line as `cases.jsonl`. Omit `schema` for hand-written requests or set it to `alpha_gym_case/v1`.

```jsonl
{"env_id":"playground.franka","task_id":"block_transfer","options":{"direction":"left_to_right"},"seed":0}
{"env_id":"playground.franka","task_id":"block_transfer","options":{"direction":"right_to_left"},"seed":0}
{"env_id":"playground.franka","task_id":"free_play","seed":4}
```

```bash
alpha-gym-rollout --batch cases.jsonl --policy example_policy:act \
    --policy-version hold-v1 --max-steps 5 --output attempts.jsonl
```

The command runs cases in order. Each attempt gets a fresh environment. If the callable policy exposes a zero-argument `reset()` method, the runner invokes it before each case and each fresh attempt, without passing task metadata. For per-case policy construction, call `run_rollout` separately with each policy instance. Each output row includes the input index, attempt number, policy version, run settings, case, result and any error. The command prints a summary and exits with status 2 if a case ended with an execution error. An unsuccessful native outcome is still a completed run.

Repeat the command with `--resume` after interruption. The runner checks the ordered cases, policy name, version, observation mode and step budget against the previous run. It preserves completed attempts and discards an incomplete last row after verified records. A new run refuses to overwrite an existing file. Use one writer per file.

Retries default to zero. Set `--retries 1` for up to one extra attempt after a temporary connection failure or timeout, including a lost step response. An uncertain episode preserves its confirmed prefix. Retries start again from reset and never resubmit an ambiguous action into the active episode. Policy exceptions, rejected actions, unknown simulator faults and failed native goals are recorded without retry. Increase the retry budget on resume if a worker was previously unavailable.

## Portable cases and worker settings

Use `Case.record()` to export a portable request for the batch file, and `Case.from_record(...)` to load it. A recording can supply the same request through `Case.from_recording(manifest["identity"], runtime_options=...)`. The exported options omit machine-local endpoints, timeouts and source roots. The diagnostic fields of raw rollout reports can still contain paths or error details. Review them before sharing reports externally.

For remote cases, put the endpoint in `--runtime-options '{"endpoint":"127.0.0.1:50051"}'` and use a compatible prestarted worker. The runtime options apply to the batch, so group cases by runtime and worker. Connection settings can also include `timeout`, `reset_timeout`, `source_root` and `robosuite_root` when supported by that environment. Use the same resolved runtime versions and assets to compare runs.

For Franka composition, request the program in `options.task_id` and select `options.replica_index` from 0 through 49. Omit the seed. A seed that conflicts with the frozen replica is rejected at construction or reset. Transfer identities identify the direction, selected object and destination. MobilePush's per-worker reset counter remains in diagnostics and does not affect identity comparisons.

## Custom presets in isolated processes

Place the [preset registration](ENVIRONMENTS.md#author-a-preset) in an importable Python module, for example `lab_presets`. Install that module in each relevant discovery and worker interpreter, then set the following before starting the dashboard or the rollout runner.

```bash
export ALPHA_GYM_PRESET_MODULES=lab_presets
alpha-gym-rollout --list-tasks --env playground.franka
```

Use comma-separated Python module names for multiple trusted preset modules. Registration occurs on import during playground discovery or construction in each interpreter. The operator chooses which modules to load. Recording bundles cannot introduce arbitrary module imports.
