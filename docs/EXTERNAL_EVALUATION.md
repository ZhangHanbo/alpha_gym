# Evaluate an external benchmark

Use `alpha-gym-benchmark` to freeze a complete set of cases offline, then run it
once inside the corresponding simulator runtime. The equivalent module command
is `python -m alpha_gym.evaluation.external`. For Dual Franka, see the
[ordered composition protocol](FRANKA_BENCHMARK.md).

## Choose the reporting population

A run includes every task and instance within the named selection. Omitting
filters selects the full protocol, with the default split shown below.

| Protocol | Allowed selections | Full default population |
| --- | --- | --- |
| `libero_classic/v1` | `--suite spatial`, `object`, `goal`, `10` or `90` | 130 tasks × 50 saved states |
| `libero_pro/v1` | `--suite spatial`, `object`, `goal` or `10`, optionally crossed with `--perturbation position`, `task`, `object` or `language` | 160 tasks × 50 saved states |
| `robocasa365/v1` | `--task-set` defaults to `all_tasks`. Kitchen and object `--split` defaults to `target` and also accepts `pretrain` | 317 tasks × 50 generated scenarios per split |
| `behavior_1k/2026` | `--split public_test` | 100 tasks × 10 reporting instances, indices 0–9 |

LIBERO uses seed 0 and native saved states. RoboCasa accepts all named
[upstream dataset groups](ROBOCASA.md), including `target50` and
`pretrain300`. The group selects tasks, while the split selects the
kitchen and object pool. Its scenario indices identify Alpha Gym's deterministic
generation requests. The 48 exploration-only tasks have no reporting horizon.
BEHAVIOR uses the stock 2026 worker with seed 0. The dashboard can also explore
additional public instances and training cases.

## Freeze the manifest

A manifest contains the protocol, selection, evaluator source digest and ordered
portable cases, including the catalog digest, split, seed and instance.
Freezing requires no simulator imports, worker or policy. These examples are
independent.

```sh
alpha-gym-benchmark --protocol libero_classic/v1 --suite spatial \
  --manifest spatial.json

alpha-gym-benchmark --protocol libero_pro/v1 --suite goal --perturbation task \
  --manifest pro-goal-task.json

alpha-gym-benchmark --protocol robocasa365/v1 --task-set target50 --split target \
  --manifest target50.json

alpha-gym-benchmark --protocol behavior_1k/2026 --manifest public-test.json
```

Keep the manifest with the policy revision and results. Execution reconstructs
the entire ordered population and compares it to the manifest before opening
the first environment. Edits to task order, individual cases, task counts,
catalog hashes or the evaluator invalidate the comparison. Use the same
Alpha Gym revision to freeze and score. The runner accepts no case limit,
arbitrary seed, horizon override, retries or simulator options.

## Run a policy

Use the matching [LIBERO installation](LIBERO.md) or [RoboCasa runtime](ROBOCASA.md).
For example, after installing LIBERO-Pro and putting an importable
`my_policy.predict` in that runtime, execute the frozen 500-episode selection.

```sh
PRO="$PWD/outputs/libero-pro-runtime/alpha-gym-libero-python"
"$PRO" -m alpha_gym.evaluation.external --manifest pro-goal-task.json \
  --policy my_policy:predict --policy-version model-and-code-revision \
  --output pro-goal-task.jsonl
```

The callable receives `(observation, info, action_spec)` and returns one
native action vector. A stateful callable may implement `reset()` to clear
episode state. `info` is empty. Policy inputs contain only `instruction`,
`proprioception` and `cameras[name]["rgb"]`. The runner copies the sensor
values and reads any lazy default cameras without advancing the episode.
The evaluator withholds task IDs, seeds, reset diagnostics, camera calibration,
depth, rewards and success signals. Use trusted Python policies. This interface
does not isolate policy code from the host process.

Each episode uses its native reset horizon and stops at native termination or
truncation. The evaluator checks the resolved identity and native clock,
compares declared task horizons to the catalog, and checks the stock BEHAVIOR
timeout against the worker. A truncated episode can only count as successful
if the native result declares success.

## Provide a BEHAVIOR worker for each case

The server operator supplies a Python callable `endpoint_provider(case) -> str`.
It receives a resolved `alpha_gym.Case` for each attempt and must return a
reachable endpoint for the matching task, public-test split and instance.
For a preconfigured worker pool, a minimal provider can read an operator-owned
mapping from a local file.

```python
# worker_pool.py
import json
from pathlib import Path

workers = json.loads(Path("workers.json").read_text())

def endpoint(case):
    return workers[f"{case.task_id}/{case.split}/{case.instance}"]
```

Map each key to a gRPC endpoint such as `127.0.0.1:55053`. A provider may
also prepare a fresh worker and wait until ready before returning. A fixed
single-case worker cannot serve the entire split. The adapter checks the
worker descriptor before reset and closes the episode after the attempt.
The provider and endpoint stay outside the portable case manifest.

```sh
alpha-gym-benchmark --manifest public-test.json --policy my_policy:predict \
  --policy-version model-and-code-revision --endpoint-provider worker_pool:endpoint \
  --output public-test.jsonl
```

## Interpret results

The JSONL file contains a run header, a start and result for each zero-based
index, then a summary. The start records the complete case. Results include
reset provenance, action contract, actual control steps, horizon, native success,
termination, truncation, any available terminal native metrics and error phase.
Each record is flushed to disk. An unmatched start after an interruption has an
unknown outcome. Files are exclusive and cannot be overwritten or resumed.

The summary divides native successes by all selected cases. Errors count as
failed attempts and remain visible. Exit code 2 indicates a configuration error
or a completed run containing errors. Report the manifest digest, exact
selection, policy revision, all errors and denominators. Publish interrupted
runs separately from complete runs. Review error details for machine-local
information before sharing.

The report includes task groups and applicable suite, perturbation, combined
suite and perturbation, scene, category and task-set groups. A group describes
the intersection with the chosen cohort. RoboCasa groups overlap, so summing
their counts can double-count episodes. These are Alpha Gym reports of native
success under a common observation contract. External challenge rankings may
use different sensor access, populations or metrics.
