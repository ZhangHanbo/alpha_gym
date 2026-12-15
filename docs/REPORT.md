# Evaluation report template

Use a separate report for every protocol, split, policy revision and inference configuration. Attach the complete JSONL attempt log and the exact manifest or generator version. A dashboard recording is evidence of interaction only.

## Experiment identity

| Field | Value to provide |
| --- | --- |
| Protocol and environment | Versioned protocol ID, native environment ID, Alpha Gym version and source revision |
| Population | Split and all filters, expected case count, manifest SHA-256, exact generator revision |
| Policy | Code and checkpoint digests, model revision, inference parameters and randomness |
| Development | Training datasets, development cases, model selection rule and all previous exposure to evaluation cases |
| Contract | Sensors, shapes, action specification, control rate and stopping rules |
| Infrastructure | Python, native library and asset versions, OS, devices and worker package identity |
| Reproduction | Exact launch command, configuration without credentials and output checksums |

## Results

| Group | Expected | Attempted | Succeeded | Errors | Unknown | Success rate | 95% interval | Mean steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| All | | | | | | | | |
| Each protocol group | | | | | | | | |

State the aggregation unit, denominator, interval procedure and random seed. Preserve failures, timeouts, safety violations and unconfirmed attempts. Report incomplete runs separately. Explain any discrepancies from the pinned runtime or state fingerprints. Never combine selective reruns into a single score.

- For [Franka](FRANKA_BENCHMARK.md), use the evaluator's interval resampled over programs. Include both families, stage completion, safety violations, action counts and the manifest verification result. Report order generalization only.
- For [external benchmarks](EXTERNAL_EVALUATION.md), include suite and perturbation, kitchen split and task set, or activity and scene as appropriate. Disclose overlapping groups and retain native terminal metrics. Label any additional interval calculations with their method. Distinguish Alpha Gym runs from upstream submissions.
- Document manual takeovers, privileged state or alternate controllers as separate exploratory runs. Exclude these from protocol scores.

## Reproducible development check

The [hold policy](../alpha_gym/baselines/hold.py) reads the 16 measured joint and gripper values and appends 20 N for each hand. The following **one-tick diagnostic** checks the full development path. It intentionally makes no placement attempt.

```sh
alpha-gym-rollout --env franka_dual_pnp_compose/v1 --split dev --export-cases dev.jsonl
alpha-gym-rollout --batch dev.jsonl --policy alpha_gym.baselines.hold:franka \
  --policy-version hold-v1 --max-steps 1 --output dev-check.jsonl
```

The macOS arm64 reference check used Python 3.11 and PyBullet 3.2.7. It produced 120 distinct first attempts, one confirmed control step on each case, 120 diagnostic step limits, zero native successes and zero execution errors. No evaluation case was run by this policy. The exact SHA-256 of the exported development JSONL was `fd4175644a7fe6eff3dd7b931f387db859c5b23a976aa02e0b77133a33932b80`. The [reset qualification](FRANKA_BENCHMARK.md) is a separate test. Neither check measures a trained policy's performance.
