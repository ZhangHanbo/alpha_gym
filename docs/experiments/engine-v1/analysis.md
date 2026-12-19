# E1 pilot analysis contract

[Study design](spec.md) · [Scorer](../../../alpha_gym/data_engine/evaluation/paired.py) · [Synthetic checks](../../../tests/unit/test_data_engine_paired.py)

No measured learner outcomes accompany this contract. Keep the protocol, schedule, adjudications and report with the independent evaluator. These artifacts disclose held-out identities.

## Before unblinding

Freeze task and seed selection before acquisition. Archive the evaluation-ready protocol after validation selects checkpoints and before any research-test evaluation. It is one JSON object with these exact keys.

| Key | Required value |
| --- | --- |
| `tasks` | Sorted unique nonempty subset of 0–6. Franka and LIBERO only, common benchmark RGB contract. Record all scope exclusions prospectively. |
| `seeds` | Five sorted unique unsigned 32-bit training seeds shared across arms. |
| `pins` | Object with `release`, `split_inventory`, `training`, `tool_registry`, `worker`, `evaluator`. Each value is a lowercase SHA-256 digest. Archive the paired production release, private inventory, full training configuration with cost ceilings and selection rule, public implementations, runtime image and adjudication code under those identities. |
| `policies` | Objects `native`, `tool`, `duration`, each mapping string seed to a distinct SHA-256 run bundle identity. Include seed, arm, validation record and checkpoint hashes for all selected robots in each bundle. |
| `resets` | Case ID to `audit.json` physical_digest for every selected research ordinal 24–27. Use the private pre-outcome audit. Each case must have a distinct physical reset. |

```sh
alpha-gym-data study-plan --protocol private.json --cohort cohort.json --release release/learner --output plan.json
# Archive the plan and give its digest to an independent custodian before running any slot.
alpha-gym-data study-score --plan plan.json --expected-digest "$PIN" \
  --cohort cohort.json --release release/learner \
  --outcomes results.jsonl --adjudications-digest "$ADJUDICATIONS_PIN" --output metrics.json
```

Use both archived digests from the custodian. Set `pins.split_inventory` to the private cohort digest and `pins.release` to the learner manifest digest. Both planning and formal scoring recheck the release files, matching cohort, reset assignments, geometry screen and decision-label support. The Python `analyze` helper alone is for arithmetic checks only. The analyzer reconstructs cases and slots and rejects any departure from the original plan. There are 60 scheduled trials per task. Slot order is canonical for accounting. Randomize execution separately with a recorded allocation seed to balance drift.

## Evaluator input and trust boundary

Emit one JSON line per attempted slot. Copy exactly the slot keys `case`, `seed`, `arm`, `policy`, `reset` after comparing them to the actual rollout. Add `plan` (archived digest), `evidence` (unique SHA-256 of the adjudicated attempt bundle) and `status`. Use `success` or `failure` only with a verified native verdict. Record safety stops as `aborted` and runtime failures as `error`. Unattempted slots have no input row. Reused evidence, duplicate slots and malformed records fail analysis. Preserve all attempts for independent adjudication before unblinding.

After checking each status and evidence reference against the trial archive, the independent evaluator freezes the exact UTF-8 JSONL bytes and deposits their SHA-256 (for example, from `sha256sum results.jsonl`) with the custodian before analysis. Use this separately retained value for `ADJUDICATIONS_PIN`. A changed verdict, swapped evidence, omission or even reformatting changes the digest. Scoring verifies the original bytes in memory and parses that same snapshot. Recomputing the pin from the submitted file at scoring time would defeat this check. It cannot infer whether an external evaluator reported the truth, replay a policy from a digest or prove equal costs. Archive original journals, reset comparisons, checkpoint manifests, resource logs, safety events and adjudicator decisions. Audit the ledger against those records before interpretation. A frozen teacher test is ineligible as a learner trial.

## Interpretation

Within each parent and arm let S be documented successes, U be aborted, errored or absent trials, and N be all scheduled trials. Report S/N, S/(N−U) when defined and (S+U)/N. Average these rates equally across parents, including paired Classic and Pro variants within each goal. Suppress an observed-only aggregate if any contributing parent has no observation. The primary difference is tool minus native. Tool minus duration is secondary. The lower bound subtracts the control's upper rate from the tool's documented rate. The upper bound reverses the missingness assumptions. A zero documented difference with no observations is uninformative.

Report each seed and parent separately. Leave-one-parent-out values and empirical bootstrap percentiles are undefined for one parent. For complete primary arms the scorer enumerates all P^P ordered resamples of P parent effects and reports nearest-rank 2.5% and 97.5% quantiles. With at most five convenience-sampled parents this describes sensitivity only. It cannot establish confidence coverage, independent replication, statistical power or real-world transfer.
