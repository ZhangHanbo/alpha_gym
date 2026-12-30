# E0.4 · Does the decision interface contain a learnable choice?

2026-12-20, exploratory follow-up to the fixed four-case release. Both successful production episodes had a single identical decision determined by the same instruction. Keep them unchanged. No previously exposed sample can count as a new independent scene.

Before new collection, fix task 0 and all pilot ordinals 0–3. Collect one diagnostic under each existing program variant, composite carry (0) and explicit locate, plan, execute and check (1). Same RGB contract. Each variant performs its own geometric planning and fresh native reset. Record all eight attempts, including failures. Do not select winners or fit a policy. Do not relabel controller children as agent decisions. Check identical physical resets, initial RGB and requested and native action sequences, success, number of root calls and number of distinct full targets at each decision ordinal. Exclude opaque plan handles from the variation statistic. Identical action sequences with different targets establish an interface effect only. If vision-derived arguments vary but the tool names are scripted, distinguish grounding from tool selection. Retain mismatches in the record.

Separately inspect the existing task 0 search, validation and production records. Associate the first planned pickup with the nearest initial object in XY, require a unique match within 1 cm, and compare with the tallest resting cube under the native largest-object instruction. Distinguish a wrong target from the controller's terminal reason. This is a post hoc diagnostic with privileged measurements, unavailable to the learner. No attempt is removed.

## Results

All eight diagnostic pilot episodes completed. Within each pair, the initial physical digest, first camera archive, requested commands, native commands, applied action receipts and native verdict matched exactly. The four trajectory lengths were 175, 203, 206 and 356. All pilot exposures remain outside production.

| Root call ordinal | Composite program | Explicit program | Distinct explicit targets, excluding handles |
| --- | --- | --- | ---: |
| 0 | carry × 4 | locate × 4 | 1 |
| 1 | — | plan_motion × 4 | 4 |
| 2 | — | execute_trajectory × 4 | 1 |
| 3–5 | — | check_placement, plan_motion, execute_trajectory on one trajectory | 1 at each ordinal |

The composite program exposes four identical targets. The explicit one exposes 15 decisions, and all four first planning arguments differ. A position lookup can still predict every tool name. This is evidence for a possible argument-grounding experiment. It cannot establish adaptive tool selection. Change the primary label claim only in a new study specification. Compare a scripted-order controller with predicted arguments against an identical controller with an instruction-only argument predictor. A selection claim would require cases where different tools are appropriate at the same instruction and history position.

Among the 24 archived task 0 acquisitions, 17 first pickups matched the largest cube, of which 15 succeeded. The other seven pickups were on a different cube and none succeeded. No match was ambiguous under the 1 cm rule. Both production failures had a non-largest first target and a later `grasp_lost` at lift. The two events are distinct. Association does not identify which intervention would have rescued a trial. Search and validation are selected data and these numbers must not be reported as an independent success rate.

## Reproduction

After [the base run](record.md), use the same private directory. All pilot comparisons are diagnostic and separate from the production cohort.

```sh
for variant in 0 1; do
  .venv/bin/python -m alpha_gym.data_engine collect --task 0 --role pilot \
    --profile benchmark_rgb --workers 4 --diagnostic --variant "$variant" \
    --output "$RUN/boundary-$variant"
done
.venv/bin/python -m tools.data_gen.audit_franka_boundaries "$RUN" --output "$RUN/boundaries.json"
```

The [audit](../../../tools/data_gen/audit_franka_boundaries.py) exits nonzero on any missing or unequal comparison. It never opens research rollout outcomes. The pilot-0 occurrence in the previous replay study is a separate exposure and does not contribute an extra pair.
