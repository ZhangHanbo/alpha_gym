# Data engine research map · 2026-12-20

Can decision-level supervision improve closed-loop manipulation under scene shift at equal acquisition cost? The target is a reproducible robotics result. The current ten training parents support feasibility studies only. No transfer, hardware or publication claim follows from a passing software test.

| Question | Competing explanations | Discriminating evidence | Decision |
| --- | --- | --- | --- |
| Q0 Can we trust the denominator? | Physical repetition, selection by retry, incomplete acquisition | Permute roots, insert conflicting attempts, remove shards, collide reset fingerprints across roles | Block headline estimates on unresolved overlap or retries. Keep censored cases visible. |
| Q1 Do tool boundaries help? | Temporal abstraction vs extra annotations or teacher filtering | [E1 paired comparison](experiments/engine-v1/spec.md) on identical trajectories, matched observations and compute | Retain the simpler policy if improvement is uncertain. |
| Q2 Does recovery generalize? | Error correction vs memorized reset | Randomized perturbation after grasp, sham control, recovery-label ablation on same failures | Require improved completion and no increase in contact violations. |
| Q3 What transfers? | Familiar parent, simulator shortcut, or reusable skill | Hold out entire goal families across Classic/Pro, then blinded hardware trials | State scene, family and hardware effects separately. |

## Architecture and order of work

1. Generate expected rows before collection in [cases](../alpha_gym/data_engine/cases/__init__.py). Preserve reset, parent, goal and template identities. Assign splits before tuning. Keep a private ledger spanning releases.
2. Search with privileged planning, freeze weights, public registry, program and simulator configuration. Record proposal failures and total compute. Replay the selected program in a fresh worker with public sensors only. Test isolation by changing private state while holding observations fixed.
3. Record every decision, controller child, timebase, reset and termination. Verify seals, native goal, observation alignment and safety independently. Sample replays across successes and failures. Quarantine mismatches.
4. Publish public views only after overlap and integrity checks. Keep a separate access-controlled mapping to source trials for withdrawal and replication. Report all attempted resets, missingness and exclusions alongside trainable yield.
5. Run E1 only after [validity checks](todo.md). Then test mechanism, family transfer and hardware in that order. Archive exact commands, dependencies, weights, asset licenses, failed seeds, checksums and analysis code. Require a clean-machine rerun before release.

See [literature](literature/README.md) and [operating contract](DATA_ENGINE.md).

## Current decision

[Q0 integrity record](experiments/engine-integrity/record.md) supports continuing the simulator audit. The first three Franka parents have distinct exact reset fingerprints across the audited roles. The release gate is optional for compatibility. Require its digest for E1. No policy selection or transfer claim is justified by these checks.
