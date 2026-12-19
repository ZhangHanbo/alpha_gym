# Data engine research map · 2026-12-20

Can decision-level supervision improve closed-loop manipulation under scene shift at equal acquisition cost? The target is a reproducible robotics result. The ten registered tasks include shared parents and support feasibility studies only. No transfer, hardware or publication claim follows from a passing software test.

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

## Current decision · hold E1

[The original integrity run](experiments/engine-integrity/record.md) found distinct reset hashes. [The full audit](experiments/engine-audit-v2/record.md) found 791 of 792 production–research layout pairs within 2 cm. Both successful production traces exposed one identical root label. The engine blocks these data from the scene-shift pilot. Historical single-view export remains available for exploration.

| Claim | Measured evidence | Next decision |
| --- | --- | --- |
| Q0 · physical reproducibility | [All four production trials](experiments/engine-audit-v2/record.md) replayed, including two failures. [Measurement definitions](formulation.md) | Repeat on another installation, test hidden-state substitution on each adapter and assign an independent archive custodian. |
| Q1 · useful supervision | [Paired boundary control](experiments/engine-audit-v2/boundaries.md) showed different motion arguments with identical applied actions. [Simple predictor](experiments/engine-audit-v2/utility.md) did not beat a future-duration diagnostic. | The [size swap](experiments/engine-audit-v2/intervention.md) isolates a visual argument choice. Start with argument grounding at fixed tool order. Require a matched time-only baseline. A new label design must be frozen before any new learner result. |
| Q2 · recovery | Two production lift failures followed non-largest pickups. [Shifted simulation](experiments/engine-audit-v2/dynamics.md) stopped on missing visual evidence in one of three trials. | Separate visual target selection, grasp retention and late re-grounding. Use randomized disturbances and sham controls on fresh trials. |
| Q3 · transfer | [Research-only scene generator](experiments/engine-audit-v2/shift.md) produces physically separated configurations. Only three new layouts were crossed with three programs. | Register disjoint families, keep exposed development seeds out of confirmation, then run blinded multi-site evaluation after safety review. |

## Revision 2 · plan before implementation

[Execution order and stopping rules](experiments/engine-audit-v2/spec.md) · [ranked issues](todo.md) · [source review](literature/README.md) · [E1 design](experiments/engine-v1/spec.md).

The dataset route needs evidence that an existing public learner can use these data and where it fails. The mechanism route asks whether decision boundaries help *after* holding duration, sensing, scene distribution and costs fixed. Keep these as separate publication decisions. Neither paper can infer a real-robot effect from the simulator. Advance from validity to utility to transfer only when the preceding measurement survives its controls.

| Boundary | Accountable artifact | Independent check |
| --- | --- | --- |
| Task registry → reset | Versioned case, parent, role and reset inventory | Recreate assignments before reading outcomes. Review cross-role geometry and previous releases. |
| Privileged planner → public controller | Freeze, implementation and provider identities, candidate costs | Replay on new resets. Substitute hidden state with public inputs fixed. |
| Controller → recorder → evaluator | Dispatch, confirmation, next observation and native verdict | Reconcile every transition. Compare a second simulator run with the sealed journal. |
| Evaluator → learner | Private scheduled denominator and source mapping, public training views | Verify files against an external digest. Use identical trajectories for labels and actions. |
| Learner → study | Frozen policy identifiers and paired schedule | Count missing trials, group by parent and disclose dependence on individual seeds and families. |
| Study → release | Replication instructions, limitations, permissions, failure catalogue | Require independent rerun and rights review before redistribution. |
