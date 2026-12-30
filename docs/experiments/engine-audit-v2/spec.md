# E0.2 · Evidence audit and an executable E1 pilot design

Planned 2026-12-20 on `f72d58f`, before implementation or new rollouts. This specification governs the software audit and simulator feasibility study. [E1 v1](../engine-v1/spec.md) remains an unrun learning experiment. A future confirmatory protocol must use a new cohort.

## Research decision

Would a robot trained on decisions complete more unfamiliar scenes per unit collection cost than one trained on action chunks? Two plausible alternatives are that the teacher retained easier scenes and that a tool merely runs a controller longer. A useful data release must support *both* arms on the same episodes, disclose selection losses and let another group reproduce the comparison. A stronger mechanism claim also needs a matched-duration control and independent physical trials.

## Work order and stop rules

| Stage | Unit, operation and observable | Reject or defer if |
| --- | --- | --- |
| P0 A. Adjudication | One native transition per action. Cross-check the next private verdict, termination and sealed result. Separate test, transfer, stress, diagnostic and frozen collection. Keep all retry paths. | Resealing a contradictory record succeeds, or a transfer fills a missing test slot. |
| P0 B. Split custody | Predeclare tasks before filtering. Freeze every search, validation and research reset and its assignment. Compare new production cases against that inventory and all declared ancestors. Flag similar physical scenes for blinded inspection. | Missing task or reset, changed assignment, duplicate physical layout, missing lineage or unresolved similarity. Exact equality alone cannot establish novelty. |
| P0 C. Paired training data | Select one frozen collection per scheduled production case under a single sensor contract. Track coverage including failures. Bind action and decision views to identical episodes and seal public files. | Pilot, stress or private data cross the boundary, retries select a winner, a case vanishes, or verification accepts altered bytes. |
| P0 D. Independent replay | On local CPU, reset the native Franka adapter independently and replay recorded actions for a small pilot. Compare reset identity, action count, state, terminal flags and success. | Any divergence is quarantined and reported. A passing smoke test covers only those trajectories and runtime. |
| P1 E. Paired analysis | Generate E1 slots before results. Score the three arms at each case and seed, compare tool minus native, keep all missing slots, show parent and seed effects and worst-case bounds. | Duplicate, unscheduled, wrong identity or mismatched resets. Never report a learning effect from synthetic checks. |
| P1 F. Utility and mechanism | Fit a public chunked BC baseline on the audited release, then tool and duration controls on the identical cohort. Hold sensing, initialization, FLOPs, horizon and collection budget fixed. Randomize perturbations with sham trials. | No independent test set, missing dependencies, unreviewed safety margin, or resources insufficient for all arms. Record the stop. |
| P2 G. External validity | Repeat with disjoint goal families and independent operators. Freeze real-robot calibration, force limits, stop rules, failure adjudication and power before assignment. | No trained locked policies, site safety signoff or prospective cohort. No physical actuation in this audit. |

## Bounded checks

- Use repository Python 3.11 and existing CPU PyBullet. Run tests, the 3 Franka task reset inventories, and a small pilot replay. Use a fresh output directory. No hosted training, purchased inference, remote workers or robot actuation. Report every attempted native run including errors. Keep private outputs local.
- Census of Franka initial states for tasks 0–2, ordinals 0–49 if feasible. Compare all movable object XY coordinates without relying on names, using the smallest possible maximum matched distance in metres. Exact identity follows the existing fingerprint. Screen at 0.02 m and report 0.01 and 0.05 m sensitivity. These are engineering screens, not calibrated perceptual thresholds. Review across roles before claiming scene novelty. Different object counts and robot families need separate representations.
- Synthetic counterexamples include an omitted task, conflicting retry, resealed contradiction, missing trial, imbalanced parent variants, changed release file and tampered lock. A hand-computable paired fixture and invariance to input order are required. Re-run the unit suite and opt-in Franka module. Preserve failed commands and limitations in the record.
- Release artifacts need a private owner for the pinned digest, original raw journals, permissions, withdrawal mapping and dependency inventory. Never package the evaluator's ledger with student inputs. Hashes detect drift only relative to a trusted copy.
