# Data engine priorities

Ordered by risk to inference, then cost to resolve. Priority is independent of observed policy performance.

| ID | Risk and evidence at f3fe77f | Acceptance test | Cost |
| --- | --- | --- | --- |
| P0.1 | report() selects trials[0]. Renaming a retry directory can reverse a result. | Invariant case counts, explicit ambiguity, all raw outcomes preserved. | CPU |
| P0.2 | export() skips held-out rows before comparing fingerprints and writes samples before late validation errors. | Reject supplied cross-role collisions in either order, leave no partial release, preserve existing destinations. | CPU |
| P0.3 | Roots can omit held-out data. A clean local intersection cannot certify independence. | Pin a complete private split inventory and release ancestry. Test missing roots and near-duplicate geometry with blinded manual review. | Simulator resets |
| P0.4 | A valid demonstration seal alone cannot prove sensor isolation or physical fidelity. | Audit worker access, randomize hidden state, replay sampled traces per adapter, publish discrepancy rates and tolerances. | Native workers |
| P1.1 | Demonstration yield may have no downstream benefit. | Run E1 with locked learner and acquisition budgets. Publish all paired outcomes. | Training |
| P1.2 | Recovery may exploit scripted disturbance timing. | Randomize timing and direction on unseen layouts, include sham trials and independent safety adjudication. | Training + trials |
| P2 | Parent reuse and simulator-specific contacts limit external validity. | Freeze unseen families and hardware protocol, calibrate sensing, predefine abort limits and human overrides, report all interventions. | Robot time |

## 2026-12-20 disposition

P0.1 and P0.2 have regression coverage in [test_data_engine.py](../tests/unit/test_data_engine.py). P0.3 now has an opt-in exact fingerprint gate and [Franka reset evidence](experiments/engine-integrity/record.md). Near-duplicate review, release ancestry and independent inventory custody remain open. P0.4 now checks causal call ordering and frozen evidence offline. The existing hidden-substitution test covers one synthetic LIBERO RGB path. Extend it to native adapters and independent replay before E1.
