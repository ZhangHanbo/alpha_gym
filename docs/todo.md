# Data engine priorities

Ordered by risk to inference, then cost to resolve. [Current measurements](experiments/engine-audit-v2/record.md) supersede the earlier queue below.

## Active decisions · 2026-12-20

| Priority | Evidence and competing explanations | Next discriminating check and exit condition |
| --- | --- | --- |
| **P0 · scene assignment** | 150 exact fingerprints hide 7,638 close cross-role pairs. Position jitter or semantic changes may explain apparent variation. | Assign fresh geometric families, cross them with goals and audit objects, viewpoints and held-out templates. Review every flagged family without outcomes. Keep current ordinals for within-layout diagnostics. No E1 until independently inventoried. |
| **P0 · decision support** | Two identical carry labels. In four pilot pairs only planning arguments varied at a shared decision ordinal. A fixed RGB controller chose correctly under both size assignments in [13 of 16 pairs](experiments/engine-audit-v2/intervention.md). | Compare a visual argument predictor with a language-and-position baseline, a fixed-order controller and duration-matched actions. Freeze a new population before fitting. Require a genuine choice at matched observation histories for any tool-selection claim. |
| **P0 · custody and isolation** | All 1,527 production camera frames replayed on one CPU installation. Common simulator bugs, unlisted ancestors or file access remain possible. | An independent evaluator pins inventories, policies, cost logs and adjudications. Repeat on a clean host. Substitute hidden state under fixed public observations per adapter and record any access. |
| **P1 · failure mechanism** | Seven of nine unsuccessful acquisitions began with a non-largest target. Two correct-target trials also failed. | Freeze public visual diagnostics at every re-grounding. In a separate development study vary target localization and grasp execution independently. Keep all failures and compare with sham intervention. |
| **P1 · learner utility** | 1-NN normalized action error 0.234 versus mean 0.257 and oracle phase 0.119 on one trajectory. | Run established public chunked BC under equal collection and compute budgets, the three-arm [E1 scorer](experiments/engine-v1/analysis.md) and new disjoint evaluation only after P0. Report latency, failures, uncertainty and observed-only sensitivity. |
| **P2 · external validity** | No physical robot evidence, independent operator, population power estimate or redistribution audit. | Review asset and model rights, publish recovery instructions, freeze hardware stop criteria and safety margins with operators, power a disjoint confirmatory cohort and arrange independent replication. |

**Implemented and tested locally.** Separate phases and locks, contradictory native verdict rejection, ordinal and camera alignment, ancestry checks, raw search reconstruction, paired production export, full native RGB replay, instruction shortcut diagnostics and externally pinned comparison scoring. [Operating instructions](DATA_ENGINE.md) and [measurement contract](formulation.md) define the scope.

## Historical queue

| ID | Risk and evidence at f3fe77f | Acceptance test | Cost |
| --- | --- | --- | --- |
| P0.1 | report() selects trials[0]. Renaming a retry directory can reverse a result. | Invariant case counts, explicit ambiguity, all raw outcomes preserved. | CPU |
| P0.2 | export() skips held-out rows before comparing fingerprints and writes samples before late validation errors. | Reject supplied cross-role collisions in either order, leave no partial release, preserve existing destinations. | CPU |
| P0.3 | Roots can omit held-out data. A clean local intersection cannot certify independence. | Pin a complete private split inventory and release ancestry. Test missing roots and near-duplicate geometry with blinded manual review. | Simulator resets |
| P0.4 | A valid demonstration seal alone cannot prove sensor isolation or physical fidelity. | Audit worker access, randomize hidden state, replay sampled traces per adapter, publish discrepancy rates and tolerances. | Native workers |
| P1.1 | Demonstration yield may have no downstream benefit. | Run E1 with locked learner and acquisition budgets. Publish all paired outcomes. | Training |
| P1.2 | Recovery may exploit scripted disturbance timing. | Randomize timing and direction on unseen layouts, include sham trials and independent safety adjudication. | Training + trials |
| P2 | Parent reuse and simulator-specific contacts limit external validity. | Freeze unseen families and hardware protocol, calibrate sensing, predefine abort limits and human overrides, report all interventions. | Robot time |

## Earlier disposition at f72d58f

P0.1 and P0.2 have regression coverage in [test_data_engine.py](../tests/unit/test_data_engine.py). P0.3 now has an opt-in exact fingerprint gate and [Franka reset evidence](experiments/engine-integrity/record.md). Near-duplicate review, release ancestry and independent inventory custody remain open. P0.4 now checks causal call ordering and frozen evidence offline. The existing hidden-substitution test covers one synthetic LIBERO RGB path. Extend it to native adapters and independent replay before E1.

## Revision 2 queue at f72d58f

The order follows the cost of an invalid conclusion. [E0.2](experiments/engine-audit-v2/spec.md) fixes the checks in advance.

1. **P0 A** · A resealed world verdict can disagree with an effect. A transfer on a research case can enter its ordinary test report. Reproduce both on CPU and require separate adjudication.
2. **P0 B–C** · A missing task can disappear before checking the inventory. An empty view can look like a usable dataset. Freeze the requested population independently, count selection losses, check release ancestry and bind paired views to the same approved cohort. Compare native reset geometry before claiming diversity.
3. **P0 D** · A seal cannot demonstrate dynamics. Replay in a fresh environment and record the first discrepancy. Then replicate across adapters and sites.
4. **P1 E–F** · A pooled rate can overweight variants of one goal. Test a locked, balanced comparison with missing data and retries before spending training resources. Escalate only after utility and matched controls are measured.
5. **P2 G** · Unseen families, robot safety, licensing and external replication remain prerequisites for broad claims. An underpowered null or a failed reproduction must survive in the evidence log.
