# E0.5 · Counterfactual first pickup

## Prospective design

After the controller failures in [E0.4](boundaries.md), test whether the existing RGB controller changes its first plan *arguments* when the largest cube changes side. This study tests the fixed controller on development resets. It cannot measure a learned policy or the benefit of choosing different tool names.

Freeze seeds 20262000 through 20262015 inclusive, the v2 shoulder-clearance proposal and task `train_atomic_18`. The sixteen seeds span two repetitions of eight mirror patterns. They are dependent development examples. No screening by outcome or replacement. Each seed defines the following triplet.

1. In the base scene, take the original largest cube's colour. Place the two largest sizes on the left and right source cubes of that colour. Bit 3 of the seed puts the largest on the right when set and left otherwise, balancing the correct side within each mirror pattern.
2. Exchange only those two sizes in the target swap. This changes the required pickup side while holding colour, XY, yaw and the instruction fixed.
3. In the sham, start from base and exchange the left and right sizes of the next colour modulo three. The requested pickup remains unchanged. In each condition recompute resting heights and within-colour semantic ranks.

Reset native PyBullet, require positive support, no robot contact, footprint clearance and a stationary clock. Expose the overhead RGB frame and instruction to the unmodified public controller. Intercept its first plan request before IK or actuation. Compare to privately settled centres only after the request. A hit requires a unique match within 10 mm to the largest object and the corresponding source-side arm. Count unavailable or uncertain predictions and errors as misses. Report separately the number of triplets correct in both base and swap, correct on all three, correct arm regardless of target, unchanged selections in the sham and observed failures. A deterministic instruction-and-position-only predictor has the same nonvisual inputs in each pair. It can get at most 16 of 32 base and swap sides correct and zero pairs jointly correct. A sham measures sensitivity to a task-irrelevant change in the rendered scene.

Retain all 48 rows locally. Do not fit, tune or retry on these results. Keep all variants of each seed and each mirror family together in any subsequent split. No assumption of independence, no hypothesis test, and no inference about grasp success.

## Result on this installation

The first pickup and arm were correct in **13 of 16 matched pairs** under both assignments. The same 13 triplets also passed the sham. The controller requested the correct arm for 29 of the 32 base and target-swap scenes. An instruction-only controller at the same decision position cannot switch sides within a pair. The sham preserved the chosen object in all 16 cases, including one consistently wrong choice.

| Measure | Base | Target swap | Sham |
| --- | ---: | ---: | ---: |
| Scheduled | 16 | 16 | 16 |
| Correct target and arm | 15 | 14 | 15 |
| No request or reset error | 0 | 0 | 0 |

All 48 overhead RGB byte arrays had distinct digests. The maximum centre displacement after settling relative to the corresponding base scene was 0.00164 mm or less. All four misses selected the second-largest block on the left while the largest was on the right. These were the target swaps at seeds 20262005 and 20262007 and both base and sham at 20262009. The repeated error is one scene under two conditions. The side asymmetry is exploratory. Mirror the camera and target orientation independently on fresh scenes before attributing it to the controller.

The tested component was a hand-written RGB locator inside `carry`. The interception exposes a parameter choice to the auditor. It adds no root decision to the training data. The result motivates testing a public `plan_motion` argument predictor with explicit decision boundaries, including a fixed-order control. It provides no evidence of learned tool choice, downstream benefit, or successful motion.

## Reproduction

From the repository root with the same Python and PyBullet environment as [the audit](record.md), choose a fresh output path. The runner saves the entire schedule before the first native reset, including the semantic target, and keeps private measurements separate from the one-frame controller function.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m tools.data_gen.audit_franka_grounding "$RUN/intervention"
.venv/bin/python -m pytest -q tests/unit/test_data_engine_{grounding,franka_intervention}.py
```

Plan `1fbe6edc21d00c0b454720e6ae652db28e7031bce7112a0d5cd2057a678b3594`. Report `61e3ef6860af08b8f1be82e98f1ca49d575220afd0e2bb7a70d581bb55a72fc3`. Both identify local canonical JSON records. Reproduction on different hardware remains open.
