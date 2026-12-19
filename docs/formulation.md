# Data engine measurement contract

This is the current specification for [E0.2](experiments/engine-audit-v2/spec.md) and the E1 software checks. No E1 result has been observed. [Research map](roadmap.md) · [Evidence](experiments/engine-audit-v2/record.md).

## Independence and assignment

The evaluator defines the task set, collection prefix and prior exposure records before production. The [registry](../alpha_gym/data_engine/cases/__init__.py) assigns ordinal, role, seed, environment and parent. The private [cohort](../alpha_gym/data_engine/datasets/cohort.py) retains each assignment digest, exact physical identity and layout. The user of a cohort must retain its digest independently. Ancestors cover the history supplied by the custodian. No local procedure can establish that an external archive was not omitted.

For equal-cardinality centre sets in a common frame, use the bottleneck distance

\[
d(X,Y)=\min_{\pi\in S_n}\max_i\|x_i-y_{\pi(i)}\|_2.
\]

Coordinates are XY in metres. [Geometry](../alpha_gym/data_engine/datasets/geometry.py) uses the centroid separation as a necessary lower bound and a bipartite matching test for ambiguous nearest neighbours. No object may match twice. A cross-role pair at or below 0.02 m restricts the cohort to within-layout feasibility. Sensitivities at 0.01 and 0.05 m are reported. Exact duplicates block assembly. This screen does not see object identity, orientation, appearance or contacts. It compares only within each frame family and object count. Review unmatched strata, visual similarity, coordinate calibration and nominal templates separately. A clean screen does not certify independence.

## Selection and accounting

[Selection reconstruction](../alpha_gym/data_engine/evaluation/selection.py) checks all declared candidates on four screening cases and every surviving candidate on sixteen validation cases. Survival requires a qualified success during screening. Recompute the existing ranking from the journals and verify the winner, failed branches and all resets. A different configuration is a separate condition. Never choose between same-case retries by sorting filenames.

Let N be the number of scheduled production slots and I the number of qualified native successes. Report yield I/N and the reasons for all exclusions. The amortized simulator cost for this batch is (screening steps + validation steps + all production steps) / I, undefined for I = 0. Account for replay separately. Calls, native steps, wall time, inference costs and human minutes have different units. Record them separately before making an equal-cost claim. The current ledger supplies steps, selection calls and provider calls. It does not measure energy or operator labour.

## Temporal and visibility constraints

At tick t the policy receives RGB, measured proprioception, language and completed public feedback. The native action at t leads to the effect and world at t+1. A root invocation owns one decision. Nested calls are implementation detail. Every emitted input references its own camera archive. [Verification](../alpha_gym/data_engine/datasets/verify.py) checks event order and verdicts. [Replay](../alpha_gym/data_engine/evaluation/replay.py) measures physical and visual agreement. The same-runtime check requires exact registered world digests, pixel equality for every camera and an absolute numerical tolerance of 10⁻⁴ for other numeric fields. Any mismatch blocks a paired release. Sensor-fault trials belong to a separate condition.

[Paired bundles](../alpha_gym/data_engine/datasets/bundle.py) contain the same successful source episodes in both views. The action target is the prepared native command. The decision target is tool, version and arguments, with previous root actions and status only. No terminal labels or raw program are included. Feed a learner only its own view, the referenced observations and permitted causal history. A file tree alone cannot enforce temporal isolation against an arbitrary reader. Evaluate the deployed policy in an isolated worker with no teacher files.

## Identifiability and outcome

For a grouping key g, the training lookup count is the sum over groups of the most frequent target count in each group. The engine computes it for instruction alone and for instruction with decision ordinal. Plan handles are omitted from the variation test. A perfect lookup rules out E1 on this release. Variation is necessary but can still be explained by time, other public feedback or nuisance differences. If tool names are fully scripted, limit the hypothesis to argument grounding.

[Paired scoring](../alpha_gym/data_engine/evaluation/paired.py) uses an equal-parent mean of within-parent documented success differences. Group Classic and Pro by shared goal, average all assigned variants, seeds and ordinals within each parent, then weight parents equally. For each arm with S successes and U missing or censored among N scheduled, the bounds are S/N and (S+U)/N. Subtract opposing extremes for a contrast. A complete-case estimate is undefined for parents with no observed trial. The [pilot analysis](experiments/engine-v1/analysis.md) describes all fixed identities and sensitivity outputs. Parent resampling is descriptive at this scale.
