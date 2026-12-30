# E0.3 public action prediction check

[Fixed protocol](feasibility.md) · [Implementation](../../../alpha_gym/data_engine/evaluation/utility.py)

The evaluator verifies a public bundle against a separately pinned digest. Feed it successful trajectories in acquisition order. The first trains all three predictors and each later trajectory is an independent reporting row. The check requires a common instruction, action contract and proprioception schema. It never fits on test rows.

- **Nearest** uses the current public proprioceptive vector only. Flatten dictionary fields in sorted order. Subtract training minima, divide by training ranges, omit training-constant inputs and use Euclidean one-nearest-neighbour lookup. The earliest training tick wins a tie, including when all inputs are constant. No RGB, elapsed time, future frame or private state enters this predictor.
- **Mean** repeats the training trajectory's mean native action.
- **Oracle time** maps the first and last test ticks to the first and last training ticks with linear spacing, rounding to the nearest integer with ties to even. A one-tick query selects the first training tick. This control observes the final test length. It diagnoses a phase shortcut and is unavailable during online control.

For each trajectory, average absolute errors over ticks separately for each action dimension. In the [Franka contract](../../FRANKA_BENCHMARK.md), zero-based dimensions 0–6 and 9–15 are joint positions in radians, 7 and 16 are widths in metres, and 8 and 17 are forces in newtons. Preserve errors on constant dimensions. For a dimensionless summary divide each varying dimension's MAE by its training range and average equally. Return null when all are constant. Near-constant dimensions can dominate this statistic. Inspect the training minima, maxima and raw errors.

A good fit can follow from slow joint changes, scripted timing or selection of successful traces. This check measures neither visual grounding nor recovery, closed-loop utility, scene transfer or a benefit from decision supervision.
