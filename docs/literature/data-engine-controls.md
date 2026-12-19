# What makes a robot data engine scientifically useful?

Review on 2026-12-20. The initial question was whether unique reset hashes protect a scene-shift comparison. [The local census](../experiments/engine-audit-v2/record.md) found strong geometric similarity despite exact uniqueness. A second issue is whether root labels contain a decision that a learner must ground visually.

## Publication choices

[IJRR author instructions, Data sets and Data availability](https://journals.sagepub.com/author-instructions/ijr) ask for a concrete demonstration using an existing public method, scientific context and a reusable dataset. Keep a dataset manuscript focused on use, scope, rights, access and documented challenges. A new learning algorithm would need a different article design. A nearest-neighbour smoke test on one evaluation trajectory is too weak for this purpose.

For an example of scientific argument in *Science Robotics*, [Miki et al., 2022, article and experiments](https://leggedrobotics.github.io/rl-perceptiveloco/) connect a privileged training setup, field-available sensors and physical tests under missing or misleading observations. That work concerns locomotion. Here it motivates a manipulation study separating sensor failures, contact failures and policy recovery, with randomized disturbance and sham conditions. It provides no evidence for our engine. The AAAS author-policy pages returned HTTP 403 from this environment. The mechanism, sample-size, geometry and hardware gates here are project decisions. Check current editorial requirements separately before submitting.

## Primary methods and their local tests

| Source and reading scope | Design decision | What would invalidate the inference |
| --- | --- | --- |
| [Liu et al., LIBERO v2, pp. 5–6](https://arxiv.org/pdf/2306.03310v2#page=5), initial state and task suites | A new seed can change a placement without changing the family of spatial relations. Keep assignment, metric geometry, object identity and goal novelty separate. Group variants with a shared parent. | Treating Classic and Pro as two independent goals, or claiming new-layout transfer solely from nonidentical hashes. |
| [Mandlekar et al., MimicGen v1, Appendix R, p. 42](https://arxiv.org/pdf/2310.17596v1#page=42), success-conditioned data and coverage | Measure the original reset population, retain rejections and give the same surviving trajectories to both learners. Compare target and arm frequencies before and after filtering. | A high exported success rate can coexist with blind spots in difficult poses. Binning all nine object positions jointly would be sparse. Measure matched distances and targeted marginals first. |
| [Zhao et al., ACT v1, §VI-A, p. 9](https://arxiv.org/pdf/2304.13705v1#page=9), chunk length and temporal ensembling | Hold the feedback schedule constant when testing abstraction. Train the duration control only on training durations. Add instruction, decision-position and oracle-phase diagnostics. | Predictable timing can explain low offline error. A duration oracle uses the future and must stay outside the policy. |
| [Agarwal et al., v4, §4.1 and Fig. 6, pp. 5–6](https://arxiv.org/pdf/2108.13264v4#page=5), protocol effects and small-sample uncertainty | Freeze assessment before scoring. The paired pilot enumerates parent resamples and reports the sensitivity to each parent and seed. | Their task-stratified experiments cannot calibrate our small parent population. Do not claim nominal coverage from a convenience sample, even if its empirical percentiles exclude zero. |

The public arm may receive camera data, proprioception, the instruction and completed public feedback. Reset assignments, geometry, masks used for evaluation, contacts, native success and planner witnesses belong to the evaluator. The central ablation changes **where the program must choose**. [The matched pilot](../experiments/engine-audit-v2/boundaries.md) compares commands and outcomes before interpreting any differences as a supervision effect.

## Reproduction of the reading

The four versioned PDFs were read as extracted text. Local cache for this run is `.git/engine-review/<arXiv-id>.pdf`, outside the repository history. Retrieve by version above and compare SHA-256. The journal pages and project website were inspected online. No public article PDF is redistributed.

| arXiv version | SHA-256 |
| --- | --- |
| 2306.03310v2 | `ff7d943e2eb37760df684f3ae2931a5a35ef8ea465bd387e62afe49507b8e414` |
| 2310.17596v1 | `7345661fb8e8581981e272e1e043561cbfdaf3f8403d2cb5e28f70797c9bbb16` |
| 2304.13705v1 | `2e2fe25860f5f9cee9e655a2714e9f2264a7a5078bcd267c16d3f39af461345a` |
| 2108.13264v4 | `a6a5abb49e58a9e4a0be8556c8351ce8c3b52e70216bffc9fa80eac0823ec5ed` |
