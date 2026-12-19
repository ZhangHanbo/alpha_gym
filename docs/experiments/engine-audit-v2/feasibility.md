# E0.3 · prospective within-layout feasibility check

2026-12-20, after the reset census and pilot replay, before any new search or production outcomes. The census flagged 791 of 792 production versus research pairs at 2 cm. Retire the assumption that ordinal separation tests a novel layout. Keep the original splits immutable and require a separately generated cohort for a shift experiment.

Use the first registered Franka task (0), benchmark RGB, one candidate, search ordinals 4–7 and validation 8–23. Run the existing selection rule once with four local workers. On freeze, audit the lock against the census and collect exactly production ordinals 28–31, once each. Report all four, including failures. Use those that pass strict verification for a **within-layout** paired data smoke test. No outcome-dependent substitution. Replay the first production success and any native failure. If all fail, keep the rejection and skip export. No research-test policy may run.

As a utility check only, if enough successes exist, fit a fixed public-input nearest-neighbour action baseline on the first successful trajectory and evaluate the rest in acquisition order. Compare with the training mean and normalized-time lookup. Use per-trajectory action error, disclose action scale and constant dimensions. This diagnoses whether phase or a constant action explains offline fit. No closed-loop learner claim. Do not use these outcomes to choose E1 checkpoints.

In parallel, test research-only candidate layouts against all 150 historical resets with a 5 cm minimum bottleneck gap. Keep feasibility and separation distinct from an executed novel-layout policy trial. Record failures. Do not edit benchmark assignments.
