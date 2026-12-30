# Data Engine v2.1 · Paired decision audit

Compare fixed and conditional public programs on matched layouts of the same two instructions. Keep the pilot, development and evaluation partitions separate. See [results and limits](DATA_ENGINE_RESULTS.md) for the historical comparison and [the RUA workflow](DATA_ENGINE_RUA.md) for training collection.

## Reproduce or inspect

Install the [engine and simulator runtimes](DATA_ENGINE_V2.md). The [paired runbook](DATA_ENGINE_PAIRED_SCENES.md) defines `RUN`, `PY` and `CLASSIC`, generates and qualifies the full manifest, then runs discovery, development, freeze and one independent evaluation per arm. Use a fresh directory for each run. Keep private teacher journals and host evidence off the public mount.

The public entry points are `DataEngine.generate_pairs()`, `DataEngine.compare_programs(manifest, environment, output=run, stage="develop", workers=n)` and `DataEngine.audit_decisions(run, workers=n)`. Use the corresponding simulator interpreter for each execution job. A private teacher run is always separate from public collection. To add the development diagnostics and audit a complete run:

```sh
"$PY" -m alpha_gym.data_engine.execution.pair_recovery "$RUN" --environment dual_franka
"$CLASSIC" -m alpha_gym.data_engine.execution.pair_recovery "$RUN"
"$CLASSIC" -m alpha_gym.data_engine.execution.continuation "$RUN"
"$PY" -m alpha_gym.data_engine.execution.rgb_diagnostics "$RUN" dual_franka
"$CLASSIC" -m alpha_gym.data_engine.execution.rgb_diagnostics "$RUN" libero_classic
"$PY" -m alpha_gym.data_engine.datasets.paired_diagnostics "$RUN" --output "$RUN/research"
"$PY" -m alpha_gym.data_engine audit-decisions "$RUN" --workers 4
"$PY" -m alpha_gym.data_engine.evaluation.teacher_pairs "$RUN" dual_franka
"$PY" -m alpha_gym.data_engine.evaluation.teacher_pairs "$RUN" libero_classic
"$PY" -m alpha_gym.simulations.pybullet.controller_probes
```

To export a qualified arm, use the teacher directory for the current run. Each export requires an unused output directory. Apply the [deduplication procedure](DATA_ENGINE_CONTROLLERS.md) before mixing arms.

```sh
ENV_ID=dual_franka
ARM=C
BASE="$RUN/$ENV_ID"
TEACHERS="$BASE/teachers"
for VIEW in agent_tool_call controller_segment
do
    "$PY" -m alpha_gym.data_engine export "$BASE/production/$ARM" \
        --view "$VIEW" --profile robot_rgbd --publish --teachers "$TEACHERS" \
        --evidence "$BASE/search/$ARM" --evidence "$BASE/validation/$ARM" \
        --output "$RUN/exports/$ENV_ID/$ARM/$VIEW" || break
done
```

For offline playback, run `alpha-gym-dashboard --port 8721 --data-root "$RUN"` and open [Data Engine](http://127.0.0.1:8721/#view=data-engine). Select an episode, compare its other initial state, switch between decision and controller timelines, and inspect the failure or recovery at its native step. The filtered list and its metrics share a scope. Enable **Private diagnostics** to see the separate experiment score for the complete registered group. The viewer uses recorded frames only. No private teacher run is a public playback or a student example.
