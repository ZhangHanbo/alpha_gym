# Evaluation protocol

The active registry contains exactly two PyBullet tasks:

- `object_centric.causal_dual_franka_v1`
- `long_horizon.causal_dual_flexiv_t08_v1`

Composition remains a dedicated dual-Franka program and dataset workflow.
It does not add placeholder entries to the generic task registry.

## Entry points and policies

`alpha-gym-eval` retains task filtering, policy injection, split selection,
CSV results and JSON reports. `--policy zero` checks the runtime plumbing;
it is not an expert. Scripted policies can be explicitly registered through
`register_scripted_policy`, and `bc:<path>` loads a compatible BC checkpoint.
The old single-arm PickCube expert is removed.

Successful manipulation is validated through `ClosedLoopDualFrankaExpert`,
composition rollouts, and `alpha-gym-flexiv-t08`. Both registered tasks use
the runtime's `native_success` predicate. Missing success inputs raise an
infrastructure error rather than becoming false task results.

## Episode boundaries

Each episode uses a fresh runtime at its requested seed. This respects the
Franka immutable-scene contract and avoids second-episode/test-split reset
errors. `TaskSpec.horizon` is forwarded to the factory and enforced by the
runtime and exposed through the SimBackend facade. Generic data collection reads both arms in explicit
`runtime.robot_names` order.

Seed partitions remain train `[0,1000)` and test `[1000,2000)`. Repeated groups
advance by `--episodes`, not by 1000; requests that cross a split boundary
are rejected before simulation. These are seed partitions only: the current
fixed T08 scene does not randomize object placement with seed. Do not infer
scene generalization from its train/test labels. Composition uses its own
program/scene split definitions and validation protocol.

## Unsupported capabilities

Novel split definitions require explicit registration. Runtime V2 factories
currently do not expose generic domain-randomization handlers; requesting
those perturbations produces an unsupported result. Other backend names
and removed task IDs are rejected rather than mapped to stand-in tasks.

A retained environment and passing smoke tests do not resolve every issue
in historical audits. In particular, T08 planning/generalization limitations
and composition data compatibility/split policies require separate work.
Historical data, reports and videos are not regenerated or relabeled by the
scope cleanup.
