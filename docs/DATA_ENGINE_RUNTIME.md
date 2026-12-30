# Episode runtime and verified interventions

The simulation runtime owns one writer and one physical episode. The [Data Engine](DATA_ENGINE.md) uses it to record training trials and to try an alternative decision in a new simulator. The public worker receives projected observations and tool receipts. Only the host can reset, inspect private state or branch.

## Run a local episode

Install the simulator for the case. The examples use `python -m pip install -e '.[engine,pybullet]'` from the repository root. Run examples using spawned workers from an importable Python file with a main guard.

```python
import numpy as np

from alpha_gym import resolve_case
from alpha_gym.simulations.runtime import EpisodeRuntime

case = resolve_case("dual_franka", task="composition/train_atomic_18", instance=0)
with EpisodeRuntime.open(case) as episode:
    observation, info = episode.reset()
    q = observation["proprioception"]
    hold = np.r_[q[:8], 20.0, q[8:], 20.0]
    observation, reward, terminated, truncated, info = episode.step(hold)
    checkpoint = episode.checkpoint()
    with episode.fork(checkpoint) as branch:
        print(branch.lineage)
        branch.step(hold)
        assert branch.tick == episode.tick + 1
```

`EpisodeRuntime(env)` borrows an existing environment. Pass `owns_env=True` to close it with the runtime. A custom `factory(case)` must construct an equivalent fresh environment for forks and rebuilds. The wrapper uses the existing action contract. `observe()` copies the latest raw observation without advancing physics. Raw observations and `episode.env` are host interfaces. Use `PublicSession` for public producer code.

The runtime prohibits writes from a different thread, steps after a terminal transition and further actions after an uncertain dispatch. Discard unknown outcomes, preserve the last confirmed prefix and reset before continuing. Never resubmit an action whose effect is unknown. Each reset changes the episode identity and invalidates older checkpoints.

## What a recovery grade means

A grade describes **one checked prefix and its probe actions**. It carries no guarantee for untested branches.

| Grade | Evidence required | Current scope |
|---|---|---|
| A | Independently replay the confirmed prefix, restore a snapshot in a separate environment, and match both state and subsequent probe responses | Native Dual Franka PyBullet and LIBERO-Pro MuJoCo where checks pass |
| B | Independently reset and replay the prefix twice, matching state and probe responses. Return another fresh replay at the fork point | LIBERO Classic, local tasks with decorators, other local backends with sufficient physical evidence, and snapshot fallbacks |
| C | Reset only. No verified branch is returned | Initial grade, unusable checkpoints, remote Isaac workers and unsupported backends |

The snapshot path restores engine state and relevant Python controller and task state. Exact evidence includes the observation, solver and robot state exposed by the backend, velocities, contacts, measured clocks, controller response and task outcomes. A small numerical discrepancy may invalidate a branch. If a snapshot fails equivalence checks, replay must pass independently before B is granted. A replay failure raises an exception. Solver state and hidden randomness that a simulator does not expose cannot be certified exhaustively.

By default the probes repeat the last confirmed command twice or use a robot-specific starting command at step zero. Pass a nonempty list of legal actions as `probes=` for another test. Probes run in disposable environments. Neither their actions nor their states enter the parent or child recording. A terminal or stale checkpoint cannot be forked. Checkpoints are in-memory artifacts scoped to the owning episode. To revisit an older recording, use a verified intervention.

## Vary training scenes

```python
from alpha_gym.simulations.randomization import SceneRecipe
from alpha_gym.simulations.runtime import EpisodeRuntime

reference = SceneRecipe(seed=11, friction=0.10, rgb_noise=2, brightness=0.05)
for recipe in (reference, reference.vary("sensor", 19)):
    with EpisodeRuntime.open(case, recipe=recipe) as episode:
        image_set, info = episode.reset()
        print(info["variation"], episode.reset_digest)
```

Each axis has its own seeded stream. The example changes the sensor stream while keeping the other streams fixed. `reset_digest` includes the recipe and observation, so compare the physical audit separately for a paired experiment. The host records the recipe and measured physics overrides in the private runtime journal.

| Axis | Implemented variation |
|---|---|
| Layout | `layout=True` chooses a seeded local reset. Use a manifest replica or kitchen for fixed Franka composition and RoboCasa layouts. |
| Appearance | `brightness` bounds multiplicative RGB gain. |
| Sensor | `rgb_noise` sets Gaussian standard deviation in 8-bit image units per camera and control tick. |
| Physics | `friction` bounds the fractional scaling of Dual Franka object friction. |
| Control | `control_gain` scales the six normalized LIBERO motion channels, with clipping. The gripper is unchanged. |
| Semantic | `instructions` supplies preapproved instruction variants. Their semantic equivalence must be checked separately. |

Recipes are for local diagnostic training runs. The runtime rejects protocol cases, saved LIBERO states, remote cases and protected layouts. The collection host rejects variants for locked or held-out trials. Other randomizations, including camera extrinsics, mass, latency and scene topology, need explicit backend support.

## Warm leases and process isolation

`SimulatorPool(max_size=1)` is a context manager with `warm(cases)` and `acquire(case, recipe=...)`. Reset each acquired episode before interacting. The process-local cache key covers the case, runtime bindings and recipe. A cached worker must reproduce its reset fingerprint. Mismatch triggers a fresh construction and another check. A second mismatch aborts the episode. Exceptions and uncertain states invalidate the lease. A full pool never takes an active slot from another writer.

`ParallelSimulators(workers=2, slots_per_worker=1)` provides `map(callback, cases)`. Each worker owns its local pool. The callback receives `(episode, raw_observation, info)` after reset and must return serializable data. Use importable callback functions. Remote resources remain under the [managed worker](REMOTE_WORKERS.md) lifecycle. This local pool cannot take an existing remote session.

## Try a different decision

This complete example builds a small source trace and starts an independent trial immediately before decision 1. It exercises the API without claiming task success. Use new output directories for every run.

```python
from pathlib import Path

from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.execution.host import attempt
from alpha_gym.data_engine.intervention import intervene

def source_policy(session):
    session.act([{"tool": "observe", "arguments": {}}])
    session.act([{"tool": "get_robot_state", "arguments": {}}])
    session.finish()

def alternative(session):
    assert len(session.history()) == 1
    session.act([{"tool": "reobserve", "arguments": {}}])
    session.finish()

if __name__ == "__main__":
    parent = Path("runs/runtime-source")
    child = Path("runs/runtime-branch")
    attempt(example(0, 0), parent, phase="diagnostic", profile="benchmark_rgb",
            producer_fn=source_policy)
    verify(parent)
    intervene(parent, 1, child, alternative, max_steps=20, max_decisions=3)
    assert verify(child)["phase"] == "branch"
```

`decision` is zero-based. Multiple decisions may share one physical step. Only completed calls from earlier decisions are inherited. The continuation's `history()` returns prior public root action and receipt pairs. The `get_history` tool, when available, includes completed internal calls in receipt order. A new public worker starts with fresh tool instances. Recompute transient plans and model caches as needed. A previous process's motion-plan handle is not transferable. Supply the original pinned model configuration through `models=` if needed. Producer functions must be trusted and picklable. The spawned process separates simulator capabilities but does not provide an operating-system sandbox.

1. The host verifies the sealed source, case, tool registry, reset identity and split. Only local training pilot, search or validation records with v2 decisions can be used. Stress, remote, held-out, nested, unsealed and uncertain traces are ineligible.
2. Replay the confirmed native actions up to the **pre-decision** tick. Check each measured physical state, control response, instruction, proprioception and RGB image. For RGB-D also check the recorded depth and calibration at tool boundaries. Extra RGB-only diagnostics stay private.
3. Fork and probe the restored state. Recheck the actual child observation and physical state. Start a separate public worker with the remaining control budget, optionally reduced by `max_steps`. The decision limit defaults to 32.
4. Record only the continuation. Its local control step zero corresponds to the parent's fork step. The absolute physics clock continues. `private/branch.json` links the parent digest, episode, decision, state, confirmed prefix, history, budgets and recovery grade. An unsuccessful restore yields no sealed demonstration.

A branch has `qualified=false` and no release lock. It cannot be published as a continuous demonstration. Branches with different public histories, physical states, toolsets or budgets cannot form a matched comparison.

## Recovery metrics and derived actions

`measure(paths)` reports `recovery` once per verified agent episode with an explicit failed public decision before the first successful native goal. Internal skill failures, uncertain receipts, interrupted dispatches and unavailable runtime starts do not create opportunities. A repair needs a separate corrective decision with measured robot displacement greater than `1e-4` in a position channel (metres or radians), the first native goal transition during that response, and a successful final outcome. This conservative rule misses multi-decision repairs and pure base rotations without measured joint or positional change. An episode with no eligible failure contributes no trial. `branch_reproduction` covers successfully sealed and verified branches among recorded branch attempts. Counts include interrupted attempts in that denominator.

`derive_trajectory(case, actions)` losslessly groups consecutive identical native commands. It computes measured end-effector poses and gripper widths at segment boundaries, then checks a fresh physical replay at every tick. Segment stops are exclusive. Derived end poses describe measured results. They do not represent original decisions or replace source actions. A mismatch prevents emission of a verified derivation.

## Reproduce the smoke tests

```sh
python -m pytest -q tests/unit/test_episode_lifecycle.py tests/unit/test_engine_metrics.py
python -m pytest -q tests/integration/test_episode_runtime.py tests/integration/test_intervention.py
```

In the corresponding [LIBERO interpreter](LIBERO.md), set `ALPHA_GYM_TEST_LIBERO_CLASSIC=1` or `ALPHA_GYM_TEST_LIBERO_PRO=1` and select the matching tests with `-k classic` or `-k pro`. The Classic and Pro checks use independent seeded training instances. Smoke tests establish a local response for the exercised prefixes only.
