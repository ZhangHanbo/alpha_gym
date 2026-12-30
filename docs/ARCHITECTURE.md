# Architecture

The [Data Engine v2](DATA_ENGINE_V2.md) separates task generation, privileged simulation, public tool decisions, recording and release checks. It runs independently of the dashboard.

An environment owns the native interaction contract. A task supplies semantics. A case specifies one reset. A protocol fixes which cases, interfaces, budgets and metrics constitute a comparable result.

```text
Python · alpha-gym-rollout · dashboard · evaluators
                     │
          catalog → resolve_case → Case v2
                     │
          make_env(case, **runtime)
            ┌────────┴─────────┐
      playground          benchmarks
            └────────┬─────────┘
              native adapters
      PyBullet · MuJoCo · RemoteSim → Isaac
```

## Package boundaries

| Package | Responsibility |
| --- | --- |
| `core` | Action and observation contracts, episode lifecycle, portable case serialization and validation |
| `catalog` | Offline task descriptors, native names, groups, instance domains and digests |
| `playground` | Configurable dual-arm and mobile presets, native reset and control wrappers |
| `benchmarks` | Task definitions, native adapters, fixed case generators and success checks |
| `simulations` | Physics, cameras, controller implementations and simulator-specific host programs |
| `evaluation` | Protocol populations, qualification, policy inputs and reports |
| `remote` | RemoteSim, ownership and lifecycle of isolated managed services |
| `recording` | Portable take reading, data export and optional command-line diagnostics |
| `dashboard` | HTTP API, runtime probes, interactive dispatch, agent ownership, journal and offline playback |
| `assets` | Robot and scene resources with provenance |
| `envs` | Public factory, local extension registration, diagnostic rollouts and compatibility imports |

## Identity and trust

The catalog is local and does not probe GPUs or contact hosts. The Python, web and CLI selectors resolve a case against the same manifest. The web API limits browser options to the fields of the selected task. Operator settings supply interpreter paths, runtime configuration and SSH endpoints. A worker reconstructs the Case v2 record before opening its adapter. The worker checks native asset or remote identity where available. The verified reset is recorded separately from the requested case.

Loading a task locks the case. Manual control starts when the first frame appears. Each recording starts at a displayed step zero. Manual and agent actions share dispatch and cancellation. A failed write of unknown outcome requires a reset. Recovery preserves the confirmed journal prefix. Camera observations and offline playback do not issue action commands.

Official protocol entry points build complete populations. They own time limits and success aggregation. The interactive agent can use privileged simulator information, so its results are excluded. Policy code and runtime configuration are trusted local code. Strict observations restrict what the evaluator passes to a policy and provide no process sandbox.

## Dashboard boundaries

The dashboard serves a fixed snapshot of HTML, CSS and ES modules. The **Simulator** tab uses one catalog selection and one live session. **Recordings** reads saved frames, videos and journals offline. Legacy `#view=live` and `#view=record` URLs resolve to the same selector.

| Module | Responsibility |
| --- | --- |
| `server.py`, `catalog.py`, `runtime.py` | Loopback routes, portable launch parameters and isolated runtime processes |
| `session.py` | One worker lifecycle, status snapshots, versioned frames and idle cleanup |
| `dispatcher.py`, `agent.py` | Command validation, ownership changes, cancellation and serialized writes |
| `worker.py`, `viewer.py` | Native reset, ticks, camera selection, rendered JPEG cache and response metadata |
| `recording.py`, `playback.py` | Active journal, last saved take and offline timeline access |

The [recording API](RECORDING.md#live-api-v2) binds a take to the displayed frame and the current episode, step and control token. A reset request alone cannot start a take or execute an instruction. The legacy Python module names still resolve to the same implementations. `legacy.py` translates older preview and immediate-recording requests at the session boundary. A new client omits both flags.

## Adding an integration

1. Implement the native episode contract in a lazy adapter. Avoid importing optional dependencies in catalog code.
2. Publish a metadata generator, version pins, task descriptors, instance constraints and applicable notices. Test discovery in a core-only installation.
3. Map supported selections to a portable Case and validate them again at reset. Verify actual native instructions and clocks.
4. Add dashboard descriptors, action controls, camera handling and integration tests. Provide launch and asset instructions.
5. Keep configurations in Playground until the scoring population, policy interface, success rules, timeouts and reporting method are reproducible.
