# Record and play back a simulation

For playback alone, run `python3 -m tools.replay_server` from the repository root. To capture a new PyBullet take, start the dashboard with the PyBullet extra.

```bash
uv sync --locked --extra pybullet
.venv/bin/python -m tools.replay_server
```

Open [the local dashboard](http://127.0.0.1:8000/). See [runtime setup](ENVIRONMENTS.md#live-control-dashboard) for independent LIBERO-Pro and RoboCasa365 interpreters, RemoteSim endpoints and the optional MobilePush archive. The [support table](../README.md) lists which presets accept instructions. The six older simulations are available in **Live control**.

## Capture a take

1. Open **Record a take**, select a case and choose **View the task**. Drag to pan and scroll to zoom. **Retry camera** keeps the same scene. **Edit setup** returns to the selectors. A preview or camera change contributes zero motion ticks.
2. Once the frame appears, choose **Start recording** for manual control or **Run instruction** to include an agent request. Both preserve the displayed scene and frame at step zero. Use the camera for keyboard focus. Unedited native fields follow the measured hold. Edited values retain their source step. Use **Fill hold action** to discard edits before **Apply one step**.
3. For an agent run, check the measured error at each required waypoint. An intermediate `pass_through` point shapes a path, and a following explicit hold extends settling time. An infeasible trajectory can be rejected before motion. A missed required target stops execution. Tracking, the agent's answer and native task success are separate results.
4. **Pause** interrupts at a tick boundary. **Take over** allows manual input. **Resume goal** continues the remaining resolved targets using the latest measured state. If interrupted before the model supplied a trajectory, resuming can request a plan. **Send correction** requests a fresh plan. Manual and agent steps share the same timeline.
5. **Save take** closes the recording and blocks further movement in that workspace. Reset, Stop and native episode end also finalize it. Run MobilePush's optional diagnostic after saving, since the diagnostic can advance physics.

The default planner uses the host's signed-in Codex CLI with `gpt-6.1-terra` at `xhigh` effort. Configure it with `--codex`, `--agent-model` and `--agent-effort`. It may see privileged simulation geometry. Use [strict policy evaluation](BATCH_EVALUATION.md) for policy comparisons.

## Play a recording

In **Recordings**, select a saved take to start playback. Use **Pause** or **Play** and drag the slider to a step. With multiple cameras, **As recorded** follows the original camera switches. Choose a camera to stay on that view. If the nearest earlier image is shown, the player labels its actual step.

**Open take** in the recording workspace opens the saved first frame, ready to play. **Videos** lists standalone MP4s under `outputs/`. Use **Choose folder** to browse elsewhere or **Open MP4** for a single file. Playback reads saved media and needs no running simulator.

## Work with a take from the command line

Takes live under `outputs/interactive/<id>/`. To get a ZIP for the optional CLI tools, list the take IDs while the dashboard is running, then substitute a saved ID in the second command.

```bash
curl -fsS http://127.0.0.1:8000/api/recordings/takes
curl -fsS "http://127.0.0.1:8000/api/recordings/takes/<id>/bundle.zip" -o take.zip
```

The bundle includes the manifest, journals and recorded frames. If present, `case.jsonl` contains a portable case request for [batch evaluation](BATCH_EVALUATION.md). Review the logs and images before sharing a bundle.

### Verify native commands

Run `alpha-gym-verify` or `python -m alpha_gym.recording.verify` in the matching simulator environment. This command resets the recorded case and runs the confirmed actions. For RemoteSim, supply a separate matching worker.

```bash
alpha-gym-verify take.zip --output report.json
alpha-gym-verify remote-take.zip --runtime-options '{"endpoint":"127.0.0.1:50051"}'
```

Exit codes are 0 for a match, 1 for a divergence and 2 for an invalid input or runtime error. The default absolute numeric tolerance is `0.0001`. The report covers recorded identity, native contract, measured state, outcomes, controller-applied values and task state. Check `checks` for unavailable or partial coverage. A partial take verifies only its confirmed prefix. Verification does not authenticate files, compare rendered pixels, or establish task success.

### Export training data

Use `alpha-gym-export` or `python -m alpha_gym.recording.export` to convert a bundle offline. A training episode needs at least one confirmed step and a consistent action layout. Keep the original ZIP for historical Franka transfers that mix joint and Cartesian commands.

```bash
alpha-gym-export take.zip episode.npz
alpha-gym-export take.zip dataset --dataset --camera task_topdown
alpha-gym-export interrupted.zip prefix.npz --allow-partial
```

Choose a camera present in the take. Each row pairs the **before** state with the requested action and its **after** outcome. Row 0 therefore uses the preview for action 1. Read NPZ with `numpy.load(path, allow_pickle=False)`. The JSON `metadata` string includes `stateFields`, `actionSpec`, `identity`, `partial` and `timeBasis`. Time comes from simulation time, control period or request wall time, in that order. The exported `qpos` contains flattened native proprioception and can include more than joint positions.

- `step`, `source`, `run_id`, `instruction`, `requested_at` and `confirmed_at` preserve the command history.
- `applied_available`, `applied_json` and `outcome_json` preserve optional controller receipts and native results. Consistent complete traces also expose `applied_action` and, where available, `motor_command`.
- Each camera has `.available`, `.timestamp` and `.path` arrays. With `--camera`, missing pre-action images are zero-filled. Use the validity mask to exclude those rows. Extra camera views and the final post-action frame remain in the ZIP.
- Unconfirmed and rejected attempts stay in the journal. Only contiguous confirmed transitions enter an episode. A confirmed tick can still have a failed native outcome. Inspect the result before training.

## Diagnose connection and camera problems

Compare the confirmed step with the displayed camera step. A late JPEG can lag a healthy simulation. The dashboard reports the age of the latest frame and the worker's latest elapsed milliseconds from tick dispatch to state or JPEG. Those timings exclude browser delivery. Check the worker's configured case, reuse mode and lease before starting a remote task.

Use **Recheck worker** to retry the [managed SSH forward](ENVIRONMENTS.md#autolife-over-ssh) and read the worker configuration. MobilePush automatically uses the connected layout when there is no local archive. The dashboard obtains the archive SHA-256 automatically. After an ambiguous write the session retains its confirmed prefix and records the uncertain attempt. **Reconnect worker** starts a fresh episode and never resends the uncertain action. Restart a dedicated or faulted host as needed. Allow release to finish before another launch.

## Live API v2

The server snapshots web assets at startup. Restart the server and reload older tabs together. Check `GET /api/dashboard` for `apiVersion` and the build ID.

- Shared sessions return `controlToken` and `step`. For `POST /api/live/sessions/{id}/command`, include the latest token for motion, reset, agent actions, save, direct record start and evaluation. Both `move` and `native` also require `expectedStep` equal to the displayed step. A stale request returns HTTP 409. Refresh status and review the state before sending a new command.
- Camera operations leave motion ownership unchanged. `record_begin` needs the displayed preview's `frameVersion` and accepts an optional `instruction`. The worker confirms the initial image before the agent starts.
- `GET /api/live/session` returns the session, HTTP 200 with `{"releasing":true}` while a remote session drains, or HTTP 204 when idle.
- `GET /api/recordings/takes` lists takes. `GET /api/recordings/takes/{id}` returns the camera timeline for playback.

## Validation on 14 December 2026

The following checks used macOS arm64. Each simulator round trip started from a preview, sent three native commands, saved the take, then used separate tools to replay the confirmed commands and load a training episode. A passing round trip checks the available fields for that case. Task discovery counts and short round trips carry no claim of task solvability.

| Runtime | Cases exercised | Result |
|---|---|---|
| Native PyBullet | Franka free play, right-to-left block transfer, composition `train_pair_00` replica 1, Flexiv free play and T08 | All five round trips passed. All eight separate closed-loop Franka expert tests passed, including both air handovers. |
| Native LIBERO-Pro | `libero_goal_swap/0`, saved instance 0 and seeded reset 0 | Both round trips and the native action, reset and overhead tests passed. |
| Native RoboCasa365 | `OpenDrawer` on the pretrain split, seed 0 | Round trip and a separate signed base-motion check passed. |
| Native ManiSkill replay | Legacy simulator controls, camera, reset and stopping tests | The replay suite passed in the dedicated runtime. |
| RemoteSim protocol fixtures | Autolife free play and MobilePush on a reused worker, BEHAVIOR-1K client and lifecycle checks | Local protocol tests passed. Live Isaac episodes remain unverified. |
| Chromium and local dashboard | Native recording, stale-tab handling, camera playback and MP4 selection | Browser tests passed with a native PyBullet take and a multi-camera fixture. A separate smoke test played an MP4 from the file list and the local picker. |

The recorded wrist fixture checks RGB and depth independently. On Apple Silicon, two builds of PyBullet 3.2.7 with Clang floating-point contraction enabled or disabled produced distinct rasterization results. An independent view-matrix probe selects the exact expected reference for the build. Separate controlled depth samples exercise masking even if a native frame has no invalid depth values.
