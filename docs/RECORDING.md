# Record and play back a simulation

For playback alone, run `python3 -m tools.replay_server` from the repository root. To capture a new PyBullet take, start the dashboard with the PyBullet extra.

```bash
uv sync --locked --extra pybullet
.venv/bin/alpha-gym-dashboard
```

Open [the local dashboard](http://127.0.0.1:8000/). See [runtime setup](ENVIRONMENTS.md#live-control-dashboard) for independent LIBERO Classic, LIBERO-Pro and RoboCasa365 interpreters, RemoteSim endpoints and the optional MobilePush archive. Qualified Franka and Autolife presets offer instructions. Other shared cases support manual recording. The six older simulation profiles offer manual controls only.

The dashboard, bundle verifier and episode exporter match each intent to a receipt at the same contiguous step number. A rejected request leaves the step available. A blocked action with a native result is a confirmed tick. An uncertain or unfinished request ends a partial recording. It appears on the diagnostic timeline but cannot be replayed or exported as a measured action.

## Capture a take

1. In **Simulator**, choose **Playground** or **Benchmark**, select a task and configure its instance. You can draft a supported agent instruction now. Select **Load task** once. **Stop** releases the session and returns to the selectors.
2. After the first frame appears, drag to pan or scroll to zoom. **Retry camera** requests a new image of the same scene. Camera gestures and selections do not advance the episode. Click the camera for keyboard focus, or expand **Native action** and choose **Apply one step**. Unedited fields follow the measured hold. **Fill hold action** discards edits. Free control creates no recording.
3. At step zero, **Start recording** captures the displayed camera image and initial state. **Run instruction** starts recording and sends the draft to the agent. After any movement or a previous save, **Reset & record** and **Reset & run** restore the selected case first. The browser must display the new step-zero frame before recording. If interrupted before confirmation, review the scene and start again.
4. **Pause** interrupts the agent at a tick boundary. **Take over** allows manual input. **Resume goal** continues the remaining targets from the latest measurement. **Send correction** requests a fresh plan. Check measured waypoint errors separately from the agent reply and native episode result in **Episode details**. All confirmed steps share one timeline.
5. **Save recording** finishes the take and keeps the scene open for free control. Later steps leave the saved trajectory unchanged. **Reset**, **Stop** and native episode end also finalize an active take. Run the optional MobilePush goal check after a final native hold and save, since the diagnostic can advance physics.

The default planner uses the host's signed-in Codex CLI with `gpt-6.1-terra` at `xhigh` effort. Configure it with `--codex`, `--agent-model` and `--agent-effort`. It may see privileged simulation geometry. Use the [benchmark evaluators](BENCHMARKS.md) for policy comparisons.

## Play a recording

In **Recordings**, select a saved take to start playback. Use **Pause** or **Play** and drag the slider to a step. The strip below the slider shows changes between **Agent**, **Keyboard** and **Native action**. The label follows the chosen step even if the nearest image is older. With multiple cameras, **As recorded** follows the original camera switches. Choose a camera to stay on that view. If the nearest earlier image is shown, the player labels its actual step.

**View recording** in Simulator opens the most recently saved take at its first frame. **Download trajectory** saves the recorded step journal as JSONL. **Videos** lists standalone MP4s under `outputs/`. Use **Choose folder** to browse elsewhere or **Open MP4** for a single file. Playback reads saved media and needs no running simulator.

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

Choose a camera present in the take. Each row pairs the **before** state with the requested action and its **after** outcome. Row 0 contains the initial state for action 1. Read NPZ with `numpy.load(path, allow_pickle=False)`. The JSON `metadata` string includes `stateFields`, `actionSpec`, `identity`, `partial` and `timeBasis`. Time comes from simulation time, control period or request wall time, in that order. The exported `qpos` contains flattened native proprioception and can include more than joint positions.

- `step`, `source`, `run_id`, `instruction`, `requested_at` and `confirmed_at` preserve the command history.
- `applied_available`, `applied_json` and `outcome_json` preserve optional controller receipts and native results. Consistent complete traces also expose `applied_action` and, where available, `motor_command`.
- Each camera has `.available`, `.timestamp` and `.path` arrays. With `--camera`, missing pre-action images are zero-filled. Use the validity mask to exclude those rows. Extra camera views and the final post-action frame remain in the ZIP.
- Unconfirmed and rejected attempts stay in the journal. Only contiguous confirmed transitions enter an episode. A confirmed tick can still have a failed native outcome. Inspect the result before training.

## Diagnose connection and camera problems

Compare the confirmed step with the displayed camera step. A late JPEG can lag a healthy simulation. The dashboard reports the age of the latest frame and the worker's latest elapsed milliseconds from tick dispatch to state or JPEG. Those timings exclude browser delivery. Check the worker's configured case, reuse mode and lease before starting a remote task.

For an [on-demand worker](REMOTE_WORKERS.md), **Configured** means the server has a launch profile. Select **Load task** to request the worker. If SSH fails, choose **Stop**, check the connection, then retry. With a prestarted worker, select the matching layout. The dashboard obtains the archive SHA-256 from the index. After an ambiguous write the session retains its confirmed prefix and records the uncertain attempt. **Reconnect worker** starts a fresh episode and never resends the uncertain action. Restart a dedicated or faulted host as needed. Allow release to finish before another launch.

## Live API v2

The server snapshots web assets at startup. Restart the server and reload older tabs together. Check `GET /api/dashboard` for `apiVersion` and the build ID.

- `POST /api/live/sessions` accepts `profile`, `taskId` and the selected `options`. It creates a single worker and resets once. Omit the legacy `preview` and `record` flags. The older flags and `record_start` remain available for existing clients.
- Shared sessions return `controlToken` and `step`. For `POST /api/live/sessions/{id}/command`, include the latest token for motion, reset, agent actions, save, direct record start and evaluation. Both `move` and `native` also require `expectedStep` equal to the displayed step. A stale request returns HTTP 409. Refresh status and review the state before sending a new command.
- For `record_begin`, include `episodeId`, `controlToken`, `expectedStep`, the displayed `frameVersion` and optionally `instruction`. At step zero require `recordingReady` and `frameStep == 0`. The worker writes the exact cached image before agent execution.
- If `recordingNeedsReset` is true, first send `record_begin` with `reset: true` and the current binding. This resets only. Wait for the same session and returned token, a new episode ID, step zero and a newer frame. Display the image, then send `record_begin` again with the fresh binding and desired instruction, omitting `reset`. Abandon the attempt if the owner changes or the frame fails. Never retry motion automatically.
- `recording` identifies an active journal. `record_save` finalizes it, clears the active binding and publishes `lastRecording`. Further instructions during a take use `agent_instruction`. Use `reset` to restart the same worker and `DELETE /api/live/sessions/{id}` to release it.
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
