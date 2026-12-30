# Controller contracts and aligned supervision

A public program makes decisions. A controller converts selected targets and current measurements into native actions. A single decision can trigger several controllers or no movement at all. Both training views below use the same confirmed physics steps. They preserve the caller at every level.

## Hardware profiles

[RobotCapabilities](../alpha_gym/simulations/capabilities.py) describes static action contracts and reset-time measurements. This table covers the default contracts. A different control mode requires its own contract. Dual Franka also supports its Cartesian 14D and joint velocity 18D descriptions.

| Environment | Native action | Candidate controller channels | Camera roles | v2.1 scope |
| --- | --- | --- | --- | --- |
| Dual Franka | 18D joint targets, widths, force limits | joint, gripper | overhead, two fisheye wrists | Paired trials, fixture probes |
| LIBERO Classic | 7D normalized OSC deltas and gripper | pose, gripper | external, wrist | Paired trials |
| LIBERO-Pro | 7D normalized OSC deltas and gripper | pose, gripper | external, wrist | Local reset check, regression |
| RoboCasa365 | 12D mobile PandaOmron | pose, gripper, base | external left, external right, wrist | Local reset check, regression |
| BEHAVIOR-1K | 23D stock R1Pro | joint, gripper, base | head, two wrists | Remote description only in this round |
| Dual Flexiv | 20D relative TCP, 6D rotations, normalized grippers | pose, gripper | overhead, two fisheye wrists | Local reset check |
| Autolife | 72D position and velocity for 36 DOF | joint, gripper, base | onboard or overhead | Remote description only in this round |

A static capability never authorizes a rollout. The tool registry and profile determine what can run. Qualification, paired validation and publication are separate gates. For example, declaring a gripper force limit does not imply a force measurement. None of these profiles currently provides wrist wrench or tactile feedback.

```python
from alpha_gym.simulations.capabilities import describe_robot, inspect_robot
from alpha_gym.simulations.paths import SKILLS

declared = describe_robot("dual_franka")
declared.require("joint_path", "gripper", arms=2)

# After reset, use only the projected public observation for the chosen profile.
measured = inspect_robot(env, reset_info, public_obs, "robot_rgbd")
SKILLS["pick_place"].require_hardware(
    measured, views=("overhead",), depth=True, verified_ik=True,
)
```

A joint-controlled embodiment needs a separately verified IK adapter for Cartesian references. Only pass `verified_ik=True` when that adapter has been checked. A missing effector, view, depth capability or sensor requirement raises an error. Static cameras start invalid. A missing optional camera remains invalid at reset. Paired benchmarks additionally enforce their complete policy camera set.

The host saves `public/hardware.json` on new Data Engine rollouts. It includes contract, dimensions, arm order, available channels, units, frames and the control rate when known. Available fixed joint ranges, rates, width ranges, actuator force limits and work surface bounds accompany the descriptor. Unmeasured fields stay empty or null. Work surface bounds do not establish reachability. The planner must still check each motion.

Each sensor keeps its native name, role, projection and width × height. Observation indices and host capture timestamps use `step` and `time_ns`. Neither represents a hardware exposure timestamp. Images retain their original resolution. Reset-time validity requires a nonempty uint8 RGB image. Depth additionally requires a valid depth sample and finite intrinsics and extrinsics. Mobile RGB-D inputs must use robot-relative calibration. The RGB contract exposes no depth or calibration. Sensor validity at reset says nothing about occlusion or later outages.

## Bounded controller references

[paths.py](../alpha_gym/simulations/paths.py) provides four parameterized reference generators. Steps specify the number of control intervals and `dt` is the interval duration in seconds. Each sample is an end-of-interval target.

| Function | Parameters and checks |
| --- | --- |
| `joint_path` | Linear position interpolation with per-joint bounds and rate limits, including prismatic axes |
| `pose_path` | XYZ in metres, wxyz quaternion, translation, axis-angle rotation in radians and optional pivot. Limits linear and angular speed for lines, arcs and helices |
| `gripper` | Aperture in metres, rate, width bounds and optional actuator limit in newtons |
| `base_path` | Planar X, Y and yaw relative to the initial base frame with translation and yaw rate limits |

`synchronized` advances channels on one timeline and holds the final reference of shorter channels. The robot adapter owns IK, limits, native encoding and contact handling. In the current experiments, contact execution is bounded position control with no force feedback. The control vocabulary is a candidate set for a specified task distribution. No universal completeness claim follows from the fixture results.

The `SKILLS` table records channel requirements, minimum arm count and a control expression. Turn and screw are distinct. The tested knob rotates around a fixed axis. A screw additionally needs pitch and may require regrasp. Hammering, flipping, cutting and folding remain unverified expressions. Deformable contact, material separation and impacts need separate simulator and verifier qualification.

## Reproduce the development probes

```bash
python -m pip install -e '.[pybullet,engine]'
python -m alpha_gym.simulations.pybullet.controller_probes > controllers.json
python -m pytest -q tests/unit/test_controller_segments.py
```

The [PyBullet probes](../alpha_gym/simulations/pybullet/controller_probes.py) build independent, CPU-only development fixtures and use 20 Hz references. Simulator contact and fixture states are used for scoring only. Each ablation creates a fresh world and holds the specified reference channel at its initial value. This measures dependence of these implementations on that channel. It does not rule out different solutions.

| Fixture | Passing evidence | Observed in the local run |
| --- | --- | --- |
| Spring button | Fingertip contact, at least 5 mm stroke, return within 2 mm, release | 21.19 mm stroke, 22 ticks of contact |
| Hinged knob | At least eight ticks of bilateral contact, rotation over 0.30 rad, gripper reopened and released | 0.482 rad, 23 bilateral ticks |
| Surface wipe | At least 20 contact ticks and 70 mm travel per direction, release | 86.25 mm in each direction |
| Mirrored arms | Over 70 mm excursion, under 0.01 rad tracking error and 2 mm asymmetry | 91.90 mm, 0.00167 rad, 0 mm asymmetry |

The three contact fixtures additionally reject fingertip penetration above 5 mm at sampled ticks. The wipe probe measures contact travel. It does not model removal of dirt.

| Reference held | Fixtures passed | Lost |
| --- | ---: | --- |
| None | 4/4 | — |
| `joint_path` | 3/4 | Mirrored arms |
| `pose_path` | 1/4 | Button, knob, wipe |
| `gripper` | 3/4 | Knob |
| `base_path` | 4/4 | Stationary negative control |

These 20 fixture executions do not change benchmark scenes or qualify general manipulation skills. A mobile necessity test remains open.

## One trace, two training views

| View | Unit | Source |
| --- | --- | --- |
| `agent_tool_call` | One actual agent invocation and its executed call prefix | `public/decisions.jsonl`, calls, receipts and public observation history |
| `controller_segment` | One uninterrupted controller phase, with simultaneous channels | `public/controller_segments.jsonl` and the corresponding `public/actions.jsonl` slice |

The [segment journal](../alpha_gym/data_engine/recording/segments.py) records the controller intent before dispatch. An interval closes at a phase or target change, or when the owning tool returns. Its half-open range `[start_step, end_step)` covers confirmed native actions. The corresponding observations include both endpoints. A trajectory of T actions requires T+1 observations.

Each row has a zero-based `segment_id`, the true `decision_id`, `call_id`, `parent_call_id`, `caller`, `tool`, `phase`, simultaneous `channels`, a `stop` reason and `derived=true`. Every channel declares its controller, effector and target. Overlapping effectors in a segment are rejected. The action record has exactly one segment ID even when the arm and gripper are active together. Sum the interval lengths once to measure coverage. Per-channel step totals overlap.

Franka targets include the final active-arm joint vector, a reference to the requested path, width and force limit. The inactive arm hold remains in the full native action. LIBERO targets include the intended Cartesian pose, frame, grip, step limit and hold mode. A target can be interrupted. Use recorded actions and measured feedback to determine the executed prefix. `phase_complete` means the controller advanced to its next stage. It alone provides no task success evidence.

Direct native steps and unclassified control blocks retain their call ownership with empty channels. Exclude them from controller coverage and report native steps separately. Older traces without a segment stream yield zero segment examples. Existing public observations, decisions and native action streams remain readable.

## Audit and export

[verify.py](../alpha_gym/data_engine/datasets/verify.py) checks ownership, action ordering, hardware metadata, nonoverlapping intervals, intent equality, confirmed prefixes and public/privileged separation. [public_parameters](../alpha_gym/data_engine/datasets/parameters.py) re-executes paired controller laws offline using public IK receipts and measured robot state. It matches requested actions and target records, including truncated prefixes. Physical state and the simulator are unnecessary. This audit does not recompute the teacher plan.

For a complete paired run, use one frozen experimental arm per export. The two commands below use the same production episodes, including failures for readiness checks. Supply a directory containing the independent teacher journals. Paths are relative to the dataset root in this example.

```bash
run=outputs/paired-reproduction
env=libero_classic
arm=C
base="$run/$env"
for view in agent_tool_call controller_segment; do
    alpha-gym-data export "$base/production/$arm" \
        --view "$view" --profile robot_rgbd --publish \
        --teachers "$base/teachers" \
        --evidence "$base/search/$arm" --evidence "$base/validation/$arm" \
        --output "$run/exports/$env/$arm/$view"
done
```

For arm B, replace the two development evidence directory names with the selected candidate from `locks/B.json` (`B0` or `B1`). A different installation can use any paths containing the corresponding executed journals. Outputs must be new directories.

A paired release validates the registered manifest, 40 development receipts, actual reset identity, code, program, arm and toolset. Each eligible scope needs an independent teacher solve, a qualified production win and a verified failure on another layout. A failed paired goal can reflect an unmet open-drawer requirement even when the original native insertion succeeded. Uncertain receipts alone are insufficient. The two validated members of one pair may share a layout when their physical states are distinct. They count as one layout. Test episodes and artificial branches are ineligible. Analyze each arm separately to avoid counting repeated decisions as independent training data.

## Deduplicate the published C and D views

Use [paired_index.py](../alpha_gym/data_engine/datasets/paired_index.py) after exporting both views. It checks each arm's complete 32-case production ledger, including its failures. It reapplies the existing readiness checks with teacher journals and search and validation evidence. It then checks both published views against the successful traces. Every file in every public asset directory is compared by SHA-256, including color frames and depth archives. Every supervised row is recomputed from the trace.

```bash
run=outputs/paired-reproduction
python -m alpha_gym.data_engine.datasets.paired_index "$run" libero_classic \
    --teachers "$run/libero_classic/teachers" --output "$run/indexes/libero_classic.json"
```

The default requires both C and D under `exports/<environment>/<arm>/<view>`. If only one arm qualifies, pass `--arms C` or `--arms D` and give the index an appropriate name. The tool rejects unpublished, diagnostic and nonproduction views, incomplete inputs and preexisting destinations. Outputs are new index files, and the original trials and exports stay unchanged.

Two episodes merge only when their complete public supervision, sensor recordings, native action sequence, hardware, calls, receipts, controller stages and toolset agree. Host observation timestamps and the originating program are excluded from the equality key. Each source retains a program digest and an asset-tree digest. Any difference in intermediate measurements, calls, controller targets or recovery actions preserves a separate example. An episode with the same final outcome alone cannot match.

Use one source from each `entries` item for training. Each source contains both views. Resolve `assets` from the environment's export directory and read the zero-based half-open `rows` range from that view's `samples.jsonl`. The index records source totals and unique counts, plus file and sample digests for checking the original exports. For evaluation keep all scheduled attempts and the original per-arm denominators.

In the local LIBERO Classic run the two arms yielded 34 eligible source episodes and 17 unique episodes. The unique set contains 42 decisions, 200 controller segments and 2,980 confirmed control steps.

For Dual Franka in the same run, only C qualified. Its 29 unique episodes contain 126 decisions, 362 controller segments and 8,109 confirmed steps. D had 31 successful trials, but its only production failure shared a base layout with a success. The development evidence contained no qualifying failure. The strict negative-evidence requirement therefore kept D out of the index.

```bash
python -m alpha_gym.data_engine.datasets.paired_index "$run" dual_franka \
    --arms C --teachers "$run/teachers" --output "$run/indexes/dual_franka.json"
```
