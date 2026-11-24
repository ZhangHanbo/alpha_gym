# SceneSpec and Runtime V2

Task specifications select a runtime factory. Each factory assembles its own
scene and robot model for Runtime V2.

- `TaskSpec` declares identity, embodiment, backend, runtime factory, reset,
  horizon, success criterion and taxonomy.
- `SceneSpec` retains robot, entity, camera, workspace, dynamics, task-binding
  and seeded-spawn fields. Quaternions use wxyz; conversion helpers are shared.
- `SimRuntimeV2` exposes named robot/entity state, typed action commands,
  contacts, cameras, reset, snapshots and close.
- `RuntimeV2SimBackendAdapter` serves existing evaluation and data consumers.
  It does not infer a primary arm for ambiguous single-robot accessors.

## Concrete assembly

The only YAML library scene is `causal_dual_franka_v1`. Its two `franka`
components are named `left` and `right`. `CausalSceneSpec.to_scene_spec()`
adds the seeded objects and uses `DualFrankaWorld.from_scene_spec()` to build
physics. Different scene seeds require different runtime instances.

Flexiv uses the combined R1/UMI3 model. `TabletopRearrangementWorld` builds its
containers, drawer and task objects from the typed `RearrangementScene`.

MobilePush selects a frozen layout and goal from its v1 archive. The Isaac
service passes the native room configuration and scene snapshot to the shared
OmniGibson stage. The Autolife module mounts the robot, restores its recorded
state, and handles motor targets. The benchmark owns task identity and
evaluation. [MobilePush setup](MOBILE_PUSH.md)

Legacy single-arm scene interpreters have been removed. New implementations
should register an explicit Runtime V2 factory and validate the declared
scene features before construction. `scenes.support` only advertises the
retained implementations.

## Action and camera contracts

| Runtime | Action | Cameras |
|---|---|---|
| Dual Franka | 14 values: left/right world-frame translation, rotation-vector delta and jaw width in metres | overhead and two wrist views |
| Dual Flexiv | 20 values: right/left relative TCP translation, rotation-6D and normalized gripper | base, two wrists; T08 adds topdown |
| MobilePush | 72 values: 36 Autolife position targets and 36 velocity targets, including base X, Y and yaw | optional `base_0_rgb` on the Isaac host |

Do not reuse one robot's flat action vector for the other. Use the typed
`hold_action()` / `hold_umi_action()` helpers and named robot accessors.
