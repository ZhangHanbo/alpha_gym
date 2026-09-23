# R1 dual-Flexiv/UMI3 PyBullet adapter

## Scope

This adapter loads the R1 rack, left Flexiv Rizon 4, mirrored right Rizon 4R,
and two UMI3 grippers as one PyBullet body. It exposes two named arm views,
native Hive UMI policy actions, a lower-level joint interface, TCP state,
contact records, and three policy-compatible cameras.

The implementation deliberately does not modify the dual-Franka benchmark
files frozen into the released dataset's SHA-256 implementation contract.

## Model discovery and identity

The wheel contains an audited, bounded-size visual/collision LOD whose
kinematics are identical to the frozen source model. Resolution checks, in
order:

1. an explicit `DualFlexivConfig(asset_root=...)` value;
2. `ALPHA_GYM_R1_DUAL_FLEXIV_ASSET_DIR`;
3. the packaged `alpha_gym/assets/r1_dual_flexiv_umi3_lod_v1` resource;
4. `HIVE_UMI_POLICY_ROOT/simulation/r1_dual_flexiv_umi3`, when explicitly set.

No sibling repository is discovered implicitly. The source asset can be used
for research comparisons only through an explicit path or environment setting.

The runtime rejects a mismatched manifest, DOF count, or URDF. The accepted
The accepted packaged LOD URDF SHA-256 is:

```text
f8e5323c8c018e1b0550f1587da38c0fdea9521ff721afe24fa2fc6751ead9b0
```

The LOD manifest also records the frozen source URDF SHA-256
`c79351b02350e561cf18dae2ae1a62b3370ac8391b8ca27089118045a5ee19a5`.
Flexiv arm meshes retain their upstream Apache-2.0 notice; the asset manifest
and adjacent license files preserve the remaining provenance boundaries.

## Action contract

`DualFlexivWorld.step()` consumes
`umi_dual_relative_tcp_rot6d_gripper_norm_v1`, a 20-D action in this exact
order:

```text
[right translation(3), right rotation-6D(6), right gripper(1),
 left  translation(3), left  rotation-6D(6), left  gripper(1)]
```

This matches Hive UMI Policy, including its non-obvious right-before-left arm
order. Translation is expressed in each arm's current TCP frame. Rotation-6D
stores the first two columns of `inv(T_t) @ T_t1` and is decoded with the same
Gram-Schmidt rule as `examples/umi/umi_common.py`. Target composition is:

```text
T_world_tcp_target = T_world_tcp_current @ T_tcp_relative
```

The adapter norm-limits translation to 50 mm per step, limits relative
rotation to 0.35 rad, and clamps gripper values to `[0, 1]`. The returned
`StepResult.info["safety_clipping"]` records every applied scale or clamp.
Degenerate rotation-6D values fail closed.

The UMI TCP is modeled 170 mm along flange +Z. Each desired TCP pose is
converted back to a flange target before PyBullet IK. Both arms are solved and
FK-validated before targets are committed, making a rejected action atomic.

For calibration-compatible state, normalized gripper width maps linearly to
`[0, 0.12179345926497333]` m and then to the URDF hinge range
`[0, 1.03319227879]` rad. The calibration source defines zero as closed.

## Cameras

The three output keys are the Hive UMI policy slots:

- `right_wrist_0_rgb`
- `left_wrist_0_rgb`
- `base_0_rgb`

The fixed workcell camera defaults to 224×224 RGB-D. Each wrist observation is
288×384 portrait RGB-D, matching the physical UMI stream's 3:4 shape before
policy preprocessing. The circular image uses a 512×512 perspective render and
an equidistant-fisheye remap.

The delivered URDF has no camera links. The adapter therefore recovers each
virtual optical origin and axis from the named camera-lens geometry embedded in
the left/right gripper meshes. This removes gripper self-occlusion and preserves
the mirrored mounts, but it is still a CAD-derived approximation: the source
metadata contains no factory intrinsics, distortion coefficients, or optical
extrinsics. It must not be described as a calibrated replica of the physical
UMI camera.

## Visual materials

The source CAD provides detailed geometry and flat MTL material roles but no
image textures, normal maps, or PBR maps. By default the adapter applies
`alpha_gym/assets/textures/flexiv_powder_coat_v1.png` to the Flexiv arm shells.
It is an unbranded, generated powder-coat visualization texture, not an official
Flexiv material scan. Set `enable_arm_surface_texture=False` for the untouched
upstream flat-material appearance, or set `arm_surface_texture_path` to a
licensed project-specific replacement.

## Usage

```python
from alpha_gym.simulations.pybullet.flexiv_umi_action import hold_umi_action
from alpha_gym.simulations.pybullet.flexiv_world import DualFlexivWorld

with DualFlexivWorld() as world:
    command = hold_umi_action(
        right_gripper_normalized=0.9,
        left_gripper_normalized=0.5,
    )
    command.values[2] = 0.003  # right TCP +3 mm along its local Z
    result = world.step(command)
    assert result.info["accepted"]
    images = {name: world.render(name).rgb for name in world.CAMERA_NAMES}
```

Run the complete smoke sequence headlessly:

```bash
uv run --extra pybullet python examples/dual_flexiv_umi_pybullet.py
```

Add `--gui` for interactive visualization. Use
`DualFlexivWorld.set_joint_targets()` when a low-level controller needs atomic
7+1 targets for both arms instead of policy-space TCP actions.

## Dynamics boundary

The asset source explicitly states that R1 and UMI3 mass/inertia values were
unavailable and their detailed CAD meshes have not been validated as contact
geometry. Consequently:

- the default has `enable_robot_scene_collisions=False`;
- the adapter replaces PyBullet's highly disruptive implicit unit-inertia
  fallback for UMI3 links with explicitly marked lightweight surrogate
  inertias suitable for kinematic position control;
- self-collision detection, position control, IK/FK and rendering are enabled;
- setting robot/scene collisions to true is an opt-in experiment, not evidence
  of validated grasp forces or sim-to-real contact behavior;
- a future dynamics-ready release should add measured inertias, simplified
  convex collision geometry, fingertip materials, and hardware correlation
  tests before enabling contact dynamics by default.

## Verification

The test suite covers model discovery and hash identity, the 20-D layout,
rotation-6D decoding, local-frame SE(3) composition, safety bounds, 16-DOF
joint mapping, atomic low-level targets, per-arm IK/FK, calibrated gripper
mapping, reset determinism, and all three render paths.
