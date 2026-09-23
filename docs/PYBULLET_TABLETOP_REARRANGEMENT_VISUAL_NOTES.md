# PyBullet tabletop rearrangement visual implementation notes

## Scope

This scene targets deterministic dataset rendering rather than offline
photorealism. The physical layout is frozen at 1.2 m × 0.8 m and exposes only
three household objects, an open tray, an open bin, and one prismatic drawer.

## Findings from official PyBullet sources

- OBJ/MTL visual meshes may carry UV textures; textures can also be loaded at
  runtime with `loadTexture` and assigned with `changeVisualShape`.
- `getCameraImage` exposes camera projection, shadows, light direction, and
  ambient/diffuse/specular coefficients for both OpenGL and TinyRenderer.
- Very large textures can slow loading; the official guide specifically warns
  about textures above 1024 pixels.
- The connection option supports a controlled RGB background color.

Primary references:

- https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/changeTexture.py
- https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/testrender_np.py
- https://github.com/bulletphysics/bullet3/blob/master/examples/pybullet/examples/configureDebugVisualizer.py
- https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html

## Implemented visual policy

1. Collision and visual geometry are separate. Household scans are visual
   meshes only; simple audited primitives provide stable collision.
2. GSO textures are used for the three household objects. Their source masses
   are rejected and replaced by explicit benchmark masses.
3. The table uses a dedicated 1024 px continuous oak texture. A model-specific
   UV atlas is never projected onto unrelated primitive geometry.
4. The ground collision plane remains active but has no visual shape. No
   studio floor or backdrop wall is present; empty pixels use one controlled
   neutral background color.
5. Lighting is deliberately sub-unity (`ambient + diffuse < 1`) to preserve
   white ceramic detail rather than clipping it.
6. The canonical review contains matched oblique and top-down views, including
   an open-drawer view that makes articulation state visible.

## Renderer boundary

TinyRenderer is retained as the canonical headless backend because it is
portable and deterministic. It does not provide a modern PBR/HDR material
pipeline. Hardware OpenGL/EGL may be used for presentation-only renders, but
it must not change geometry, state, camera calibration, or benchmark labels.
