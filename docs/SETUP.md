# Setup

## Locked development environment

Python 3.10 or newer is required. Both environments use CPU PyBullet DIRECT;
no ManiSkill, SAPIEN, Isaac Lab, Gymnasium or CUDA runtime is required.

```bash
uv sync --frozen --extra dev --extra data --extra video --extra flexiv-rearrangement
uv run --frozen pytest -q
uv run --frozen ruff check alpha_gym tests
uv run --frozen mypy alpha_gym
```

Optional extras:

| Extra | Purpose |
|---|---|
| `video` | MP4 recording and Franka acceptance videos |
| `flexiv-rearrangement` | MPlib planning and T08 recording |
| `asset-build` | Rebuild Flexiv visual LOD; unnecessary for shipped assets |
| `data` | Parquet datasets and video IO |
| `learning` | Torch BC training and checkpoint evaluation |
| `dev` | Tests, lint, typing, package builds |
| `all` | Union of runtime optional features; add `dev` separately |

The default package includes PyBullet (with Panda meshes), NumPy, PyYAML and
Pillow. The Flexiv model and its visual LOD are package data.

## T08 task planner

The environment itself does not need the task planner. Full T08 execution
requires PDDLStream and a Fast Downward release build. The authoritative
revisions and required local patch are in:

- `alpha_gym/benchmarks/causal_dual_flexiv_tabletop_rearrangement/pddl/pddlstream.lock.json`
- `alpha_gym/benchmarks/causal_dual_flexiv_tabletop_rearrangement/pddl/pddlstream_temp_dir.patch`

PDDLStream revision: `2c7d6f514b07ed018e18710192aa0f91c2e70ee2`.
Fast Downward revision: `11e98c555c58a44d42a28a76174620d421de2d3b`.
Build Fast Downward with its `build.py` in `downward/`; CMake and a C++ compiler
are required. Its `builds/release/bin/translate` must be present.

The required change in `pddlstream/algorithms/downward.py` is
`temp_path = temp_dir`, replacing the upstream current-directory TEMP_DIR
assignment. The runtime checks for this change before launching the isolated
solver subprocess. Preserve this patch when updating the checkout.

The default checkout is `third_party/pddlstream`. An external checkout can be
selected with `ALPHA_GYM_PDDLSTREAM_ROOT`; this is also the setup for a
wheel-only installation. No other third-party simulator checkout is used.

## Assets

Panda assets come from the pinned PyBullet wheel. Flexiv resolves the packaged
`alpha_gym/assets/r1_dual_flexiv_umi3_lod_v1` first unless an explicit override
is configured with `ALPHA_GYM_R1_DUAL_FLEXIV_ASSET_DIR`.

T08 uses optional prepared Google Scanned Objects assets from
`~/.cache/alpha_gym/dual_flexiv_tabletop_rearrangement/v1` (under XDG_CACHE_HOME
when configured). A clean installation can create and step the scene with
primitive fallback objects; the canonical physical T08 acceptance requires
the audited convex object assets. A fallback scene is not equivalent evidence
for the canonical acceptance run. See the task's `assets.py` and manifest.

## Running

```bash
uv run --frozen python -m tools.preflight_dual_franka --json
uv run --frozen python -m tools.validate_dual_franka --profile quick
uv run --frozen alpha-gym-flexiv-t08 --output-dir artifacts/t08
uv run --frozen alpha-gym-eval --tasks all --episodes 1 --policy zero
```

The last command exercises the generic evaluation path with a zero policy.
Use dedicated experts for successful manipulation examples.
