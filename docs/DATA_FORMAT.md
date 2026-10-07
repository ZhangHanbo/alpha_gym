# Data Format

alpha_gym canonicalizes all demonstrations on a **LeRobot-v2-compatible layout**, written and read entirely by `alpha_gym/baselines/dataset_io.py` — there is no `lerobot` dependency; what is guaranteed is the on-disk layout, which external LeRobot tooling can read. Parquet via `pyarrow`, RGB via mp4 (`imageio`), depth via float16 NPZ sidecars; NPZ fallbacks keep the schema usable without those deps.

## Directory layout

```
data/<task_id>/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       └── episode_000001.parquet
├── videos/
│   └── chunk-000/
│       └── observation.images.<cam_name>/
│           ├── episode_000000.mp4
│           └── episode_000001.mp4
├── depths/
│   └── chunk-000/
│       └── observation.depths.<cam_name>/
│           ├── episode_000000.npz     # float16 (mp4 is 8-bit lossy — wrong for metric depth)
│           └── episode_000001.npz
└── meta/
    ├── info.json          # dataset-level metadata (incl. features declaration)
    ├── episodes.jsonl     # one row per episode
    ├── tasks.jsonl        # task_id ↔ language_instruction
    └── stats.json         # per-feature mean / std / min / max / count (PURE std — consumers add NORM_EPS)
```

`chunk_size = 1000` episodes per chunk dir (matches LeRobot default). When `pyarrow` is unavailable, episode files have `.npz` extension instead of `.parquet`; structure is otherwise identical.

NPZ columns and camera sidecars use numeric/string arrays and are loaded with
`allow_pickle=False`. Object-array archives from older versions are rejected.
For a **trusted** old file only, migrate to a new path with
`python -m alpha_gym.baselines.migrate_legacy_npz --trust-pickle OLD.npz NEW.npz`.
This explicit migration can execute pickle code; never run it on unknown input.
It never overwrites the source. BC checkpoints load with `weights_only=True`,
including optimizer and RNG state when resuming training.

## Per-step columnar schema

Required keys (every step):

| key | dtype | shape | semantics |
|---|---|---|---|
| `action` | float32 | `(action_dim,)` | per `EmbodimentSpec.controller_layout` |
| `observation.state` | float32 | `(qpos_dim,)` | proprioceptive joint pos |
| `timestamp` | float | `()` | seconds since reset = `frame_index / fps` |
| `frame_index` | int64 | `()` | 0..T-1 |
| `episode_index` | int64 | `()` | references `episodes.jsonl` |
| `task_index` | int64 | `()` | references `tasks.jsonl` |

Optional keys (per task — present iff non-None on the source `Episode`):

| key | dtype | shape | semantics |
|---|---|---|---|
| `observation.images.<cam>` | uint8 (mp4-encoded sidecar) | `(H, W, 3)` | one camera stream per `EmbodimentSpec.cameras[i]` |
| `observation.depths.<cam>` | float16 NPZ sidecar (loads as float32) | `(H, W)` | metric depth in meters |
| `observation.qvel` | float32 | `(qvel_dim,)` | optional |
| `observation.ee_pose` | float32 | `(7,)` | xyz + quat |
| `observation.gripper` | float32 | `()` | normalized 0/1 |
| `observation.contact_forces` | float32 | `(n_links, 3)` | dexterous + force_critical only |
| `observation.tactile` | float32 | fixed per episode (declared in features) | per-sensor |
| `subtask_id` | int32 | `()` | long_horizon tier only |
| `subtask_done` | bool | `()` | transition flag |
| `next.reward` | float32 | `()` | from gym step |
| `next.success` | bool | `()` | sticky: predicate fired at/ before this step (`success_registry.evaluate_step`); episode `success` == any |
| `next.terminated` | bool | `()` | terminal flag |

Anything else from the generator is preserved as `extra.<name>`.

## Episode-level metadata (`episodes.jsonl`)

One JSON object per line:

```json
{
  "episode_index": 0,
  "length": 312,
  "task_id": "object_centric.franka_tabletop",
  "language_instruction": "pick up the alphabet soup and place it in the basket",
  "embodiment": "panda",
  "sim_backend": "maniskill",
  "sim_version": "mani_skill==3.0.0b22",
  "seed": 42,
  "asset_bundle_sha": "abc123...",
  "success": true,
  "subtask_labels": ["reach", "grasp", "transport", "place"],
  "generation_method": "ingest:libero_hdf5",
  "source": "third_party/LIBERO/datasets/libero_spatial/...hdf5"
}
```

## Adapters (read upstream → write canonical)

| upstream | adapter | location |
|---|---|---|
| LIBERO HDF5 | `alpha_gym.baselines.data_gen.adapters.libero_hdf5` | `alpha_gym/baselines/data_gen/adapters/libero_hdf5.py` |
| RoboCasa robomimic HDF5 | `alpha_gym.baselines.data_gen.adapters.robocasa_hdf5` | `alpha_gym/baselines/data_gen/adapters/robocasa_hdf5.py` |
| RT-X / Octo RLDS | `alpha_gym.baselines.data_gen.adapters.rlds_tfrecord` | **stub** — `read_episode` raises (heavy TF dep, no consumer yet) |
| DexGraspNet NPZ | `alpha_gym.baselines.data_gen.adapters.dexgraspnet_npz` | static grasp synthesis (1-step; `success=None` — no execution outcome exists) |

Each adapter exposes:

```python
list_episodes(path: Path) -> list[dict]   # episode previews (name, length)
read_episode(path: Path, episode_index: int) -> Episode
```

## Versioning

`info.json` carries:

```json
{ "codebase_version": "alpha_gym/0.7", "fps": 30, "chunks_size": 1000, "total_episodes": 50, "total_frames": 18432 }
```

`codebase_version` is the DATA-FORMAT version, independent of the package
version. Changes in 0.7 (vs 0.6): `timestamp` is seconds (was frame index);
`next.success` is written; depth/contact/tactile are persisted; stats store
pure std + count. No 0.6 datasets were ever published, so no migration
tooling exists; `load()` warns on version mismatch. When the schema changes
incompatibly again, bump `CODEBASE_VERSION` in
`alpha_gym/baselines/dataset_io.py` and document the change here.

`validate(root)` (CLI: `python -m tools.data_gen.validate`) cross-checks the
`features` declaration against what is actually on disk, in both
directions, plus timestamp spacing against `fps`.

## Authoring a new dataset

```python
from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset
ds = AlphaGymDataset(root="data/object_centric.franka_tabletop")
ds.add(Episode(qpos=..., action=..., language_instruction="pick the cube"))
ds.save()
```

Or via the recorder:

```python
from alpha_gym.baselines.data_gen import collect
collect(task_id="object_centric.peg_in_hole", method="scripted",
        out="data/object_centric.peg_in_hole", n_episodes=200)
```

CLI: `python -m tools.data_gen.collect --task <id> --method <method> --out <dir>`.

### Physical control provenance (corrective recipe v7)

New dual-Franka composition trajectories also retain `motor_joint_target_rad`
(`T × 2 × 7`), `motor_gripper_width_m` (`T × 2`) and `motor_gripper_force_n`
(`T × 2`), ordered left then right. These are the actual post-supervisor motor
setpoints and per-finger force limits for each control interval, not the measured
joint state. They are privileged replay/audit fields and are not policy inputs.
`joint_servo_step` identifies intervals whose 14D Cartesian training label is a
realized pose difference rather than the original motor command. The added fields
preserve that distinction; they do not guarantee identical contact dynamics in a
different physics engine. Existing v6 records lack these fields and remain
readable without inventing missing motor targets or rewriting historical data.

The target arrays store the **endpoints** of the existing 12-substep control
interval. The supervisor linearly interpolates from the measured `arm_qpos[t]`
and `gripper_width_m[t]` to those endpoints at fractions `1/12, …, 12/12`;
the recorded force limit is constant within that interval. A physical replayer
must reproduce this interpolation, rather than apply the endpoint as an
instantaneous joint-state assignment or a constant target for all substeps.
