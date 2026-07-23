# Data Format

alpha_gym canonicalizes all demonstrations on **LeRobot v2** (parquet + safetensors + meta JSONs). When `lerobot` and `pyarrow` are installed we delegate to `LeRobotDataset`; otherwise the in-process backend at `alpha_gym/baselines/dataset_io.py` reads/writes the same directory layout via `pyarrow` (or NPZ as a final fallback for CI without parquet support).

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
└── meta/
    ├── info.json          # dataset-level metadata
    ├── episodes.jsonl     # one row per episode
    ├── tasks.jsonl        # task_id ↔ language_instruction
    └── stats.json         # per-feature mean / std / min / max
```

`chunk_size = 1000` episodes per chunk dir (matches LeRobot default). When `pyarrow` is unavailable, episode files have `.npz` extension instead of `.parquet`; structure is otherwise identical.

## Per-step columnar schema

Required keys (every step):

| key | dtype | shape | semantics |
|---|---|---|---|
| `action` | float32 | `(action_dim,)` | per `EmbodimentSpec.controller_layout` |
| `observation.state` | float32 | `(qpos_dim,)` | proprioceptive joint pos |
| `timestamp` | float | `()` | seconds since reset |
| `frame_index` | int64 | `()` | 0..T-1 |
| `episode_index` | int64 | `()` | references `episodes.jsonl` |
| `task_index` | int64 | `()` | references `tasks.jsonl` |

Optional keys (per task — present iff non-None on the source `Episode`):

| key | dtype | shape | semantics |
|---|---|---|---|
| `observation.images.<cam>` | uint8 (mp4-encoded sidecar) | `(H, W, 3)` | one camera stream per `EmbodimentSpec.cameras[i]` |
| `observation.depths.<cam>` | float16/float32 | `(H, W)` | optional depth |
| `observation.qvel` | float32 | `(qvel_dim,)` | optional |
| `observation.ee_pose` | float32 | `(7,)` | xyz + quat |
| `observation.gripper` | float32 | `()` | normalized 0/1 |
| `observation.contact_forces` | float32 | `(n_links, 3)` | dexterous + force_critical only |
| `observation.tactile` | float32 | variable | per-sensor |
| `subtask_id` | int32 | `()` | long_horizon tier only |
| `subtask_done` | bool | `()` | transition flag |
| `next.reward` | float32 | `()` | from gym step |
| `next.success` | bool | `()` | success-predicate fired this step |
| `next.terminated` | bool | `()` | terminal flag |

Anything else from the generator is preserved as `extra.<name>`.

## Episode-level metadata (`episodes.jsonl`)

One JSON object per line:

```json
{
  "episode_index": 0,
  "length": 312,
  "task_id": "object_centric.libero_spatial_0",
  "language_instruction": "pick up the alphabet soup and place it in the basket",
  "embodiment": "panda",
  "sim_backend": "maniskill",
  "sim_version": "mani_skill==3.0.1",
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
| RT-X / Octo RLDS | `alpha_gym.baselines.data_gen.adapters.rlds_tfrecord` | stub (M8) |
| DexGraspNet NPZ | `alpha_gym.baselines.data_gen.adapters.dexgraspnet_npz` | static grasp synthesis |

Each adapter exposes:

```python
list_episodes(path: Path) -> list[dict]   # episode previews (name, length)
read_episode(path: Path, episode_index: int) -> Episode
```

## Versioning

`info.json` carries:

```json
{ "codebase_version": "alpha_gym/0.6", "fps": 30, "chunks_size": 1000, "total_episodes": 50, "total_frames": 18432 }
```

When the schema changes incompatibly, bump `CODEBASE_VERSION` in `alpha_gym/baselines/dataset_io.py` and add a migration script under `tools/data_gen/migrate_<from>_<to>.py`.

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
