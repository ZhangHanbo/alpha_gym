---
language:
- en
- zh
pretty_name: Causal PyBullet Dual-Franka Composition v1
size_categories:
- 10M<n<100M
tags:
- robotics
- imitation-learning
- pybullet
- dual-arm-manipulation
- franka
- causal-generalization
- synthetic-data
---

# Causal PyBullet Dual-Franka Composition v1

## Dataset summary

`causal_pybullet_dual_franka_composition_v1` is a deterministic synthetic
dual-arm manipulation dataset generated in PyBullet with two Franka Panda
robots. It targets long-horizon compositional manipulation, causal
generalization, direct pick-and-place, and cross-table handover.

The release contains successful closed-loop physical rollouts rather than
kinematic label-only demonstrations. Object transfers are implemented through
robot contacts; no object-attachment constraint is used.

The repository is private. Access does not imply permission to redistribute
the data. This card intentionally does not declare a dataset license because
the originating project has not yet assigned one.

## Release snapshot

| Item | Count |
| --- | ---: |
| Episodes | 12,900 |
| Semantic segments | 64,100 |
| H16/stride-4 samples | 16,022,048 |
| Executed control actions | 63,397,322 |
| Shards | 807 |
| On-disk size | 24,907,557,283 bytes (24.91 GB / 23.20 GiB) |

Dataset ID: `causal_pybullet_dual_franka_composition_v1`

Schema version:
`causal_pybullet_dual_franka_composition_v1.0_sharded`

## Splits

| Split | Episodes | Intended use |
| --- | ---: | --- |
| `train` | 6,600 | Training population |
| `validation` | 300 | In-distribution validation |
| `test_id` | 1,200 | Matched in-distribution evaluation |
| `test_composition` | 1,200 | Held-out ordered compositions |
| `test_paraphrase` | 1,200 | New language surfaces for seen programs |
| `test_semantic` | 1,200 | Unseen three-clause semantic macros |
| `test_visual` | 1,200 | Matched visual-domain intervention |

Shards contain rows from multiple benchmark splits. The authoritative split
for each episode, semantic segment, and training sample is the record's
`split` field; do not treat shard names as split names.

The five evaluation splits are constructed in matched-scene groups where
applicable. Scene structure and initial robot configuration are held fixed
while the intended intervention changes. The maximum observed training-set
physical-slot/semantic frequency is 0.117727, below the frozen leakage limit
of 0.18.

## Task families

The release contains 258 frozen task definitions spanning:

- atomic color, source, and size-rank selection;
- multi-solution selection, with every legal ordering retained;
- seen and held-out ordered pairs;
- paired language and visual interventions;
- unseen three-clause semantic compositions.

The 64,100 semantic segments use the following physical routes:

| Route | Segments |
| --- | ---: |
| `left_direct` | 18,511 |
| `right_direct` | 16,583 |
| `left_to_right_table_handover` | 14,638 |
| `right_to_left_table_handover` | 14,368 |

## Data organization

```text
.
├── COMPLETE.json
├── audit.json
├── metadata.json
├── progress.json
├── protocol.json
├── run_config.json
├── task_catalog.json
├── views/
│   └── composition1000_v1.json
├── evidence/
│   ├── synchronized_visual_audit.mp4
│   ├── visual_audit.json
│   ├── *.png
│   └── hbtools_roblearn_data/
└── shards/
    └── shard_XXXXX/
        ├── audit.json
        ├── episodes.jsonl
        ├── manifest.json
        ├── samples.parquet
        ├── segment_labels.jsonl
        └── trajectories/<split>/<episode_id>.npz
```

`episodes.jsonl` contains episode identity, scene, task, retry, trajectory,
and rollout-audit metadata. `segment_labels.jsonl` contains semantic subtask
labels, physical route, object/target grounding, temporal boundaries, teacher
observation references, and valid next semantic targets. `samples.parquet`
contains the model-facing fixed-horizon records. Compressed NPZ files contain
the state and action trajectories used to independently reconstruct those
records.

## Sample contract

- Physics frequency: 240 Hz.
- Control frequency: 20 Hz (12 physics steps per action).
- State/action timing: `state[t] -> executed_action[t] -> state[t+1]`.
- Policy action: executed world-Cartesian 14-D dual-arm action.
- Action chunk: 16 steps by 14 dimensions.
- Sampling stride: 4 control steps.
- A chunk crosses neither a semantic-segment boundary nor a route-stage
  boundary.
- Invalid suffix steps are zero padded and masked.
- Proprioception has 14 dimensions.
- Teacher observation endpoints are deterministic state-rerender references.

The three camera names used by observation references are `base_0_rgb`,
`left_wrist_0_rgb`, and `right_wrist_0_rgb`. RGB is not pre-materialized for
every training row; it is deterministically re-rendered from recorded state.

## Loading

### AlphaGym loader

This example uses the v1 reader from AlphaGym commit `af1d89c`. Use the direct
Parquet example below to inspect this v1 snapshot from a current checkout.
Authenticate with a Hugging Face token that can access the snapshot before
downloading it. [V1 reader source](https://github.com/ZhangHanbo/alpha_gym/blob/af1d89c1595a1bf62462eabbcdde0f04b2462b5e/alpha_gym/benchmarks/causal_dual_franka_composition/loader.py)

```python
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader

from alpha_gym.benchmarks.causal_dual_franka_composition.loader import (
    DualFrankaSampleDataset,
    collate_policy_batch,
)

root = snapshot_download(
    repo_id="zhb10086/causal-pybullet-dual-franka-composition-v1",
    repo_type="dataset",
    token=True,
)

dataset = DualFrankaSampleDataset(root)
loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=2,
    collate_fn=collate_policy_batch,
)
batch = next(iter(loader))
print(batch["policy_input"]["proprioception"].shape)  # (8, 14)
print(batch["target"]["action_chunk"].shape)          # (8, 16, 14)
```

### Direct Parquet access

For metadata exploration or framework-independent processing, read the shard
Parquet files directly. They include an authoritative `split` column.

```python
from datasets import load_dataset

samples = load_dataset(
    "parquet",
    data_files={
        "all": (
            "hf://datasets/zhb10086/"
            "causal-pybullet-dual-franka-composition-v1/"
            "shards/*/samples.parquet"
        )
    },
    split="all",
    streaming=True,
)

train_samples = samples.filter(lambda row: row["split"] == "train")
first = next(iter(train_samples))
```

For reproducible training and evaluation, preserve the supplied split fields,
manifests, action masks, and sample order or record any deliberate changes.

## Generation and quality control

Each episode passes an episode-local gate before publication. The gate checks:

- complete T+1 state and T action arrays with finite values;
- consecutive control and physics timestamps;
- contiguous semantic segments with no unlabeled actions;
- agreement between per-action semantic IDs and segment labels;
- membership of the realized semantic sequence in the complete legal set;
- final object position within the target predicate;
- collateral object motion no greater than 15 mm;
- no forbidden penetration and no object-attachment constraints;
- corrective rollout coverage and realized perturbation tolerances.

A separate full-dataset G2 validator re-read all 807 shards and all 16,022,048
training windows. It checked file hashes, identity and counts, semantic and
route boundaries, action equality against raw executed actions with absolute
tolerance `1e-7`, masks, padding, leakage, and real single-worker,
multi-worker, distributed-rank, and resume DataLoader behavior.

Final results:

- six G2 layers: PASS;
- semantic labels: 64,100/64,100 PASS;
- chunks crossing a semantic boundary: 0;
- chunks crossing a route-stage boundary: 0;
- nonzero padded actions: 0;
- hbtools episode manifest audit: 12,900/12,900 PASS;
- hbtools segment manifest audit: 64,100/64,100 PASS;
- generation retries: 207 episodes, 305 rejected attempts, 12,900 final
  successful episodes;
- repository regression at release time: 280 passed, 1 skipped, 0 failed.

Synchronized visual evidence covers three episodes from each of the seven
splits using the overhead and both wrist cameras. This is supporting visual
evidence, not manual relabeling of all semantic segments.

## Integrity

The authoritative release marker is `COMPLETE.json` with status `PASS`.

| Artifact | SHA-256 |
| --- | --- |
| Configuration | `eb31a082668abe8e8d1d8513bafbfea0f8051ea4ce16adc44baec1fd8c10a925` |
| Implementation bundle | `b7be7a5100ef8111b311ee7b24318f827826372fbaf860ca7aab513cafe31bd4` |
| Task catalog | `95feb8428d7c554d47a012909db2abca3a02bf20a15e991c7194a072929a27e6` |
| Protocol (canonical JSON) | `6e75f2ba4ca7293b61ae3c1371d3deb3149a13ea4141d6e96425698094172b5d` |
| Metadata (canonical JSON) | `8a1b1d12873c6819b53df4fb9635c6bf3fabd41c64d0930d98e6acfe48c39ff6` |
| Audit (canonical JSON) | `f6a61cc209e1720bdfb3c6f782377a4e49cad3e74c2869c3d4d74400a12d00d1` |
| Visual audit video | `d74f35197609cb67ac1839cf6d17fded5d9438d763f6697c42078b964652d419` |
| `COMPLETE.json` file | `63b5a2ce82036b9360f0249a204a3a940f29bbe440d6ca81746f28976405e6ff` |

## Limitations

- Labels are procedurally generated and physics-validated; they are not
  independently human-annotated at full scale.
- The generator and semantic validator share frozen task definitions, so a
  common-mode specification error remains possible despite full consistency
  checks.
- TinyRenderer images are not evidence of real-camera or sim-to-real fidelity.
- This release validates the PyBullet benchmark and artifacts, not deployment
  of torque or impedance control on physical Franka robots.
- The ManiSkill/Vulkan rendering gate must be tested separately on hardware
  with a working GLVND/Vulkan driver.

## Citation

This is a private internal dataset. Add a formal citation before any public
release.
