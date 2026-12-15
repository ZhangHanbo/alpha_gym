# Third-party resources and distribution checklist

This inventory separates catalog metadata, shipped files and resources operators install separately. Paths are relative to this checkout. Verify the wheel and source archive independently before publication.

## Catalog metadata

| Source | Included material | Reference and notice |
| --- | --- | --- |
| LIBERO | Suite order, native identifiers, instructions and asset fingerprints | [Classic pin](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c) and [MIT notice](../alpha_gym/catalog/data/LIBERO-LICENSE.txt) |
| LIBERO-Pro | Four perturbations, task language extracted from BDDL and initial-state metadata | [Pro pin](https://github.com/uynitsuj/LIBERO-PRO/tree/47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a) and [LIBERO notice](../alpha_gym/catalog/data/LIBERO-LICENSE.txt). Install task files and states separately. |
| RoboCasa365 | Task classes, group membership, layout and style constraints and available native horizons | [Source pin](https://github.com/robocasa/robocasa/tree/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42) and [MIT notice](../alpha_gym/catalog/data/ROBOCASA-LICENSE.txt) |
| BEHAVIOR-1K 2026 | Activity IDs, names, instructions, fixed scenes, rooms and numeric ranges from instance filenames | [Challenge task data](https://github.com/StanfordVL/BEHAVIOR-1K/blob/a8247a8cc1633fe1ca0cc66aa07243d46c64f155/docs/challenge/task_data.json) and [dataset](https://huggingface.co/datasets/behavior-1k/zipped-datasets). Review metadata terms for the intended distribution. |
| MobilePush | Confirmed task group identifiers and archive digest | [Archive guide](MOBILE_PUSH.md). Install the original licensed scene and robot resources on the host. |

## Assets and runtimes

| Resource | Handling |
| --- | --- |
| Dual Flexiv R1 and UMI3 | The package includes a derived visual model and URDF. [Asset manifest](../alpha_gym/assets/r1_dual_flexiv_umi3_lod_v1/manifest.json) records source names and hashes. Obtain written redistribution terms for all source models and derived geometry before distributing these files. |
| Panda and textures | The Panda model comes from the pinned PyBullet distribution. The powder-coat texture is project-generated. See the [asset registry](../alpha_gym/assets/provenance.yaml) for provenance and the recorded model license. |
| T08 objects | Prepared Google Scanned Objects geometry uses a separate local cache. Keep object-specific attribution with redistributed geometry. A fallback primitive scene is marked as diagnostic. |
| Kitchen and manipulation assets | Install MuJoCo, robosuite and task-specific object libraries in their native environments. Track upstream asset and per-object terms separately from the simulator code. See [RoboCasa](ROBOCASA.md) and [LIBERO](LIBERO.md). |
| Isaac Sim, OmniGibson and BEHAVIOR data | Install on the simulator host with the required runtime and asset agreements. The portable case contains no model weights, challenge scene files or credentials. See [worker provisioning](REMOTE_WORKERS.md). |
| ManiSkill and SAPIEN | The optional replay extra installs simulator dependencies. Check scene and object terms before redistributing assets, including PartNet-Mobility content. |
| Media and optional tools | Review the exact installed codecs, FFmpeg distribution and any planner runtime separately. Review recordings for personal data, user prompts and asset restrictions before sharing. |

## Release checks

1. Choose a project license with the copyright owners. The checkout currently has no top-level license file. This inventory does not assign rights to Alpha Gym or its dependencies.
2. Keep upstream notices with the metadata, record permissions for included assets and remove or separately provision anything without clearance.
3. Inspect both archives for user paths, credentials, unpublished data, cache files and third-party binaries. Verify a clean install without private simulator directories.
4. Publish exact source and catalog revisions, supported platforms, known limitations and the [evaluation protocol](BENCHMARKS.md) with each release.
