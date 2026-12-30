# Franka v2 dynamics · development feasibility

## Prespecified before executing the controller, 2026-12-20

The [static screen](shift.md) found candidate paths on exposed v2 development scenes. Does a fixed public RGB controller finish each diagonal pairing under the unmodified native supervisor? Schedule exactly one carry invocation on each of `train_atomic_18` / 20261224, `train_any_00` / 20261225 and `train_pair_00` / 20261226. Pin each scene hash from local `.git/engine-review/crossed.json` (file SHA-256 `6c7e3b9aa6eca1e5d4cd9b78e37642bd7c3c33983fa035447da344b46b2aaf7a`). No seed replacement, manual assist, controller retuning, retry or held-out rollout. CPU PyBullet only. No canonical case identity.

Use the native program environment, 18D joint-position control, native horizon, public language, proprioception and lazily rendered base RGB. The controller receives no static path, object pose, success flag or progress. Stop on the first native terminal boundary, truncation, error or return from carry. Count a completion only if the native task succeeds with ordered coverage and no safety violation. Keep refused calls, early exits, errors and incomplete trials in the scheduled denominator. Preserve scene and action identities, step count and native outcomes. These three distinct task/scene pairs cannot isolate a scene effect or estimate independent generalization.

## Results on 2026-12-20

One run on local Linux x86-64 CPU, Python 3.11.15, NumPy 1.26.4 and PyBullet 3.2.7. Base `f72d58f` plus the v2 generator and [development runner](../../../alpha_gym/data_engine/evaluation/shift_dynamics.py) with SHA-256 `2a588ab3d6c463179fc44a697c3eb356fee43a197cc8e10e7c9959a86ca77f7e`.

```sh
.venv/bin/python -m alpha_gym.data_engine.evaluation.shift_dynamics .git/engine-review/dynamics
.venv/bin/python -m pytest -q tests/unit/test_data_engine_shift_dynamics.py
```

| Training program | Development seed | Commands | Native completion | Safety violation reported | Stop |
| --- | ---: | ---: | --- | --- | --- |
| train_atomic_18 | 20261224 | 348 | Yes | No | Native termination with ordered coverage |
| train_any_00 | 20261225 | 195 | Yes | No | Native termination with ordered coverage |
| train_pair_00 | 20261226 | 660 | No | No | Carry returned uncertain with `object_not_visible` before termination or truncation |

Two of three scheduled attempts completed. The first command exited 1 as designed. All five tests passed. The run directory contains `report.json` (SHA-256 `fcfb337ab30ab8666a4927bf7931888ad527345d34fa1ba0e642220a85be0b13`) and one requested-action journal per seed. All three journals had consecutive step numbers and matched their action digests. These local diagnostic journals omit images and applied motor commands. They are unsuitable as sealed training episodes. The runner refuses to overwrite an existing destination.

A static path did not guarantee completion by the public controller. The observed reason can reflect a missing eligible object or a missing target pad. The recorded commands alone cannot distinguish occlusion, segmentation, prior grasp or placement error. A separate diagnostic should capture public frames and detections at each re-grounding boundary before changing the controller. Keep these exposed seeds outside future confirmatory cohorts.
