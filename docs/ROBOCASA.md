# RoboCasa365

Choose the task, kitchen split and reset together. Task sets describe dataset membership. The kitchen split determines the object pool and the layouts and styles used to generate the scene. For example, `OpenDrawer` belongs to both Target50 and Pretrain300, and can run on either kitchen split.

| Selector | Scope |
| --- | --- |
| `robocasa365` | All 365 installed task classes, including 65 atomic and 300 composite tasks |
| `robocasa365/v1` | The 317 tasks with a native dataset horizon, including 65 atomic and 252 composite tasks |
| `target50` | 18 `atomic_seen`, 16 `composite_seen` and 16 `composite_unseen` tasks |
| `pretrain300` | 300 tasks, including 34 in Target50 |
| Exploration only | 48 other composite tasks. They use native success and a diagnostic cap of 1,000 ticks. They have no benchmark instances. |

The union of Target50 and Pretrain300 contains 316 tasks. `PlaceOnDishRack` is the remaining dataset task. All 16 upstream group names, membership and order are available offline, including `all_tasks` (the 317 dataset entries), `pretrain50`, `pretrain100`, `pretrain200`, the four lifelong learning phases and `mg_dataset_tasks`.

## Select and reproduce a case

```python
import alpha_gym as gym
from alpha_gym.benchmarks.robocasa365 import kitchen_pairs, scenario_seed

tasks = gym.list_tasks("robocasa365/v1", task_set="target50")
instances = gym.list_instances("robocasa365/v1", task="OpenDrawer", split="pretrain")
pairs = kitchen_pairs("OpenDrawer", "target")
case = gym.resolve_case("robocasa365/v1", task="OpenDrawer", split="pretrain", instance=0)
assert case.seed == scenario_seed("OpenDrawer", "pretrain", 0) == 3727359410

# Only opening the case requires RoboCasa and its assets.
with gym.make_env(case) as env:
    observation, info = env.reset()
    print(info["layout_id"], info["style_id"], info["reset_sha256"])
    rgb = env.render()["rgb"]
    observation, reward, terminated, truncated, result = env.step([0] * 12)
```

The Alpha Gym v1 protocol defines 50 generated scenarios per dataset task per split, indexed 0–49. The seed is the unsigned big-endian value of the first four bytes of SHA-256 over the ASCII string `alpha_gym.robocasa365.scenario.v1/{task}/{split}/{instance}`, with the exact task ID and decimal instance number. These are reproducible generation requests, independent of upstream demonstration IDs. Resetting a frozen case reuses its seed.

For custom kitchens, pass both IDs and a seed to the unversioned environment.

```python
case = gym.resolve_case("robocasa365", task="OpenDrawer", split="target",
                        layout_id=1, style_id=1, seed=0)
```

Target kitchens pair identical IDs 1–10. Pretrain uses the Cartesian product of IDs 11–60. `kitchen_pairs` applies task-specific layout and style exclusions to these sets. Explicit kitchens retain the split's object pool. Each reset checks the actual native kitchen and records a fingerprint of MuJoCo positions, velocities, body poses and geometry sizes. Reproducibility depends on the same simulator sources, assets and numerical runtime. The fingerprint does not cover texture files or certify task success.

## Install the isolated simulator

Run these commands from the Alpha Gym checkout with Python 3.11 and Git. Keep both source trees at the pinned commits with clean tracked package files. The lightweight runtime below covers simulation and catalog checks. Data training tools have separate dependencies.

```bash
export RC="$PWD/.alpha_gym/kitchen-runtime"
mkdir -p "$RC"
git clone https://github.com/robocasa/robocasa.git "$RC/robocasa"
git -C "$RC/robocasa" checkout --detach 7bfc60c9d26c02506d4265cbe0e86b35e6e25d42
git clone https://github.com/ARISE-Initiative/robosuite.git "$RC/robosuite"
git -C "$RC/robosuite" checkout --detach 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
python3.11 -m venv "$RC/venv"
export RC_PY="$RC/venv/bin/python"
"$RC_PY" -m pip install numpy==2.2.5 numba==0.61.2 scipy==1.15.3 mujoco==3.3.1 \
  gymnasium==1.4.0 opencv-python-headless==4.12.0.88 pygame Pillow pyyaml pynput tqdm \
  termcolor imageio h5py lxml hidapi 'qpsolvers[quadprog]' pytest jsonschema msgpack
export ALPHA_GYM_ROBOCASA_PYTHONPATH="$RC/robocasa:$RC/robosuite"
export MUJOCO_GL=cgl  # macOS. On Linux with EGL use egl.
(
  export PYTHONPATH="$PWD:$ALPHA_GYM_ROBOCASA_PYTHONPATH"
  "$RC_PY" -m robosuite.scripts.setup_macros
  "$RC_PY" -m robocasa.scripts.setup_macros
  "$RC_PY" -m robocasa.scripts.download_kitchen_assets --type all
)
.venv/bin/python -m tools.replay_server --robocasa-python "$RC_PY"
```

### Repair an incomplete object library

A missing object category can cause the native sampler to fail with `Probabilities contain NaN`. For a complete install, include `objs_aigen` alongside `tex`, `fixtures_lw`, `objs_objaverse` and `objs_lw`. If the assets are already installed except for the six categories needed by the exploration smoke tests, the following repair extracts only those categories from the [pinned RoboCasa asset archive](https://huggingface.co/datasets/robocasa/robocasa-assets/blob/1b92c3d02ca4354984fec961357db0bff7b32166/aigen_objs.zip). The download is approximately 5.8 GB. Existing files are retained.

```bash
(
  set -e
  cd "$RC"
  curl -fSL --retry 3 -o aigen_objs.zip \
    https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/1b92c3d02ca4354984fec961357db0bff7b32166/aigen_objs.zip
  echo '1f88792322ccce79f775e88482626c324c6e07d002adf23320a124b72764dd19  aigen_objs.zip' | shasum -a 256 -c -
  unzip -n aigen_objs.zip 'aigen_objs/butter_stick/*' 'aigen_objs/cherry/*' \
    'aigen_objs/strawberry/*' 'aigen_objs/chili_pepper/*' 'aigen_objs/peanut_butter_jar/*' \
    'aigen_objs/sausage/*' -d robocasa/robocasa/models/assets/objects
)
```

Other tasks and seeds can require additional objects. Keep a consistent asset set for comparisons.

## Check the catalog and run native smoke tests

```bash
(
  export PYTHONPATH="$PWD:$ALPHA_GYM_ROBOCASA_PYTHONPATH"
  "$RC_PY" -m tools.generate_robocasa365_catalog --check
  ALPHA_GYM_TEST_ROBOCASA365=1 "$RC_PY" -m pytest -q tests/integration/test_robocasa365_native.py
)
```

The [RoboCasa license](../alpha_gym/catalog/data/ROBOCASA-LICENSE.txt) accompanies the extracted task metadata. The generator joins the pinned `docs/composite_tasks/task_attributes.json`, the dataset registry and the registered RoboSuite classes. Run without `--check` to regenerate the snapshot. The native suite checks group order, one reset, images and a control tick for all 48 exploration tasks on pretrain seed 0, plus repeated reset fingerprints for frozen and explicit `OpenDrawer` cases. These checks establish launch and control coverage for those cases. They do not evaluate task completion or exhaust the 31,700 generated scenarios.
