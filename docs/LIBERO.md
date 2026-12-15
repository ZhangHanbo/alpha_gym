# LIBERO in Alpha Gym

Choose **LIBERO Classic** for the original tasks. Choose **LIBERO-Pro** to test changes in position, task, object or language. Both catalogs work offline. Each task has 50 saved initial states numbered 0 through 49.

| Protocol | Suites | Tasks | Saved cases |
| --- | --- | ---: | ---: |
| `libero_classic/v1` | Spatial, Object, Goal, 10, 90 | 130 | 6,500 |
| `libero_pro/v1` | Spatial, Object, Goal, 10 × four perturbations | 160 | 8,000 |

## Find a case

```python
from alpha_gym import list_tasks, list_instances

tasks = list_tasks("libero_pro/v1", suite="goal", perturbation="task")
assert tasks[0] == "libero_goal_task/0"
instances = list_instances("libero_pro/v1", task=tasks[0])
assert instances == list(range(50))
```

Task indices follow upstream's default order within each suite. Classic uses the native instruction, for example `libero_spatial/0`. Pro reads the instruction from the task's BDDL file and checks it against the running simulator. For example, `libero_goal_task/0` asks to open the **bottom** drawer although its filename mentions the middle drawer. Use the full task ID and instance for reproducibility. Instructions can repeat across scenes.

| Pro filter | Native suffix | Example |
| --- | --- | --- |
| `position` | `swap` | `libero_goal_swap/0` |
| `task` | `task` | `libero_goal_task/0` |
| `object` | `object` | `libero_goal_object/0` |
| `language` | `lan` | `libero_goal_lan/0` |

Pro covers static perturbations with both BDDL files and saved states in the pinned release. Upstream environment perturbations without these assets are excluded. The optional seeded Pro reset samples a new scene. Omit the saved instance when using it through `benchmark.libero_pro` with `init_mode="seeded"`.

## Install and run

Run either installer from the repository root with Git and uv available. Each creates its own Python 3.11 runtime, source tree, path configuration and launcher. An optional first argument changes its installation directory. Keep the two directories separate because the packages share import names and require different MuJoCo versions.

```sh
tools/libero_classic/install.sh
tools/libero_pro/install.sh
CLASSIC="$PWD/outputs/libero-classic-runtime/alpha-gym-libero-classic-python"
PRO="$PWD/outputs/libero-pro-runtime/alpha-gym-libero-python"
```

Use the matching launcher for simulation. To run Classic, substitute `"$CLASSIC"`, `libero_classic/v1` and `libero_goal/0` in this example.

```sh
"$PRO" - <<'PY'
from alpha_gym import make_env, preflight

options = dict(task="libero_goal_task/0", instance=49)
print(preflight("libero_pro/v1", **options))
with make_env("libero_pro/v1", **options) as env:
    obs, info = env.reset(seed=0)
    print(obs["instruction"], info["instance"])
    obs, reward, terminated, truncated, info = env.step([0, 0, 0, 0, 0, 0, -1])
    print(reward, terminated, truncated, env.render()["rgb"].shape)
PY
```

Both adapters accept seven control values at 20 Hz for Cartesian translation, rotation and gripper. The control step starts at zero after settling. The step limits are 220 for Spatial, 280 for Object, 300 for Goal, 520 for 10 and 400 for 90.

## Verify the catalog

The manifests include source revisions, runtime versions, BDDL and state-file SHA-256 hashes. Preflight checks the selected files before loading a saved state. To verify every task and state table against the installed runtimes, run

```sh
"$CLASSIC" -m tools.libero_catalog classic --check
"$PRO" -m tools.libero_catalog pro --check
```

Omit `--check` to regenerate a manifest when deliberately updating a pin. The optional native smoke tests in `tests/integration/test_libero_catalog_native.py` use instance 49 of the first task in each suite. Run pytest inside the corresponding runtime with `ALPHA_GYM_TEST_LIBERO_CLASSIC=1` or `ALPHA_GYM_TEST_LIBERO_PRO=1`.

The catalogs derive from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c) and [LIBERO-Pro](https://github.com/uynitsuj/LIBERO-PRO/tree/47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a) under the [upstream MIT license](../alpha_gym/catalog/data/LIBERO-LICENSE.txt).
