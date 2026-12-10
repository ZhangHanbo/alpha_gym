# alpha_gym

当前维护 **双 Franka Panda** 和 **双 Flexiv R1＋UMI3** 两套 PyBullet 环境。
任务规格、场景描述、Runtime V2、控制、数据和评测层保持分离。

## 可运行范围

| 环境 | 注册任务 | 能力与入口 |
|---|---|---|
| 双 Franka | `object_centric.causal_dual_franka_v1` | 双臂抓放、桌面接力、空中交接；`causal_dual_franka` |
| 双 Franka composition | 同一双臂 runtime 的组合任务集 | 多步语言程序、轨迹生成、数据验证、状态重放；`causal_dual_franka_composition` |
| 双 Flexiv R1＋UMI3 | `long_horizon.causal_dual_flexiv_t08_v1` | T08：盘／碗／杯整理、抽屉开关；PDDLStream＋Fast Downward＋MPlib |

注册表只有两个任务，均使用 `pybullet`。`franka` embodiment 是双臂场景中的单臂组件，没有单臂任务入口。
历史实验报告和已有数据保留；旧报告中的支持矩阵不代表当前代码范围。

## 安装

Python ≥ 3.10，CPU / PyBullet DIRECT 即可运行环境，不需要 GPU 渲染栈。

```bash
uv sync --frozen --extra dev --extra data --extra video --extra flexiv-rearrangement
uv run --frozen python -c "from alpha_gym.benchmarks import list_tasks; print(list_tasks())"
uv run --frozen pytest -q
```

基础安装仅需要 NumPy、PyYAML、PyBullet、Pillow。训练另装 `--extra learning`，重建视觉 LOD 另装 `--extra asset-build`。
T08 完整求解还需要锁定的 PDDLStream / Fast Downward 和经检查的物体碰撞资产，见 [安装说明](docs/SETUP.md)。

## 环境接口

```python
from alpha_gym.benchmarks import make
from alpha_gym.simulations.pybullet.action import hold_action

spec, env = make("object_centric.causal_dual_franka_v1", sim_kwargs_override={"seed": 0})
try:
    observation = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(hold_action().values)
    left = env.runtime.robot_state("left")
    right = env.runtime.robot_state("right")
    rgb = env.render(camera="base_0_rgb")
finally:
    env.close()
```

`make_runtime` 返回原生 `SimRuntimeV2`；`make` 返回已有的 `SimBackend` 适配器。
Franka 的场景不可变：不同 seed 构造不同 runtime；评测和采集入口已经按此处理。
默认 Franka 任务绑定左侧绿色中号方块到右侧目标区，任务也可通过 `set_task` 或 `reset(options={"task": ...})` 显式指定。

## 专用验收和数据链

```bash
uv run --frozen python -m tools.preflight_dual_franka --json
uv run --frozen python -m tools.validate_dual_franka --profile quick
uv run --frozen python -m examples.causal_dual_franka_closed_loop --seed 0
uv run --frozen alpha-gym-flexiv-t08 --output-dir artifacts/t08

uv run --frozen python -m tools.generate_dual_franka_composition \
  --output artifacts/composition_smoke --max-episodes 1 --train-replicas 1 --eval-replicas 1
uv run --frozen python -m tools.validate_dual_franka_composition \
  artifacts/composition_smoke --allow-partial
```

通用评测可用 `alpha-gym-eval --tasks all --episodes 1 --policy zero` 做接口检查。
零动作不代表任务专家；成功验收使用上述专用执行链。当前未声明的扰动会明确返回 unsupported。

## 本地回放面板

在仓库根目录运行 `python3 -m tools.replay_server`，然后打开 [127.0.0.1:8000](http://127.0.0.1:8000/)。
**Recordings** 默认浏览 `outputs/`。可以使用 **Choose folder** 浏览 `output/`、`artifacts/` 或其他目录，也可以直接打开单个 MP4 文件。

生成一段双 Franka 录像：

```bash
uv run --frozen --extra video python -m examples.causal_dual_franka_closed_loop \
  --seed 0 --output outputs/dual_franka_closed_loop.mp4
```

任务执行失败时也会保存录像和轨迹，命令会返回退出码 `2`。

**Live control** 可按机器人、环境和任务 ID 选择双 Franka、Franka composition、双 Flexiv T08 以及原有的 ManiSkill 场景。
PyBullet 任务支持双臂手动控制、重置和目标状态查看。手动检查 T08 场景只需基础依赖。

```bash
uv sync --frozen
python3 -m tools.replay_server
```

面板自动发现仓库的 `.venv`，也可以通过 `--benchmark-python` 指定 PyBullet 环境的 Python。
使用原有 ManiSkill 场景时，按照旧分支 README 安装 ManiSkill、Pillow 和对应仿真资产，并将旧分支检出到独立工作区。

```bash
git worktree add --detach .risegym/legacy-replay origin/wip/replay-272736d
python3 -m tools.replay_server --sim-python /path/to/maniskill/bin/python
```

也可以通过 `--sim-checkout` 指向已检出的旧分支。如果已有 `.risegym/sim-python` 启动脚本，服务器会自动发现它。

## 架构与文档

```text
TaskSpec / registry ──→ RuntimeFactory ──→ SimRuntimeV2
SceneSpec / assets ──────────────────────→ PyBullet world
policy / expert ──→ ActionCommand ──→ controller / contacts / safety
SimBackend facade ──→ evaluation / rollout / dataset / BC
```

- [环境与依赖安装](docs/SETUP.md)
- [SceneSpec 与 runtime 边界](docs/SCENE_SPEC.md)
- [评测协议](docs/EVAL_PROTOCOL.md)
- [任务分类](docs/TAXONOMY.md)
- [数据格式](docs/DATA_FORMAT.md)
- [外部依赖和资产](docs/REPO_INTEGRATION.md)
