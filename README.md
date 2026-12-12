# alpha_gym

当前维护 **双 Franka Panda** 和 **双 Flexiv R1＋UMI3** 两套 PyBullet 环境。
任务规格、场景描述、Runtime V2、控制、数据和评测层保持分离。

2026-10-07 公平性修复引入明确的位置／速度电机命令与数据 v2；旧 test 集已用于开发。
严格成功／安全门槛下，部分历史专家回归尚未通过，当前不能冻结为研究 benchmark。
使用及兼容范围见 [控制与评测契约](docs/CONTROL_AND_EVALUATION_CONTRACT.md)。

## 可运行范围

| 环境 | 注册任务 | 能力与入口 |
|---|---|---|
| 双 Franka | `object_centric.franka_dual_pnp_v1` | 双臂抓放、桌面接力、空中交接；`franka_dual_pnp` |
| 双 Franka composition | 同一双臂 runtime 的组合任务集 | 多步语言程序、轨迹生成、数据验证、状态重放；`franka_dual_pnp_compose` |
| 双 Flexiv R1＋UMI3 | `long_horizon.flexiv_rearrange_v1` | T08 整理盘、碗和杯子并操作抽屉。`flexiv_rearrange` 使用 PDDLStream＋Fast Downward＋MPlib |

默认注册表有两个任务，均使用 `pybullet`。`franka` embodiment 是双臂场景中的单臂组件，没有单臂任务入口。
历史实验报告和已有数据保留；旧报告中的支持矩阵不代表当前代码范围。

Isaac 的 CPU PhysX 动作执行和 RTX 渲染位于 `alpha_gym.simulations.isaac`，RPC 位于 `alpha_gym.remote`。
SAPIEN 目前只有独立引擎验证，尚无这两个任务的适配器。
具体范围见 [仿真支持矩阵](docs/SIMULATION_SUPPORT.md)，不能将引擎可运行视为任务已支持。

MobilePush 提供独立启用的 Isaac/OmniGibson 环境和原始 v1 benchmark。通过既有 `make`、Runtime V2 或 RemoteSim 接口发送 Autolife 关节和底盘目标。安装、动作和终态评价见 [MobilePush](docs/MOBILE_PUSH.md)。

## 安装

Python ≥ 3.10，CPU / PyBullet DIRECT 即可运行环境，不需要 GPU 渲染栈。

```bash
uv sync --frozen --extra dev --extra data --extra video --extra flexiv-rearrangement
uv run --frozen python -c "from alpha_gym.benchmarks import list_tasks; print(list_tasks())"
uv run --frozen pytest -q
```

基础安装依赖 NumPy、PyYAML 和 Pillow。运行本地 PyBullet 环境用 `--extra pybullet`；`dev` 已包含该依赖。训练另装 `--extra learning`，重建视觉 LOD 另装 `--extra asset-build`。
T08 完整求解还需要锁定的 PDDLStream / Fast Downward 和经检查的物体碰撞资产，见 [安装说明](docs/SETUP.md)。

Ubuntu 和 Windows 使用同一个 `alpha_gym` wheel。策略端安装 `[remote]` 后，通过 `alpha_gym.remote` 连接仿真主机。Windows Isaac 和 Ubuntu MobilePush 主机的启动脚本位于 `tools/`。 [远程部署](docs/SETUP.md#one-wheel-for-ubuntu-and-windows)

## 环境接口

面向 policy 和 agent 的统一入口是 `alpha_gym.make_env()`。Playground 包含 Franka、Flexiv 和 Autolife 的自由操作与任务预设。公开 benchmark 入口包含 LIBERO-Pro 和 BEHAVIOR-1K R1Pro。各环境共享 `reset`、`step`、`render` 和 `close`，动作格式由 `env.action_spec` 声明。参见 [环境与任务预设指南](docs/ENVIRONMENTS.md)。

```python
from alpha_gym.benchmarks import make
from alpha_gym.simulations.pybullet.action import hold_action

spec, env = make("object_centric.franka_dual_pnp_v1", sim_kwargs_override={"seed": 0})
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
uv run --frozen python -m tools.preflight_franka_dual_pnp --json
uv run --frozen python -m tools.validate_franka_dual_pnp --profile quick
uv run --frozen python -m tools.examples.franka_dual_pnp_closed_loop --seed 0
uv run --frozen --extra pybullet --extra video alpha-gym-franka-dual-pnp-video --output artifacts/franka_dual_pnp.mp4
uv run --frozen alpha-gym-flexiv-rearrange --output-dir artifacts/t08

uv run --frozen python -m tools.generate_franka_dual_pnp_compose \
  --output artifacts/composition_smoke --max-episodes 1 --train-replicas 1 --eval-replicas 1
uv run --frozen --extra learning python -m tools.validate_franka_dual_pnp_compose \
  artifacts/composition_smoke --allow-partial
```

通用评测可用 `alpha-gym-eval --tasks all --episodes 1 --policy zero` 做接口检查。
零动作不代表任务专家；成功验收使用上述专用执行链。当前未声明的扰动会明确返回 unsupported。

## 本地回放面板

启动下面任一配置后，打开 [127.0.0.1:8000](http://127.0.0.1:8000/)。如果只需要 **Recordings**，在仓库根目录用 Python 3.10 或更新版本运行 `python3 -m tools.replay_server` 即可。
**Recordings** 默认浏览 `outputs/`。可以使用 **Choose folder** 浏览 `output/`、`artifacts/` 或其他目录，也可以直接打开单个 MP4 文件。

生成一段双 Franka 录像：

```bash
uv run --frozen --extra pybullet --extra video python -m tools.examples.franka_dual_pnp_closed_loop \
  --seed 0 --output outputs/dual_franka_closed_loop.mp4
```

任务执行失败时也会保存录像和轨迹，命令会返回退出码 `2`。

**Live control** 可选择 `alpha_gym` 注册的 Franka、Flexiv 和 Autolife playground、LIBERO-Pro、BEHAVIOR-1K，以及原有的 PyBullet 和 ManiSkill 场景。面板显示任务指令、相机和原生回合结果，支持按机器人的动作契约使用键盘或直接提交动作向量。手动检查 T08 只需安装 `pybullet` extra。

```bash
uv sync --frozen --extra pybullet
.venv/bin/python -m tools.replay_server
```

面板自动发现仓库的 `.venv`，也可以通过 `--benchmark-python` 或 `ALPHA_GYM_BENCHMARK_PYTHON` 指定 PyBullet 环境的 Python。
LIBERO-Pro 使用独立的 Python launcher，Autolife 和 BEHAVIOR-1K 连接已经启动的 RemoteSim worker。参见 [面板配置与操作](docs/ENVIRONMENTS.md#live-control-dashboard)。

ManiSkill 场景需要支持 SAPIEN Vulkan 渲染的 Linux 环境。Uplook 需要 YCB 资产，Fetch 需要 ReplicaCAD 资产；仅使用 Franka tabletop 时可跳过这两项下载。

```bash
uv sync --locked --extra pybullet --extra maniskill-replay
.venv/bin/python -m mani_skill.utils.download_asset ycb
.venv/bin/python -m mani_skill.utils.download_asset ReplicaCAD
.venv/bin/python -m tools.replay_server
```

回放使用随包安装的 ManiSkill worker。可以通过 `--sim-python` 或 `ALPHA_GYM_SIM_PYTHON` 指定装有此 extra 的 Python。服务器也会查找仓库下的 `.alpha_gym/sim-python` 启动脚本。

内置 ManiSkill worker 默认使用 GPU 渲染。若已配置兼容的 Vulkan 软件驱动，可设置 `ALPHA_GYM_REPLAY_RENDER_BACKEND=cpu`。

验证三个实时场景的渲染、控制和重置：

```bash
ALPHA_GYM_TEST_MANISKILL_REPLAY=1 uv run --locked --extra maniskill-replay --with pytest \
  pytest -q tests/integration/test_maniskill_replay_native.py
```

## 架构与文档

```text
TaskSpec / registry ──→ RuntimeFactory ──→ SimRuntimeV2
SceneSpec / assets ──────────────────────→ PyBullet world
policy / expert ──→ ActionCommand ──→ controller / contacts / safety
SimBackend facade ──→ evaluation / rollout / dataset / BC
```

- [仿真支持矩阵](docs/SIMULATION_SUPPORT.md)
- [环境与依赖安装](docs/SETUP.md)
- [SceneSpec 与 runtime 边界](docs/SCENE_SPEC.md)
- [评测协议](docs/EVAL_PROTOCOL.md)
- [任务分类](docs/TAXONOMY.md)
- [数据格式](docs/DATA_FORMAT.md)
- [外部依赖和资产](docs/REPO_INTEGRATION.md)
