# Franka 控制、数据与评测契约

适用：2026-10-07 公平性修复后的 PyBullet 双 Franka。旧 Cartesian 14D 入口仍可用于已有客户端；新增训练数据使用下述明确的电机命令。

## 控制接口

位置控制和速度控制共用 `ActionCommand → DualFrankaSupervisor → actuator`，专家也必须走此路径。

| 契约 | 每臂布局 | 真实底层执行 |
|---|---|---|
| `dual_franka_joint_position_width_force_v1` | 7 个关节位置 rad、绝对夹爪宽度 m、每指力上限 N | Bullet `POSITION_CONTROL`，12 个物理子步内插目标 |
| `dual_franka_joint_velocity_width_force_v1` | 7 个关节速度 rad/s、绝对夹爪宽度 m、每指力上限 N | Bullet `VELOCITY_CONTROL`，每个子步保持速度参考 |

双臂顺序固定为 left、right，总计 18 维；单个请求两臂使用同一模式。夹爪始终是宽度伺服，力是上限而非实测接触力。控制器校验有限值、关节范围、速度、力限制、夹爪速度和碰撞路径。位置目标超限会饱和并记录 `JOINT_LIMIT_CLIPPED`；速度目标限幅不会强迫超速恢复。位置与速度命令不能当作相同标签混合训练。

```python
import numpy as np
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.simulations.controllers import JointTarget, joint_command

with CausalDualFrankaEnv() as env:
    env.reset()
    position = joint_command({
        name: JointTarget("position", env.robot_state(name).qpos, .08, 20.)
        for name in env.robot_names
    })
    result = env.step(position)
    velocity = joint_command({
        name: JointTarget("velocity", np.zeros(7), .08, 20.)
        for name in env.robot_names
    })
    result = env.step(velocity)
```

Cartesian 适配层将位姿目标转换为位置伺服命令。新 `dual_franka_world_delta_rotvec_width_force_v1` 是每臂 8 维的位姿增量＋宽度＋显式力限制；旧 14D 输入使用配置中的默认力。训练和回放记录最终实际下发的关节命令，不把 Cartesian 位姿差称为等价命令。

远程服务可固定控制模式：

```bash
python -m alpha_gym.remote.pybullet_server --control-mode position --port 50051
python -m alpha_gym.remote.pybullet_server --control-mode velocity --port 50051
```

客户端根据 `Describe.action` 中的 contract、frame、dim 和单位构造输入。两种模式已验证 PyBullet 独立进程 TCP 与本地执行一致。Flexiv 和 Isaac 的既有接口不据此自动获得这些能力。

2026-10-08 新增 Isaac 双 Franka 18D 位置诊断入口：Windows 使用 `launch_windows.ps1 -PositionForce -Horizon 320`。它复用动作布局和限幅语义，在真实 PhysX 中执行位置目标并读回电机目标与力上限；`Describe` 明确声明不提供速度控制、碰撞监督和任务成功判定。原有 Isaac 16D 入口保持不变。WSL 客户端测试确认通信、执行、预算和同引擎回放有效，但动态关节 RMS **0.021005 rad > 0.020 rad**，整体验收未通过；不能据此声称位置性能或接触任务已验收。详见 [Isaac 位置控制报告](ISAAC_POSITION_CONTROL_ACCEPTANCE_20261008.md)。

## 时间、终止和碰撞

- 默认 240 Hz 物理、20 Hz 控制，所有恢复、停靠、开合夹爪和回 home 都消耗同一控制预算。
- 到达预算的那个动作可以执行，结果为 `truncated=True`；之后的动作在执行前被拒绝。安全违规后同样停止交互。
- 单任务成功返回 `terminated=True`，之后需 reset 或开始明确的新子任务。composition 显式设置 `terminate_on_success=False`，子目标成功记入 info，整条程序仍共用预算。
- 成功需要 XY 到位、接触支撑面且高度正确、与机器人释放、线速度／角速度足够小，并连续 5 个不同控制步成立；不能通过重复调用成功查询累积计数。
- 抓取稳定计数采样每个实际物理子步；对同一状态的重复读取不增加稳定时长。
- 默认允许目标指尖接触的求解器穿透容差是 2 mm；其他机器人接触的数值容差是 10 μm。掌部不存在原先 21 mm 的特例。容差属于协议参数，不代表理想的零穿透物理。
- 每个物理子步记录原始最深接触、目标指尖最深接触、违反策略的最深接触和违规步数；任何实际违规会使当前 episode 失败。支撑接触、目标抓取接触及机器人基座安装接触的分类在配置和代码中明确。

## 数据 v2

新格式：`causal_pybullet_dual_franka_composition_v2.0_sharded`；新的 corrective recipe：`franka_corrective_v8`。

- `requested_action` 保留原请求，固定填充到 18 维；`requested_action_dim` 和 `requested_action_contract` 指明有效维度及语义。
- `executed_action` 是 float64 的实际电机目标；`executed_action_contract` 指明位置或速度。每个动作是 7 个关节目标＋宽度＋力限制 × 2 臂。
- `realized_cartesian_motion` 是测得的位姿变化，属于审计观测，禁止解释为下发动作。
- `motor_joint_target` 的单位由同一步的 contract 决定；夹爪目标、力上限另存。状态有 T+1 帧，命令有 T 条。
- proprioception 为每臂 7 个关节位置＋1 个夹爪宽度，总计 16 维。
- H16 样本不跨子任务、路径阶段或控制模式；训练用 float32 标签，物理回放应使用原始 float64 轨迹命令。
- 离线成功审核复用在线的高度、支撑、释放与连续稳定判定；不是仅检查终点 XY。

旧 v1/v6/v7 轨迹原封保留，可用于审计和状态渲染。旧的事后位姿差标签不能无损修复成原始电机命令；默认训练加载器拒绝旧格式。现有 Isaac legacy Cartesian 回放明确拒绝新 18D 数据，避免将其按旧 14D 解释；新的 Isaac 18D 诊断入口已实测，但不等于完成训练数据的接触任务迁移。

```python
from pathlib import Path
from alpha_gym.benchmarks.causal_dual_franka_composition.loader import (
    DualFrankaSampleDataset, assert_disjoint,
)
train = DualFrankaSampleDataset(Path("data_v2"), split="train")
dev = DualFrankaSampleDataset(Path("data_v2"), split="test_id")
assert_disjoint(train, dev)
# 历史 test_id 已被用于开发，dev 的命名是有意的。
```

不带 split 会报错；全量审计必须显式 `audit_all=True`。同一 Parquet row group 内也逐行过滤，并检查 sample 与 episode 的 split 一致。返回 split/episode_id 供审计，它们不进入 `policy_input`。

训练／评测 episode 身份及轨迹／初始状态指纹不得重叠；不同目录应调用 `assert_disjoint`。训练归一化仅从 train 拟合。常量维度保留真实标准差 0，归一化 scale 使用 1，并显式记录 constant_dimensions。

默认 history 为空。`teacher_forcing=True` 仅允许 train，表示人工／专家历史监督条件，不能作为自主评测成绩。多控制模式数据需显式选择 `action_contract`，防止把 rad 和 rad/s 当成同一回归目标。

## 评测隔离与冻结

历史 258 个组合用例已经参与控制器开发，只能解释为 development regression；历史 split 名为兼容旧数据保留。oracle 从结构化任务和场景真值作决策，其成绩不证明视觉或语言泛化。

`causal_dual_franka.evaluation.evaluate_policy` 只把图像、关节 proprioception 和原始指令交给策略，无专家恢复或教师历史；预算与控制器共用。这个 Python 边界面向可信策略代码，不是恶意代码的安全沙箱。

冻结、单次运行、失败保存的物理评测入口：

```bash
python -m alpha_gym.benchmarks.causal_dual_franka.evaluation freeze \
  --protocol artifacts/protocol.json --seeds 7502101 7502102 7502103
python -m alpha_gym.benchmarks.causal_dual_franka.evaluation run \
  --protocol artifacts/protocol.json --output artifacts/results.json
```

这些 seed 已在本次验收使用，后续若据此修改控制器，应转为开发用例，不能再次声称未见评测。
协议锁定源码哈希、物理配置、引擎／NumPy 版本、机器人 URDF 哈希、场景 seed、方向、预算和每例一次尝试。源码或协议变化拒绝执行；已有结果拒绝覆盖；失败和异常与成功一起保留。新 seed 测的是 oracle 的物理鲁棒性，不等价于保留新语义任务族的 OOD 实验。

本轮没有训练或验收新的 VLA／BC 模型，历史数据污染不能靠这次代码修复被追溯消除。

## 代码边界

- `simulations/controllers.py`：位置／速度命令与限幅逻辑。
- `simulations/pybullet/supervisor.py`：统一安全检查、执行和物理步观测。
- `simulations/pybullet/collision.py`：预测净距与真实接触统计。
- `benchmarks/placement.py`：在线／离线共同的放置谓词。
- `causal_dual_franka/{expert,motion,release,handover,manipulation}.py`：任务、运动、释放、交接和类型化协作边界。
- `causal_dual_franka/evaluation.py`：冻结和评测入口，业务逻辑不放在一次性脚本中。

接口依据：[Bullet 控制模式文档](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html)、[Gymnasium 时间限制语义](https://gymnasium.farama.org/v0.26.3/tutorials/handling_time_limits/)。具体容差是本项目显式配置，不冒称外部标准。
