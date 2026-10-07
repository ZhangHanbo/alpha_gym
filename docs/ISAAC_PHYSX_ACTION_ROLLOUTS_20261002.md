# 双 Franka 原训练动作的 Isaac PhysX 实跑与视频记录

日期：2026-10-02。执行平台：Windows 原生 Isaac Sim 5.1.0，CPU PhysX，RTX 5090 / D3D12 渲染；WSL 发起和核验。

已完整处理同一批 **10 条原训练动作序列，27,380 个控制步，328,560 个真实 PhysX 子步**；输出 **27,390 帧、20 fps、22 分 49.5 秒** MP4。10/10 运行完整性与视频全量解码通过。

**放置检查：5/30 个物体通过；0/10 条轨迹的三个物体全部通过。** 这组数量是下文定义的放置端点检查，不是原 benchmark 完整认证成功率。未将失败视频替换成状态回放。

## 执行方式

每条轨迹仅在开始时恢复一次原记录的机器人关节位置/速度、夹爪宽度以及物体位姿/速度。其后读取原 NPZ 的 `executed_action[t]`，每臂 7 维，共 14 维：世界坐标平移增量、世界旋转向量增量、夹爪总宽度。旋转按左乘组合。

逆运动学以当前 PhysX 实测关节状态为起点，使用同一 Panda URDF 的正运动学和解析世界坐标雅可比，求局部阻尼最小二乘解。位置/方向容差为 0.012 m / 0.15 rad；沿用原关节限位和 `0.82 × URDF 最大关节速度 / 20 Hz` 的每步限速。双臂目标和夹爪宽度在 12 个子步中线性插值，通过 `ArticulationAction` 设置电机目标，再调用 `world.step(render=False)` 推进真实 PhysX。

全批有 **295 个动作步**因逆运动学残差超限而对双臂采用保持命令，这些步仍推进 12 个物理子步，逐步 IK 报告可查。输出 NPZ 的 `executed_action` 保留的是 **PyBullet 数据中的原同名输入字段**，实际 PhysX 关节驱动目标在 `motor_target_qpos`；不能把拒绝后的保持动作说成已实现原末端增量。

后续原始状态只用于计算误差，不进入电机目标，也不用于纠正/吸附/固定物体。没有逐帧 `set_joint_positions`、物体位姿恢复、路径补帧或抓取附着约束。抓取、搬运、碰撞和掉落均来自本次接触物理。

这次为离线动作序列的独立执行脚本；没有扩展原 5 个同步 RPC，也未引入策略推理服务、ROS 或新的训练流程。

## 场景和物理参数

沿用上次校验过的同一原始训练数据和冻结 SceneSpec。原数据集与输入 NPZ 未修改，SHA-256 逐条校验。

| 项目 | 本次配置 |
|---|---|
| 机器人 | 原 Panda URDF，经 Isaac 官方 URDF 导入；双底座 x=−0.67/+0.67 m，右臂绕 Z 旋转 180° |
| 桌面 | 1.34 × 1.16 × 0.036 m，表面 z=0，启用静态碰撞 |
| 九个方块 | 沿用各条原记录的尺寸、质量、颜色和初始状态；启用动态刚体与碰撞 |
| 物理 | `device=cpu`、GPU dynamics=false；重力 −9.81 m/s²；240 Hz |
| 求解器 | PhysX TGS；位置迭代 150，速度迭代 8；自碰撞开启，碰撞接触偏移 0.001 m |
| 控制 | 20 Hz，每步 12 个物理子步；双臂动作同步 |
| 机械臂驱动 | stiffness=1,000,000，damping=3,000；URDF 力矩上限 [87,87,87,87,12,12,12] Nm |
| 手指驱动 | stiffness=100,000，damping=100；每根手指 20 N 上限 |
| 摩擦 | 桌面 0.9、方块 1.2、手指 2.0；PhysX 静/动摩擦均取该值、multiply 合成，恢复系数 0 |
| 相机 | 原俯视 384×288 / 50°，双腕 288×384 / 145° 等距鱼眼映射，原安装位置 |
| 视频 | 1088×464 三路拼接，H.264 / yuv420p / 20 fps；原速完整轨迹 |

夹爪初始状态按原记录的总宽度对称分配到两指，各为 width/2；源数据不含逐指速度，逐指初速度设为 0。两指在 PhysX 中独立同目标驱动，未复现原 PyBullet 的额外 JOINT_GEAR 同步约束。物理求解器、关节驱动和摩擦模型并非跨引擎参数一一等价：PyBullet 的 positionGain/velocityGain、ERP、spinning/rolling friction 没有被宣称已等价标定。Isaac 导入器使用其碰撞网格处理；原 PyBullet 的预测碰撞 supervisor 没有迁移为同一算法，本次是原已筛选动作的 PhysX 执行。

驱动参数经过短探针校准后固定用于全部十条：初始偏软配置的前 100 步末端偏差约 24/14 cm；最终配置同一时刻约 6.6/2.9 mm。400 步探针中发生真实抓取，方块中心从约 0.034 m 抬升到约 0.273 m。该校准仅验证基本可用性，不代表跨引擎任务成功率标定。

## 十条运行结果

| 轨迹 | 动作步 | 物理子步 | 原速秒数 | 放置通过 | IK 保持步 | 完整 MP4 |
|---|---:|---:|---:|---:|---:|---|
| train_atomic_00_r00 | 3,066 | 36,792 | 153.35 | 1/3 | 36 | [视频](https://sii-czxy.feishu.cn/file/D6qIbS7VBoi77Xx5PX2crEQ6nef) |
| train_atomic_01_r00 | 2,695 | 32,340 | 134.80 | 0/3 | 55 | [视频](https://sii-czxy.feishu.cn/file/Gkq5b4XUno6DxLx0jVscILinniT) |
| train_atomic_02_r00 | 3,242 | 38,904 | 162.15 | 0/3 | 182 | [视频](https://sii-czxy.feishu.cn/file/HuKVb4liGoWUG9xXQ75cCBZ9n7e) |
| train_atomic_03_r00 | 2,505 | 30,060 | 125.30 | 1/3 | 0 | [视频](https://sii-czxy.feishu.cn/file/L8oQb7miBo3MTrx22h9cs5jjnTg) |
| train_atomic_04_r00 | 3,221 | 38,652 | 161.10 | 1/3 | 0 | [视频](https://sii-czxy.feishu.cn/file/Cq1Ubs2kkoFLOBxBn62cGlB5nRg) |
| train_atomic_05_r00 | 2,569 | 30,828 | 128.50 | 1/3 | 0 | [视频](https://sii-czxy.feishu.cn/file/EQVQb77rSoqSWgxKFyGc59Zmnne) |
| train_atomic_06_r00 | 2,378 | 28,536 | 118.95 | 0/3 | 14 | [视频](https://sii-czxy.feishu.cn/file/CfuMb8TGaoT9RcxYDpucugfRn9g) |
| train_atomic_07_r00 | 3,125 | 37,500 | 156.30 | 0/3 | 0 | [视频](https://sii-czxy.feishu.cn/file/ArXubd4Y3oystzx7tWeckXH8nOd) |
| train_atomic_08_r00 | 2,579 | 30,948 | 129.00 | 0/3 | 3 | [视频](https://sii-czxy.feishu.cn/file/PVLDbNcKiotzIzxHF0NcuGojnue) |
| train_atomic_09_r00 | 2,000 | 24,000 | 100.05 | 1/3 | 5 | [视频](https://sii-czxy.feishu.cn/file/JlW3bZxQ3oAex3xy0NwcKAlRnAg) |

## 偏差与检查定义

每个原语段落以原数据 `segment_labels.jsonl` 的 `action_end` 为检查时刻，物体和目标槽位保持原标签。报告两个检查：原数据的水平无穷范数误差 ≤0.10 m；另要求高度误差 ≤0.03 m、物体线速度 <0.02 m/s 的“桌面放置检查”。上表统计后者。没有复刻完整的碰撞/接触历史、非目标物体扰动及语义顺序验收，因此不将端点数量包装成原 benchmark 成功率。

本批 **5400** 个动作来自原专家关节 waypoint 的实际末端状态差分；原数据导出后未保留那些内部完整关节目标。其余动作也来自原专家当时基于 PyBullet 状态的反馈决策。本次固定读取旧动作序列，属于开环重执行：控制器与接触误差不会触发原专家重新规划，偏差会累积，后续抓取可能落空。

逆运动学分支、驱动响应和接触模型均可能影响轨迹；本次没有做因果消融，不能把某一具体失败全部归因于某个单一因素。真实的抓取/放置偏差、IK 保持和失败片段已保留在 MP4 和 `physx_trajectory.npz`。

## 完整性证据

- 所有 NPZ 初始关节/速度、物体位姿/速度与来源在 2e−6 容差内一致；输入动作数组逐元素一致、输入哈希未变。
- 每步严格 12 个子步，累计 328,560 步；仿真时间与动作数/20 一致；全量状态有限。
- 每次拍摄检查物理时钟不变；抽检 288 帧的九个物体及手部/末端 USD 渲染位置，对比原生 PhysX 读数，最大位置误差 1.11e-16 m。
- 全程 PhysX 实测关节角重算 URDF 正运动学，与引擎末端位置直接读数比较，最大误差 6.42e-07 m。
- 首条第 10–19 帧的九个静置方块，测得法向支撑力与各自 mg 的最大相对误差约 0.017%；详见 static_contact_check.json。
- 10/10 MP4 全量解码通过，实读帧数均为动作数+1，20 fps；逐帧记录包含物理步号、仿真时间和原始 RGB 哈希。
- 独立 CPU 校验 4 项通过：双底座雅可比与数值差分、世界坐标增量组合、不可达动作保持，以及既有 URDF FK 对照测试。它们是软件测试；真实 PhysX 证据来自上述 Windows 实跑。

初始 URDF 空 visual 引用和 Replicator 资产等待上限有警告；完整图像、位置对齐和解码均以实际输出验证。Kit 可能在异常后仍退出码 0，因此验收还强制要求完整结果文件、步数和视频检查，未只看进程退出码。

## 文件与复现

本地目录：`artifacts/isaac_physx_actions_20261002/`。`delivery/` 为十个原速视频、10 倍速总览、误差图、最终画面拼图、验证清单和 ZIP；`videos/` 包含各条实际状态、驱动目标、IK 结果、逐帧记录和物理配置；`probe1` 至 `probe7` 留存开发探针及失败诊断，不属于最终十条。

Windows PowerShell，仓库根目录：

```powershell
0..9 | ForEach-Object {
    .\integrations\isaac\physx_dataset_actions.ps1 -Episode $_ -Output artifacts/physx_actions_reproduction
}
```

WSL 校验：

```bash
.venv/bin/python -m integrations.isaac.evaluate_action_rollouts --output artifacts/physx_actions_reproduction
.venv/bin/pytest -q tests/remote/test_isaac_cartesian_controller.py tests/remote/test_isaac_replay.py
```

所需原始输入由 `integrations.isaac.replay_data` 准备，使用已存在的 `artifacts/isaac_dataset_replay_20261002/inputs`。运行控制只使用其中的初始状态和原动作；没有读取 `link_poses.npz` 来驱动机器人。

关键实现：`cartesian_controller.py`、`physx_dataset_actions.py/.ps1`、`evaluate_action_rollouts.py`。复用 `render_dataset_replay.py` 的原场景外观、相机和像素投影助手；PhysX 子类重写机器人构建，保留动态关节/刚体，并执行物理步进。

接口依据：[Isaac 5.1 关节控制器](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/robot_simulation/articulation_controller.html)、[PhysX 107.3 关节驱动](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/joints.html)、[PhysX 107.3 状态发布 API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html)。

[10 倍速总览](https://sii-czxy.feishu.cn/file/DM3Vb78cIog0RixzQXncmQBcnIg)
[末端误差曲线](https://sii-czxy.feishu.cn/file/O5fXbTf2EoNeivxS9EKcyMcjneb)
[十条最终画面](https://sii-czxy.feishu.cn/file/HawWbIZZBoGhMSxYqZmc9qXvnJe)
