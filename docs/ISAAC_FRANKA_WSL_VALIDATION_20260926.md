# Isaac Franka 原型与 WSL 软件层验证

日期：2026-09-26。**状态：原型源码和 WSL 软件层验证完成；真实 Isaac 物理、RTX 相机、Windows↔WSL 端到端验收尚未运行。**

本轮按用户指示读取审阅意见，依据 Isaac 官方文档复刻单 Franka 验证场景的源码，在本地 WSL 验证接口；等待 Windows 的 BEHAVIOR-1K 安装完成后进行真实运行。本报告中的 engine double 是显式测试替身，不是 Isaac，也不产生真实模拟图像。

## 1. 版本与场景

暂锁定 **Isaac Sim 5.1.0 / Python 3.11**：BEHAVIOR 官方安装页当前推荐 v3.9.3，该版本 Windows setup.ps1 使用 Isaac 5.1.0 和 Python 3.11。这是对齐 BEHAVIOR 的兼容性选择，并非声称 5.1 是最新 NVIDIA 版本；5.1 文档已标记停止支持。Windows 实际安装版本仍须核对。

- [BEHAVIOR 官方安装](https://behavior.stanford.edu/getting_started/installation.html)
- [BEHAVIOR v3.9.3 Windows 安装源码](https://github.com/StanfordVL/BEHAVIOR-1K/blob/v3.9.3/setup.ps1)
- [Isaac 5.1 官方 Franka 教程](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/core_api_tutorials/tutorial_core_adding_manipulator.html)
- [Isaac 5.1 Camera Sensors](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html)

场景 `diagnostic.isaac_franka_cube_v1` 包含一个官方 Franka Panda、一个动态方块、地面、灯光和固定 320×240 RGB-D 相机。seed=0 的方块初始位置为 (0.3, 0.3, 0.3) m、边长 0.0515 m；其他 seed 对初始 xy 作确定性小幅随机化。初始方块随后应真实受重力落下。

动作契约 `franka_joint_position_width_m_v1` 是 **7 个绝对关节位置（rad）+ 夹爪总宽度（m）**，frame 为 joint。每个控制步执行 12 次 1/240 s 的物理子步。仅单环境，先使用 NumPy/CPU 物理路径和 Isaac 渲染；不增加向量化环境或训练链路。

这不是现有双 Franka benchmark 的任务迁移，不包含官方 pick-and-place 控制器或成功判据；reward 固定为诊断值 0，并明确 `task_success=null`。它直接使用原生 Isaac Sim，不导入 OmniGibson；在 BEHAVIOR 的 Python 环境能运行 Franka，不等于已经适配 BEHAVIOR 任务。

## 2. 对审阅意见的处理

| 审阅项 | 核实与处理 |
|---|---|
| Isaac 没有实现 | 本轮新增 source-only `integrations/isaac/`。此前只声称 PyBullet 完成仍然正确；新代码尚未经过 Isaac 实机验证。无需为单场景恢复所有历史 SceneSpec 解释器。 |
| batch 是阻塞项 | 当前明确目标是单环境远程控制，batch 不进入本次范围。协议 v1 确有单动作/单 episode 限制，但这不妨碍单 Franka；不能据此断言 Isaac 单环境必然更慢，性能需要实测。 |
| Reset 重建不适合 Isaac | 采用同一个 World 的 soft reset，恢复关节位置/速度、夹爪目标、方块位姿/速度；不销毁重建 SimulationApp 或 USD stage。seed 保证初始姿态映射，不承诺跨设备物理确定性。 |
| 缺少 idle/app pump | `serve` 增加可选主线程 idle 回调，并检查回调前后真实 clock 不变；原 PyBullet 不配置回调。Isaac 适配器使用 World.render()，不裸调可能推进物理的 app.update()。 |
| contacts 的空结果歧义 | Describe 增加能力值：PyBullet 为 global_pairs；当前 Isaac 原型为 unsupported，payload 使用 null。Runtime 代理 contacts() 明确抛异常，不伪装成“没有接触”。实际接触映射待 Windows 探针后实现。 |
| render 必然推进物理 | 官方 5.1 SimulationContext.render() 源码在 app.update() 周围禁用 playSimulations，因此并非必然推进。仍需实机证实；适配器使用真实引擎计数，并要求相机回调、采集时间和状态时间对齐，不能靠重标步号放行旧帧。 |
| Isaac 只能用 ContactSensor | 该表述过于绝对，官方还提供 RigidContactView 与接触数据示例；是否覆盖我们要求的 body/link/力语义须实测，当前不宣称等价。 |
| 消息大小/低精度/快照 | 保留单相机、32 MiB、现有 dtype 白名单；不新增低精度、GPU 批量直传或 snapshot。它们不是这次单 Franka 通信的前置需求。 |

核对使用的官方源码：

- [SimulationContext render/step](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/extensions/isaacsim.core.api/python/impl/simulation_context/simulation_context.py)
- [World soft reset](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/extensions/isaacsim.core.api/python/impl/world/world.py)
- [Camera 帧回调与时间](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/extensions/isaacsim.sensors.camera/isaacsim/sensors/camera/camera.py)
- [RigidContactView 示例](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/standalone_examples/api/isaacsim.core.api/rigid_contact_view.py)

相机实现为了识别暂停时间下的实际新帧，覆盖了 5.1 Camera 的 `_data_acquisition_callback`，限定对应 render product，并等待至少三次请求后的回调；最多渲染 16 次，数据未就绪或时间不匹配则报错。该私有回调是明确的版本耦合点，升级 Isaac 必须复核，不把源码检查当作运行保证。

## 3. 代码位置

| 文件 | 职责 |
|---|---|
| `integrations/isaac/contract.py` | 动作规格、seed→方块初始位置、RGB-D 时间/格式/无效深度检查，无 Isaac 依赖 |
| `integrations/isaac/demo_scene.py` | 官方 API 建立场景、原地 reset、关节控制、引擎时钟、Kit idle、RGB-D；仅在 SimulationApp 初始化后导入 Isaac |
| `integrations/isaac/adapter.py` | 把场景接入既有 Provider 和 Runtime wire Record，声明能力、horizon 和诊断结果 |
| `integrations/isaac/preflight.py` | 只读检查 Python、Isaac 版本、WSL/glibc；不安装依赖、不启动 Kit |
| `integrations/isaac/serve.py` | 原生 Windows/Linux 启动入口、主线程 SimulationApp 生命周期、loopback RPC 与 ready 文件 |
| `integrations/isaac/probe.py` | 环境就绪后从客户端执行真实 RPC 验证并保存 probe.json、trace.jsonl、last_rgbd.npz |
| `tests/remote/test_isaac_contract.py` | 明确标记 EngineDouble 的 CPU 测试；不提供生产 mock server 模式 |

公共通信协议仍是 Describe/Reset/Step/Render/Close 五个 RPC；没有增加 RPC 或修改 proto。新增的 idle 是服务端本地回调，contacts 是已有能力字典的扩展。旧客户端若直接使用 SDK，必须读取能力声明；仓库代理已处理 unsupported。

## 4. WSL 实际检查结果

当前环境：WSL2，Ubuntu 20.04.6，glibc 2.31，Python 3.11.15；nvidia-smi 可以看到 RTX 5090，但当前解释器未安装 isaacsim/OmniGibson。Isaac 5.1 官方 Linux pip 要求 glibc ≥2.35，支持的 Ubuntu 版本是 22.04/24.04。因此本轮没有尝试在该 WSL 中安装/启动完整 Isaac，也没有升级宿主系统。

依据：[Python 与 glibc 要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)、[系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)。

| 检查 | 结果 |
|---|---|
| 完整 CPU 回归 | **208 passed in 57.47s**；原有 195 项 + 本轮 13 项 |
| 新增软件层测试 | 通过真实 loopback gRPC 调用 adapter + 显式 EngineDouble；检查 seed、Runtime 类型、实际子步数量、horizon、非法动作、未知 contacts、线程归属、idle 禁止推进、过期/异常相机数据 |
| 禁止伪装实机 | real probe 检查实际版本；显式 engine double 被拒绝，不能生成 physics_validated=true |
| 依赖隔离 | 单独进程导入 integration 模块，不导入 alpha_gym、PyBullet、Isaac、omni 或 pxr；Kit 导入延迟到启动后 |
| Ruff | All checks passed |
| Mypy | 99 source files 通过；不存在本机的 Isaac/pxr 导入使用 ignore-missing-imports，因此不等同于检查其实际二进制 API |
| Preflight | 退出码 2，正确报告缺少 Isaac、glibc 不满足及 WSL 作为客户端/测试主机；physics_validated=false，rgbd_validated=false |
| 实际 Isaac/GPU/RTX | **未运行，未通过验收** |
| Windows↔WSL / BEHAVIOR 任务 | **等待 Windows 安装完成，未运行** |

记录：`artifacts/isaac_franka_wsl_20260926/` 下保存 pytest.log/xml、ruff.log、mypy.log、preflight.json 以及源码指纹。原有 PyBullet 实际仿真测试包含在本轮回归中；测试替身只用于无法在此环境启动的 Isaac 适配逻辑。

复现本地软件层检查（已有项目环境）：

```bash
.venv/bin/pytest -q tests/remote/test_isaac_contract.py
.venv/bin/pytest -q -m 'not gpu'
.venv/bin/python -m integrations.isaac.serve \
  --preflight-json artifacts/isaac_franka_wsl_check/preflight.json
# 当前 WSL 的最后一个命令预期返回 2，表示不具备真实服务启动条件。
```

## 5. Windows 就绪后的执行顺序

以下命令已经准备，但本轮未在 Windows 执行。先确认官方 BEHAVIOR 安装和其原生示例可运行，再核对 Isaac 5.1/Python 3.11；若实际版本不同，先改适配并验证，不强行覆盖环境。

在 Windows 的仓库根目录、已激活的对应 Python 环境中：

```powershell
python -m pip install -e .\packages\alpha-gym-remote
python -m pip check
python -m integrations.isaac.serve --preflight-json artifacts\isaac_windows_preflight.json
python -m integrations.isaac.serve --gui --port 50051 --horizon 200 --ready-file artifacts\isaac_ready.json
```

通信 SDK 当前要求 grpcio 1.78.0 / protobuf ≥6.31.1,<7；与真实 Isaac/BEHAVIOR 安装的依赖组合尚未验证。首次安装可使用现有环境的克隆进行验证，pip check 和 Kit 启动都应通过。服务只启动一个原生 Isaac SimulationApp，不在已运行的 OmniGibson 进程内再启动第二个。

首次先在 Windows 本机另一终端运行探针，排除网络因素：

```powershell
python -m integrations.isaac.probe --endpoint 127.0.0.1:50051 --output artifacts\isaac_windows_local
```

探针正常 Close 后服务退出。跨系统测试前重新启动服务。在 WSL 终端建立 SSH 转发（Windows OpenSSH 需已配置可用）：

```bash
ssh -N -L 50051:127.0.0.1:50051 <windows-user>@<windows-host>
```

WSL 的另一个终端、仓库根目录：

```bash
.venv/bin/python -m integrations.isaac.probe \
  --endpoint 127.0.0.1:50051 --output artifacts/isaac_windows_wsl
```

探针验证：同 seed 初始位姿重复、改变 seed 改变方块位置；一次 idle 等待与 Render 不推进物理；每步真实 12 个物理子步；关节/夹爪确有状态变化、方块受重力下落、RGB 帧变化及深度有效。服务日志额外输出相机真实采集时间、引擎时间与回调数。失败会保存 passed=false 并返回非零退出码。

这只能给出 Franka 仿真通信探针的结果。完整端到端验收还需：实际接触字段映射及读取测试、已知几何的深度/坐标标定检查、Windows↔WSL 断连/重启验证和真实 MP4 运行证据。若最终还要操作 BEHAVIOR-1K 任务，需要单独适配 OmniGibson 的环境生命周期；安装 BEHAVIOR 不会自动产生该适配。

## 6. 保持的范围

本次不增加 batch、自动恢复、快照、ROS/Zenoh、LeRobot、实时遥操作或任务规划。已有双臂 benchmark 保持原有 PyBullet 实现。工作区中的未提交实现继续保留，历史 PyBullet 验收记录不改写为 Isaac 成果。
