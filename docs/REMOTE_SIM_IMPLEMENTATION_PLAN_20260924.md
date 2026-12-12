# alpha_gym 远程仿真通信接口实现计划 v3：最小范围与分阶段验证

创建：2026-09-24；更新：2026-09-26。代码基线：`fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d`。
状态：PyBullet 通信与端到端验收已完成；Isaac 官方单 Franka 验证场景的适配源码和 WSL 合同测试已交付，真实 Isaac 物理、相机与 Windows 跨系统验收待环境就绪。

本次按用户指示分阶段：先参考官方文档实现 Franka 场景并在本地 WSL 测接口，再等待 Windows 的 BEHAVIOR-1K 安装完成后实测。当前 WSL 是 Ubuntu 20.04/glibc 2.31，未安装 Isaac；本地测试不能替代真实 Isaac 验收。详细证据与运行命令见 [2026-09-26 记录](ISAAC_FRANKA_WSL_VALIDATION_20260926.md)。

交付目标：**远端运行一个仿真实例，本地 Python 能连接它、重置、发送动作、读取状态和 RGB-D、关闭实例；同一协议可接现有 PyBullet 与 Isaac Sim。** 本地无需安装 Isaac。本计划仅负责仿真运行与通信。

## 1. 需求与原计划的匹配审阅

原方案中，gRPC、Runtime V2 代理、远端执行物理步与传感器读取符合需求。范围偏大主要来自把机器人软件生态、策略执行、数据平台和服务平台一起纳入交付。修订后的取舍如下。

| 需求或原计划内容 | 本次处理 | 最小实现与理由 |
|---|---|---|
| 远端运行 Isaac、本地通信 | 保留，作为最终验收 | 必须在远端 GPU 上运行真实 Isaac，不能只交付 PyBullet 或 mock |
| 通用环境通信接口 | 保留 | 一套 gRPC 协议和 Python 客户端，两个薄适配器；各场景显式声明动作契约 |
| 复用仓库现有架构 | 保留 | 新增 SimRuntimeV2 代理，复用已有动作、状态、相机类型和 PyBullet 构造入口 |
| 状态与图像传输 | 保留 | 同步返回状态，按需读取 RGB-D；不做持续视频流 |
| 动作与观测对应、错误可见 | 保留 | 串行 step、episode/步号校验、超时报错并终止本次交互 |
| LeRobot、异步策略推理、动作 chunk | 删除 | 属于策略部署与执行，不是仿真通信需求 |
| ROS 2、Zenoh、机器人中间件适配 | 删除 | 当前 Python 调用链不需要这些依赖或接口 |
| ZeroMQ、多个通信后端 | 删除 | gRPC 已能完成本次数据交换，不同时开发第二条通道 |
| WebRTC 集成、遥操作、实时模式 | 删除开发项 | 按需 RGB-D 足以检查仿真；不建设交互前端或持续运行控制链 |
| 会话管理、租约、自动续接、操作结果查询、结果缓存 | 删除 | 单进程、单控制者；接受中断后重启服务，不追求透明恢复 |
| 快照恢复、批量步进、场景编辑 | 删除 | 不影响 reset/单步控制/读取这条必要链路 |
| 评测 CLI、数据集 schema、录制与下载服务改造 | 删除 | 只提供可供这些调用方使用的环境接口和示例，不改它们的业务流程 |
| 专家执行、规划器与完整 benchmark 迁移 | 删除 | Isaac 验证场景只证明真实仿真通信能力，不移植抓放任务及其成功判据 |
| 集群、容器编排、多租户、服务端资源调度 | 删除 | 服务由使用者显式启动，固定一个场景与后端 |

表中删除项不出现在本计划的实现阶段、验收项或工期中，也不作为“后续扩展阶段”保留。将来产生独立需求时再独立设计。

“通用”限定为通信协议与调用方式可复用；不同后端的动作空间和物理行为不强行统一。PyBullet 验证通信实现，Isaac 验证目标运行环境，两者均在本次范围内。

## 2. 当前代码中需要利用的边界

| 代码位置 | 已核实的行为 | 本次改法 |
|---|---|---|
| [`simulations/runtime_v2.py`](../alpha_gym/simulations/runtime_v2.py) | 已有 SimRuntimeV2、ActionCommand、RobotState、EntityState、Contact、CameraFrame、StepResult | 新增远程代理实现现有读取与控制方法；保持公共类型不变 |
| [`benchmarks/_spec.py`](../alpha_gym/benchmarks/_spec.py) | make_backend 已合并 seed/horizon/kwargs 并装配 facade/action adapter | PyBullet 服务端通过此入口构造并持有 facade，调用其 runtime 执行 typed command；不复制构造规则 |
| [`simulations/runtime_registry.py`](../alpha_gym/simulations/runtime_registry.py) | factory 持有 action adapter、相机名等；已有 ID 明确属于 PyBullet | 只读取已有配置；不扩展成跨后端任务路由平台 |
| [`benchmarks/__init__.py`](../alpha_gym/benchmarks/__init__.py) | make/make_runtime 和任务注册当前围绕两个 PyBullet 任务 | 原入口保持不变；新增独立 connect 入口，不把网络参数塞进所有工厂 |
| [`causal_dual_franka/env.py`](https://github.com/ZhangHanbo/alpha_gym/blob/fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d/alpha_gym/benchmarks/causal_dual_franka/env.py) | seed 属于不可变场景；自定义 task reset 选项需要 Python 对象 | 每次 Reset 按 seed 重建实例；仅支持默认任务与空 options，自定义对象明确拒绝 |
| [`simulations/obs_utils.py`](../alpha_gym/simulations/obs_utils.py) | backend_qpos 分别读取各机器人状态 | Reset/Step 一次带回命名状态包，代理读取缓存，无需修改调用方 |
| [`pyproject.toml`](../pyproject.toml) | 根包依赖 PyBullet 与 NumPy `<2`，没有 gRPC | 通信代码使用一个小型独立包；Isaac 环境仅安装该包，不强制安装根包 |

现有双 Franka 与双 Flexiv 的动作契约分别为 14 维 `dual_franka_world_delta_rotvec_width_m_v1` 和 20 维 `umi_dual_relative_tcp_rot6d_gripper_norm_v1`，排列分别为 left→right 和 right→left。协议保留名称、顺序、单位和坐标系。Flexiv 的全零 facade 动作转换只在调用方原有 action adapter 执行一次；typed command 在服务端不再二次转换。

当前专家对 `env.world`、PyBullet client 的直接访问不会由远程代理自动支持。本次不改这些专家，也不把它们是否能够远程执行作为接口验收。现有快照恢复没有完整覆盖控制器与任务隐态的证明，远程 get_state/set_state 明确返回 NotImplementedError。

## 3. 最小架构与入口

```mermaid
flowchart LR
    A[本地 Python] --> B[通信客户端]
    B <-->|5 个同步 gRPC 方法| C[远端单实例服务]
    C --> D[仿真主线程]
    D --> E[PyBullet 或 Isaac 适配器]
```

只新增一个独立通信包 `alpha-gym-remote`，包括协议、编解码、客户端和共用服务循环。适配器只实现服务需要的操作，不做插件发现、环境调度或另一套任务注册表。

- **PyBullet 服务**：在现有 alpha_gym 环境运行，通过 make_backend 构造指定任务。先接双 Franka，再用双 Flexiv 检查同一编码与调用链。
- **Isaac 服务**：先按 BEHAVIOR-1K v3.9.3 官方 Windows 安装脚本锁定 Isaac Sim 5.1.0/Python 3.11。独立启动脚本使用同一通信包；固定官方单 Franka、方块、地面和 RGB-D 相机场景。动作是 7 个关节位置（rad）和夹爪总宽度（m），使用独立契约 `franka_joint_position_width_m_v1`。场景标为 diagnostic，不注册成现有双臂 benchmark，不导入 OmniGibson。Windows 实际安装版本不同则先核对，不能直接混用 latest 文档。
- **独立客户端**：只依赖通信包即可调用服务，无需 PyBullet、Isaac 或 GPU。它返回协议的数据类型。
- **仓库客户端**：新增 `alpha_gym.remote.connect(endpoint)`，返回 RemoteRuntimeV2，把协议类型转换回现有 runtime 类型。已安装根包的用户仍具有根包原有依赖，但不需安装 Isaac。

本次不改 make/make_runtime，不引入 `backend="remote"`，也不把一个 `.pybullet.v2` ID 改称 Isaac。后端、场景、相机尺寸、horizon 和允许的动作契约在启动服务时固定；客户端 Reset 仅改变 seed。

已有 facade 如需平坦动作输入，可直接包装 RemoteRuntimeV2，并使用已有 factory.action_adapter；提供一个 PyBullet 示例说明装配即可，不增加新的工厂分支。连接时根据服务端 Describe 校验契约，不运行本机 Isaac/GPU 检查，不创建本地仿真世界。

Isaac 适配器作为仓库内脚本交付，不另建第三个发行包。通信包独立构建 wheel，根包用可选 remote extra 引入；开发文档说明本地 wheel/源码安装，不要求先发布到 PyPI。兼容性只验证实际使用的客户端 Python 和 Isaac Python/NumPy 组合，不建设广泛版本矩阵。

## 4. 协议：仅 5 个同步方法

| RPC | 输入 | 输出与作用 |
|---|---|---|
| Describe | 协议版本 | boot_id、backend/scene 标识、版本、动作规格、机器人/实体名称、相机规格、控制周期和支持能力；不推进世界 |
| Reset | boot_id、expected_episode_id、seed | 按适配器恢复初始状态；PyBullet 重建实例，Isaac 原地恢复；返回新 episode_id、初始 observation、命名状态包和时间 |
| Step | boot_id、episode_id、expected_step、ActionCommand | 执行一个控制步；返回 StepResult、命名状态包、实际控制/物理步号和仿真时间 |
| Render | boot_id、episode_id、expected_step、camera | 返回该状态对应的 CameraFrame：RGB、深度、相机参数和采集步号；响应附仿真时间 |
| Close | boot_id、episode_id | 释放实例并结束本次服务；客户端重复 close 在本地无操作 |

首次 Reset 的 expected_episode_id 为空，此后必须匹配当前 episode。每次服务进程启动生成 boot_id，避免重启后误用旧连接；每次 Reset 生成新 episode_id，避免旧命令误入新回合。服务端在同一串行执行边界内校验并推进步号。

Reset/Step 的命名状态包包含全部已声明机器人状态、实体状态和接触；首版只面向少量物体的固定场景。RemoteRuntimeV2 的 robot_state/entity_state/contacts 读这份缓存，不增加 ReadState RPC。Reset 前读取状态、未知名称和不支持的能力均明确报错。当前 Isaac 原型尚未适配接触记录：Describe 声明 `contacts="unsupported"`，payload 使用 null，代理调用 contacts() 抛出 NotImplementedError，不能把它解释成没有碰撞；PyBullet 声明 `global_pairs`。接触实测仍是完整 Isaac 验收的未完成项。

Describe 只提供执行所需规格和服务版本，不建设资产管理、复杂配置协商或观测订阅系统。Isaac 验证场景采用自己明确命名的动作契约，不能假装使用 PyBullet 双 Franka 的控制器语义。若没有任务奖励/成功定义，诊断场景须标明 reward 不用于评测，不能从成功通信推导 benchmark 成功。

序列化复用现有类型的字段：ndarray 用 dtype、shape、连续 bytes；嵌套 observation/info 使用有限类型集合，并显式处理现有 RobotState/EntityState 等对象。保持整数精度、浮点 dtype 与形状，检查字节长度和消息上限；不使用 pickle、repr 或任意类反序列化。根包类型转换集中在一个模块，不改现有 dataclass。boot_id、episode_id 和时间等通信元数据保留在响应 envelope 与客户端缓存中，不强加给 CameraFrame。

## 5. 必须保留的执行正确性

### 5.1 同步与线程

每个服务只运行一个实例，一个可信客户端串行发起调用。网络线程只收发和投递有界请求，仿真主线程负责创建、Reset、Step、Render、Close；同一时刻只处理一个世界操作，额外并发写请求返回 busy。

服务循环已增加可选主线程 idle 回调，调用前后检查 provider.clock() 完全相同。Isaac 5.1 原型使用 World.render() 处理 Kit 更新，不直接裸调 app.update()；适配器还检查真实引擎计数。该路径源码与 WSL 测试已检查，真实 Kit 行为仍需 Windows 实测。

一次 Step 对应一次 runtime 控制步，内部物理子步由适配器固定配置。响应返回后仿真保持暂停，等待网络时不推进物理。Render 不推进控制步或物理步；如果所选 Isaac 相机路径不能在暂停状态生成指定帧，需要在适配器中解决并实测，不能把额外物理步隐藏起来。初始化 settling 的物理时间单独记录，不假设初始化计数一定为零。

### 5.2 重置、终止与相机

PyBullet Reset 关闭上一实例并通过已有构造入口重建，避免 Franka seed 不一致；保留原 horizon 及 terminated/truncated 语义。Isaac Reset 也必须真正恢复验证场景及控制状态。初始化失败后停止服务使用，不能返回旧缓存。已结束回合的 Step 被拒绝，必须显式 Reset。

相机仅按需获取，先使用固定尺寸的单相机 RGB8/float32 深度原始数组，配置合理的发送/接收消息上限。无需压缩、分块、frame handle 或视频推流。双端步号一致才能 Render；返回帧必须标明实际采集时间，旧帧不能冒充本步。相机规格明确约定 depth_m 为米制、0 表示无效、有效深度必须大于 0；适配器统一无效像素，保持现有 CameraFrame 的有限数值约束，不新增 mask 字段。坐标和四元数顺序在适配器边界转换并校验。

### 5.3 中断处理：明确失败，重新开始

每个 RPC 设置 deadline；不配置应用层自动重试或 hedging。Step 使用 expected_step 在串行边界检查，已执行动作的重复或过期请求直接报错，不再次推进，也不缓存并重放旧结果。

**若 Reset/Step 超时或连接中断，客户端把本次交互标为失败，禁止继续 Step；使用者重启服务后重新连接和 Reset。** 允许已经进入仿真主线程的一次操作完成，但不能假设超时意味着它未执行。新的客户端也不能通过重连接续这个未知状态。本版接受丢弃中断回合的成本，以省去结果查询、请求结果缓存和恢复协议。

Describe/Render 是只读操作，调用失败不会宣称任务失败；发生无法判断执行状态的写错误时，必须抛出通信异常，不伪造 reward、done 或观测。单控制者属于本版部署前提，不实现多客户端接管；连接断开后不会自行推进，但资源保留到使用者重启/停止服务。

这些约束依据 gRPC 的 deadline 与 retry 语义：超时不提供仿真事务回滚。参见 [deadline](https://grpc.io/docs/guides/deadlines/) 和 [retry](https://grpc.io/docs/guides/retry/)；本计划选择中断即失败，不承诺断线续跑。

## 6. 文件级最小改动

| 新增或修改位置 | 内容 |
|---|---|
| `packages/alpha-gym-remote/pyproject.toml` | 唯一新增独立包及锁定的通信依赖 |
| `packages/alpha-gym-remote/src/alpha_gym_remote/` | 一个 proto 及生成代码、codec、client、server 和薄适配器 Protocol |
| `alpha_gym/remote/` | connect、RemoteRuntimeV2、root/wire 类型转换、PyBullet 服务入口 |
| `integrations/isaac/serve.py`, `adapter.py`, `demo_scene.py` | 独立环境启动脚本、5 方法适配、固定验证场景；记录实际测试版本 |
| `examples/remote_sim/` | 两端启动方式、typed action 调用、已有 PyBullet facade 包装示例、RGB-D 读取 |
| `tests/remote/` 与通信包测试 | 编解码、真实子进程通信、步号/错误检查、本地远程结果对照 |
| `pyproject.toml`、相应依赖锁文件、现有 CPU CI | 可选 remote 依赖和通信测试；默认安装仍不要求 gRPC |
| `docs/SETUP.md` | 选定版本的安装、启动、SSH 转发、显式重启和已知限制 |

服务端默认监听 loopback，通过已有 SSH TCP 转发连接；不部署公网 API、认证平台或 Web 管理端。Isaac 使用自己的 Python 启动流程，先初始化 SimulationApp 再加载依赖运行时的模块；通信依赖安装在该环境中。依据：[Isaac Python 环境说明](https://docs.isaacsim.omniverse.nvidia.com/latest/python_scripting/manual_standalone_python.html)。

以下现有部分不需要为本次接口改写：任务 registry、运行时 registry、make/make_runtime、evaluation runner、data_gen、dataset_io、success registry、专家和规划器。仅在适配器发现真实复用障碍时，再列明必要的局部修复；不能借机扩大重构。

## 7. 实施顺序与完成条件

| 阶段 | 实施内容 | 完成条件 |
|---|---|---|
| M0 契约确认 | 采集真实 PyBullet observation/状态样例，冻结 5 RPC；确认远端 Isaac 安装版本和所用 Python、相机接口 | 已有类型可无损表达；安装组合明确；验证场景和动作规格固定 |
| M1 PyBullet 通信 | 通信包、单实例服务、Runtime V2 代理；先用双 Franka 完成 reset→step→state→render→close | 独立进程经 TCP 跑通，与同配置本地结果对齐；再用双 Flexiv 验证另一动作维度/顺序 |
| M2 边界与故障 | seed/horizon、步号、超时停止、并发拒绝、资源关闭；提供本地 Python 示例 | 重复动作不重复推进；中断不静默重试；原有本地测试仍通过 |
| M3a Franka 源码与 WSL 接口测试 | 根据官方 5.1 文档复刻单 Franka 验证场景；原地 reset、idle、相机对齐与能力声明；用显式 engine double 测边界并回归真实 PyBullet | 本轮完成；仅证明源码/合同/通信逻辑，不证明 Isaac 物理或 RTX |
| M3b Windows Franka 实测 | Windows BEHAVIOR-1K 安装就绪后，核对实际 Isaac/Python 版本，先独立启动 Franka 服务；从 WSL 通过 SSH 转发运行 probe | 真关节/夹爪运动、方块重力响应、seed 初始状态、暂停与 RGB-D 时间一致；记录服务器真实相机时间戳 |
| M3c 完整端到端验收 | 在真实环境上完成接触映射、深度与坐标标定检查、故障路径及跨系统验收记录 | 达到本计划真实 Isaac 验收条件；若还需 BEHAVIOR 任务，需另接 OmniGibson 生命周期，Franka probe 通过不能替代它 |

完整交付必须达到 M3c。M1/M2 已通过 PyBullet 验收；M3a 已实现并在 WSL 验证。缺少真实 Isaac 运行环境不能用 engine double 把 M3b/M3c 标成完成。仍保持单环境，不增加 batch、快照、ROS 或策略服务。Isaac 验收不包含双臂 benchmark、BrickSim 或 Flexiv 任务迁移。

上一版工期包含已删除的任务，作废；新的工期在 M0 确认所选 Isaac 环境后估算。M0 所需部署信息仅为远端访问方式、GPU/驱动、Isaac/Python 版本和固定相机配置，不需要先选择策略、训练框架或机器人中间件。

## 8. 与最小范围对应的验收

| 验收 | 通过标准 |
|---|---|
| 依赖隔离 | 干净客户端环境只安装通信包即可连接；Isaac 服务不安装 alpha_gym 根包；原仓库默认安装不加载 gRPC |
| 数据往返 | 真实 Reset/Step observation、RobotState、EntityState、Contact 与 RGB-D 类型/维度/值保持；非法 dtype/shape/超限消息被拒绝 |
| PyBullet 本地/远程 | 同机器、版本、场景、seed 和固定有效动作序列对照；整数/终止标志一致，浮点容差按实际控制/传感器定义记录，不混做跨引擎一致性测试 |
| 两种动作契约 | 双 Franka 与双 Flexiv 分别经过 reset、有效非零动作、状态读取和 render；验证左右臂顺序与转换只执行一次 |
| 同步与 reset | 请求间等待不推进物理；改变 seed 确实重新构造；短 horizon 正确截断；旧 episode/旧步号的动作被拒绝 |
| 故障 | 在执行后回复前断网、重复已执行 Step、杀死服务进程；无重复推进/虚构成功，客户端禁止继续使用未知状态；重启后旧 boot_id 无效 |
| 相机 | 已知物体位置/距离验证 RGB-D 和坐标单位；帧 capture step 与要求匹配；Render 不推进世界 |
| Isaac 实机 | 本地客户端控制远端实际 Isaac 中的关节/夹爪并观察物体、接触与相机；控制产生真实物理响应；不能仅返回缓存或用位姿 teleport 代替动作执行 |
| 关闭与回归 | 正常关闭释放物理/GPU 实例；原有 CPU 检查通过；记录一次真实两机器运行的启动命令、版本、step 耗时与图像大小即可，不建设性能监控平台 |

PyBullet 的历史验收见 [2026-09-25 报告](REMOTE_SIM_PYBULLET_ACCEPTANCE_20260925.md)。Isaac 原型源码与本地验证见 [2026-09-26 记录](ISAAC_FRANKA_WSL_VALIDATION_20260926.md)，真实 Windows 验收保持待执行状态。
