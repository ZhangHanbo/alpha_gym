# Alpha Gym 合并与实现审查

## 合并范围

远端为 `ZhangHanbo/alpha_gym`。同步时 `dev_gpt` 与 `origin/dev_gpt` 都指向 `de3887a`，且远端默认分支 `origin/master` 的 `af1d89c` 已是其祖先。快进合并确认当前分支已含两个分支的相关历史，本轮没有冲突，也没有改写历史。保留原有 RemoteSim、Franka 相机、MobilePush 归档与终态评估，以及最新分支的 ManiSkill live replay。本轮增量包括 Windows 原生预检、数据路径配置、俯视相机、Windows 启动入口和端到端录制入口。已有的 `third_party/pddlstream/pddlstream/algorithms/downward.py` 子模块修改留在其工作区，父仓库的子模块指针维持原提交。

审查深读范围是 Isaac/OmniGibson MobilePush、RemoteSim、Windows 启动和录制，并抽查最新合并引入的 ManiSkill replay 生命周期与测试。以下结论针对这些路径。未对其他仿真后端、数据集生成器和资产做逐行审查。

## 是否需要重构

建议分两轮。先收敛部署配置、动作协议和实验可复现性，再逐步缩小 Provider 与 replay 工具的维护边界。现有 gRPC 协议、固定场景归档校验与真实物理时钟已能支撑端到端验证。

| 优先级 | 发现 | 建议与验收条件 |
|---|---|---|
| P1 | [Franka 服务](../alpha_gym/simulations/isaac/serve.py#L43)、[数据回放](../alpha_gym/simulations/isaac/render_dataset_replay.py#L217)、[数据动作工具](../alpha_gym/simulations/isaac/physx_dataset_actions.py#L239) 各自注入 Windows D3D12 参数，MobilePush 则通过 [固定版本补丁](../tools/mobilepush/omnigibson-windows-d3d12.patch) 注入 OmniGibson。两个 PowerShell 启动脚本也分别处理 venv 基础解释器和 DLL 搜索路径。 | 共用 Alpha Gym 自己的 Isaac 平台配置和 PowerShell Python 环境解析。OmniGibson 保持独立安装边界，待上游提供稳定启动参数后替换补丁。验证原生 Windows RGB、Linux 启动以及已有 Franka 入口。 |
| P1 | 当前 Windows venv 继承已有 BEHAVIOR 安装。预检验证版本与文件存在，但无法发现 RTX 原生 DLL 问题，也不等价于依赖锁可复现。现有 Windows 运行留下 packaging、click、Pillow、psutil、typing-extensions、websockets 元数据冲突及 RTX 激光雷达插件错误。RGB 试验通过。 | 建立 Windows 专用锁和允许的 ABI 例外清单。用干净 venv 重建并保存依赖一致性报告，验证 D3D12、三物体场景、重置与时钟同步。不能把 Linux 锁直接当作 Windows 锁。 |
| P1 | [Autolife drive](../alpha_gym/simulations/isaac/autolife.py#L258) 每次重置从另一个 checkout 动态加载脚本，临时改写进程的 `sys.path` 并调用多个私有成员。现有 SHA 记录有利于追溯，仍存在跨仓库版本漂移和兄弟模块解析风险。 | 将现有驱动参数与应用函数提供为显式版本化的 Autolife 模块，保留单位转换、关节顺序和原始参数。用相同初始快照比较每组增益、速度和力矩限位。 |
| P1 | [录制器](../tools/mobilepush/record_topdown.py) 与 [SDK 探针](../tools/mobilepush/probe.py) 都校验任务身份、archive 摘要、动作空间和零步 reset。录制器还直接依赖 72 维布局。若只演进其中之一，诊断结论会分叉。 | 把共享的握手和 reset 校验做成小型有类型的客户端工具，读取服务声明的切片与关节名。保留探针、视频采集和终态评估三者各自的流程。 |
| P2 | [MobilePushProvider](../alpha_gym/simulations/isaac/mobile_push/provider.py#L43) 同时负责编排场景、状态恢复、驱动配置、相机、传输状态和步进验收。重置依赖恢复和时钟检查的精确顺序，第二次重置会重建场景。 | 先提取观测编码与相机配置，保持 reset/step 状态机集中。用假引擎验证故障关闭和步数不前进，再用真实 Isaac 验证连续两次零步 reset。只有建立等价性证据后才优化重建开销。 |
| P2 | [俯视相机](../alpha_gym/simulations/isaac/mobile_push/camera.py#L37) 固定使用为 House Upper 选取的高度与近裁剪距离。其他房间可能出现遮挡或裁掉机器人上半身。这次已在三物体场景人工核对构图。 | 把视点、视野和裁剪声明为可选场景相机配置，保留已验证的默认预设。验证服务返回的标定、朝向、帧步号和实际图像构图。 |
| P2 | 最新的 [replay worker 选择](../tools/replay_runtime.py#L53) 同时管理原生 worker 与显式 legacy RiseGym checkout。进程 IPC 启动方案和 [LiveManager](../tools/replay_sim.py#L129) 的 HTTP 控制协议相互依赖，对 Windows 与跨解释器路径的支持边界不同。 | 先明确 legacy 的使用方与移除条件，再将 worker 解析和进程生命周期分开测试。保留现有 replay 和 RemoteSim 各自的传输协议，避免为了代码相似而合并两个服务。 |

## 测试中的功能代码

- 抽查了 [MobilePush 引擎替身](../tests/remote/test_mobile_push_provider.py#L90) 和 [归档 fixture](../tests/remote/test_mobile_push_benchmark.py#L44)。它们构造替身时钟、对象状态、归档与断言，用于驱动实际生产 Provider 和归档读取器。未发现这条发布路径从 `tests/` 导入功能。测试目录中的 fixture 写文件不应成为生产归档生成接口。
- [ManiSkill native replay 探针](../tests/integration/test_maniskill_replay_native.py#L105) 在子进程调用私有的 `_LiveRobot`，替换实例的 `env.step` 记录底盘动作，并验证停止与进程清理。这是测试观测逻辑。以后若需要给运维复用，应提取公开诊断接口，并撤掉对私有方法和实例 monkeypatch 的依赖。
- [Windows 俯视录制](../tools/mobilepush/record_topdown.py) 已从部署目录的临时脚本整理为仓库工具。正式仿真通过生产 RemoteSim API 提供，脚本负责编排随机动作、校验图像和保存产物。

## Agent 辅助开发容易引入的维护问题

1. **避免为一次演示复制一条生产链路。** 保留单一的场景、动作和终态语义，演示工具只调用公开 API。避免把固定任务 ID、端口、Windows 用户目录和临时日志解析带进应用代码。
2. **在边界验证结构化输入。** [路径配置](../alpha_gym/simulations/isaac/mobile_push/config.py#L46) 已验证 schema 版本和路径值类型，仍会忽略未识别字段。后续明确扩展字段的兼容策略，给拼写错误和缺参提供直接错误。对观测、动作与阶段状态逐步引入小型类型定义，优先替换穿过模块边界的裸字典和魔法索引。
3. **区分预检、引擎就绪与任务验收。** 版本检查、Windows 真机仿真、随机动作视频与推动成功率是独立结果。重要失败应保留原始原因，保持动作未知状态时停止继续发送。在单元测试中模拟超时、重复 reset、资源清理和错误帧，在目标机器上另做物理验收。
4. **基于证据管理兼容层。** 保留当前可复现的依赖版本、补丁、启动命令与确定性种子。避免用全局环境变化或静默 fallback 解决局部问题。诊断模式要明确披露使用的仿真真值和相机裁剪范围。

## 验证记录

- 既有 Windows 真机结果覆盖两次零步 reset、一次保持位姿控制、4 个物理子步及同步 RGB 回传。随机动作验证覆盖 180 次控制、720 个物理子步、90 帧和 6 秒仿真时间。
- 仓库内 Windows 启动器和录制器回归通过。实际场景 `same_room_house_upper_living_room_0_setup_a`，随机种子 23，服务端执行 180 个控制周期与 720 个物理子步，15 fps 采样产生 90 帧 640×480 H.264 视频。客户端收到同步帧后正常关闭服务。
- 自动化回归除长时双 Franka 闭环文件外通过 398 项、跳过 8 项，另有 4 个 subtest 通过。单元、RemoteSim 和 replay 服务组合通过 338 项，另有 4 个 subtest 通过。长时闭环文件未纳入本次完整回归结论。修改过的 Python 文件通过 Ruff 检查与格式检查。
- 暂未评估实际推动成功率，也未认证 Linux 与 Windows 在相同步进命令下逐状态一致。
