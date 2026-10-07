# Isaac 远程 Franka 接口：配置补齐与真实验收

日期：2026-10-02。范围：Windows 原生 Isaac Sim 5.1 → gRPC → 本机 WSL 客户端。单世界、单控制客户端；包含单 Franka 和双 Franka 诊断场景。

## 结论

审计中缺少的 Windows 通信 SDK、可启动的仿真服务、真实端到端验证，以及双 Franka Provider 与视频均已补齐。最终验收使用独立 Windows 服务环境，`pip check` 无冲突。真实 CPU PhysX、GPU RTX 渲染和 WSL 客户端之间的五个 RPC 均通过验收。

双臂视频为 **20 秒、800×600、20 fps、H.264、400 帧**。图像来自实际 Isaac 相机，经 gRPC 返回 WSL 后编码；顶部两行是客户端添加的运行状态。视频展示两臂和夹爪运动、方块落在桌面上，不表示完成抓取或 BEHAVIOR 任务。

- [MP4 云盘视频](https://sii-czxy.feishu.cn/file/WlqfbmfHSor7e9xhxG2cttwRnhh)
- 本地视频：`artifacts/isaac_remote_acceptance_20261002/isolated_dual/isaac_remote_franka.mp4`
- SHA-256：`ab02682234ed9b11681e2c3991ef67f6f2ec46a883fb177d3688ef824c5d6526`
- 实际运行记录目录：`artifacts/isaac_remote_acceptance_20261002/`

## 配置缺口如何补齐

| 原检查项 | 本次处理 | 验证结果 |
|---|---|---|
| Windows 缺 SDK / grpcio / protobuf | 安装 alpha-gym-remote 0.1.0、grpcio 1.78.0、protobuf 6.33.6；服务预检实际导入三个模块 | 导入通过，真实 RPC 通过 |
| Isaac 与 BEHAVIOR 的 6 项依赖冲突 | 建立专用 Python 包环境，按 Isaac 声明固定依赖版本 | 专用环境 `No broken requirements found.` |
| 无启动入口运行 | 增加 `launch_windows.ps1`，配置 DLL 搜索路径和场景参数 | 单、双臂服务启动并正常退出，进程退出码 0 |
| Vulkan 启动崩溃 | Windows SimulationApp 使用 `--/app/vulkan=false` | 日志确认 D3D12 / RTX 5090，实际 RGB-D 成功 |
| gRPC 仅单臂 | 同一 Provider 加入双臂场景与 16 维动作契约 | 双臂共用一次 Step 的 12 个物理子步 |
| 只有软件测试，没有真实相机验收 | WSL 连接原生 Windows Isaac，真实 reset/step/render/close | 单臂 40 步；双臂 400 步 |
| 录制镜头单位错误 | 根据 Camera API 的米制焦距/光圈单位修正配置 | 抽帧确认两臂完整入镜，MP4 全片解码通过 |

原 `behavior` 环境没有降级或移除现有包，只新增了以上三个通信包。前后版本清单差异记录为 `added=3, changed=0`；其原有六项冲突仍保留。后续启动使用专用服务环境，不以原环境的 `pip check` 作为通过结果。

## 最终服务环境

| 项目 | 实际值 |
|---|---|
| 服务解释器 | `C:\Users\admin\alpha-gym-isaac-remote\Scripts\python.exe` |
| 基础解释器 / DLL 来源 | `C:\Users\admin\miniforge3\envs\behavior` |
| Python / Isaac / Kit | 3.11.16 / 5.1.0.0 / 107.3.1.206797 |
| GPU / 驱动 / 图形 API | RTX 5090 / 610.62 / D3D12 |
| 物理 | CPU PhysX，GPU dynamics 关闭，240 Hz |
| 控制 | 同步 Step，每次 12 子步，模拟控制频率 20 Hz |
| 客户端 | WSL Ubuntu 20.04，仓库 `.venv` |
| 连接 | `127.0.0.1:50051`，本机 mirrored WSL 网络 |

专用环境使用 `include-system-site-packages=false`，从已安装 Isaac 及其依赖中选择 130 个包，六个冲突包采用 Isaac 指定版本。大型引擎文件通过 NTFS 硬链接复用，包搜索路径独立；这不是所有二进制文件完全独立的安装。基础 Python 与 DLL 仍来自 `behavior`，不要卸载该基础环境。Kit 的运行缓存、日志和 data 没有硬链接复用。

专用约束：packaging 23.0、click 8.1.7、Pillow 11.3.0、psutil 5.9.8、typing_extensions 4.12.2、websockets 12.0。完整实际版本见 `isolated_packages.json`，来源与复用方式见 `windows_runtime_manifest.json`、`service_dependency_closure.json`。本次没有新增 ROS、策略推理或 BEHAVIOR WebSocket 开发。

## 最终真实测试结果

以下统计均取自专用服务环境的 `isolated_single/probe.json` 和 `isolated_dual/probe.json`，不使用测试替身，也不使用前期环境试跑数据。

| 检查 | 单 Franka | 双 Franka |
|---|---|---|
| 总体结果 | 通过 | 通过 |
| 控制步 | 40 | 400 |
| 实际物理步号 | 2 → 482 | 2 → 4802 |
| 不同 RGB 帧 | 41（含初始观测） | 401（含初始观测） |
| 最大关节变化 | 0.136795 rad | 左右各约 0.316096 rad |
| 夹爪宽度变化 | 0.036478 m | 左 0.069582 m / 右 0.069587 m |
| 方块下落距离 | 0.274250 m | 0.274250 m |
| Step RPC p50 / p95 | 21.272 / 22.962 ms | 30.347 / 33.352 ms |
| Step + Render p50 / p95 | 55.862 / 59.450 ms | 116.650 / 127.670 ms |
| 同 seed reset / 不同 seed 场景变化 | 通过 | 通过 |
| 空闲与 Render 不推进物理时钟 | 通过 | 通过 |
| 重复 Step 拒绝、无重复执行 | 通过 | 通过 |
| RGB-D、传感器时间、物理步号对齐 | 通过 | 通过 |
| Close RPC 与服务正常退出 | 通过 | 通过 |

两臂目标先整体校验、再全部下发，之后推进共享物理子步。非法右臂动作也不会提前执行左臂。动作顺序是 `franka_left` 的七个关节角与夹爪宽度，随后 `franka_right` 的八个值。协议仍只有五个同步 RPC，没有改成批量环境协议。

双臂测试 UTC 03:27:34–03:28:27，约 53 秒墙钟时间，视频表示 20 秒模拟时间。因此不能将 20 fps 的视频误解为此配置下已达到 20 Hz 实时远程控制。单臂复验 UTC 03:29:10–03:29:15。

日志仍有 Kit 扩展弃用和暂停渲染时 interpolation 警告。没有把无警告作为通过条件；通过依据为引擎物理时钟、传感器时间、实际非空图像、关节/方块状态变化及完整 RPC 结果。接触对读取未实现，能力明确为 `unsupported`。

## 软件回归

```bash
.venv/bin/python -m pytest tests/unit tests/remote tests/integration tests/e2e -q \
  --junitxml=artifacts/isaac_remote_acceptance_20261002/cpu_regression.xml
# 207 passed in 57.73s
.venv/bin/python -m pytest tests/third_party -q
# 1 passed in 0.01s
.venv/bin/python -m pytest tests/remote/test_isaac_contract.py -q
# 最后一次预检增强后专项复验：16 passed in 1.08s（上述测试的子集）
.venv/bin/ruff check integrations/isaac tests/remote/test_isaac_contract.py
# All checks passed!
```

两组 CPU 回归共 208 项通过，专项 16 项不重复计数。它们验证接口逻辑；真实 Isaac 结果单列在上表。

## 在当前机器复现

在 Windows PowerShell 中进入本仓库（可使用 WSL UNC 路径）并运行：

```powershell
Set-Location '\\wsl.localhost\Ubuntu-20.04\home\zhb\projects\alpha_gym'
.\integrations\isaac\launch_windows.ps1 -Dual -Horizon 600
```

在 WSL 仓库目录运行：

```bash
.venv/bin/python -m integrations.isaac.probe \
  --endpoint 127.0.0.1:50051 --steps 400 --record-video \
  --output artifacts/isaac_dual_franka
```

省略服务端 `-Dual` 可启动单臂，再使用客户端 `--steps 40`（不带 `--record-video`）复验。服务就绪文件默认为 `artifacts/isaac_remote_ready.json`；连接前看本次进程输出的 ready 信息，避免把旧就绪文件视为存活证明。

正常客户端 Close 会退出服务；本次验收后的服务已正常结束，没有安装后台守护进程。下一次使用重新运行上述启动命令。跨机器仍使用 SSH 隧道到服务的 loopback 端口；本次证明的是同一物理机器上 Windows ↔ WSL 的跨系统通信，不包含外网延迟与远程部署验收。

## 代码与运行记录

- `integrations/isaac/launch_windows.ps1`：当前机器及可指定环境的启动入口。
- `serve.py` / `preflight.py`：Windows D3D12、真实依赖导入预检、单双臂选择。
- `demo_scene.py` / `adapter.py` / `contract.py`：真实双臂、CPU 物理、共享步进、相机与状态契约。
- `probe.py`：真实 RPC、重复请求、seed、时钟与 RGB-D 验证，客户端 MP4 录制。
- `record_dual_franka.py`：独立录制入口同步修正图形后端与镜头单位；本次最终视频使用 `probe.py`，没有将独立入口标为已复验。
- `tests/remote/test_isaac_contract.py`：新增缺依赖拦截、双臂共享步进、非法右臂动作原子拒绝测试。
- `docs/SETUP.md`：当前机器启动方法与接口边界。

运行记录包包含最终单/双臂进程日志、探针结果与逐步轨迹、RGB-D 最后一帧、视频元数据、环境前后清单、依赖检查、CPU 回归日志、源文件快照和本次环境整理脚本。MP4 单独交付，避免在记录包中重复存放。

未完成且不计入本次验收：BEHAVIOR 任务、任务专家迁移、抓取/搭建成功率、全局接触对、snapshot/restore、批量并行环境、自动重连。现有三项核心目标——可启动的真实 Isaac 服务、WSL 五 RPC 通信、真实双 Franka MP4——均已通过。

## 参考与历史

- [NVIDIA Isaac 5.1 Franka 教程](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/core_api_tutorials/tutorial_core_adding_manipulator.html)
- [NVIDIA Isaac 5.1 Camera 文档](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html)
- [本次实施前检查](ISAAC_REMOTE_CONFIG_AUDIT_20261002.md)
- [原最小通信计划](REMOTE_SIM_IMPLEMENTATION_PLAN_20260924.md)
