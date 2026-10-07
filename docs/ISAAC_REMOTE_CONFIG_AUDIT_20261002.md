# Isaac 本机与远程通信配置检查

检查日期：2026-10-02。对象：Windows `behavior` 环境、WSL 的 `alpha_gym`、现有 BEHAVIOR/openpi 通信代码和运行产物。

## 结论

**Windows Isaac 仿真及渲染已有真实运行产物，Windows↔WSL 双向 TCP 本轮实测通过。按 alpha_gym 原先约定的五个同步 RPC 检查，当前配置仍未完整。**

当前没有发现默认端口 50051 / 8000 的服务监听，两端连接探测均未成功。因此本轮验证了依赖、源代码、历史产物和临时端口的传输能力，没有复验正在运行的 Isaac 会话，也没有运行新的物理或渲染任务。

## 检查结果

| 项目 | 结果 | 证据与边界 |
| --- | --- | --- |
| Windows Isaac 安装 | 已安装 | `behavior`：Python 3.11.16、Isaac Sim 5.1.0.0、Kit 107.3.1.206797、OmniGibson 3.9.3 |
| 真实仿真与渲染 | 已有历史实跑证据 | R1Pro 视频和 `turning_on_radio` 结果；最长视频 3,225 帧、107.5 秒 |
| Windows↔WSL 网络 | 本轮双向通过 | 两个临时 loopback TCP 监听器完成请求与响应；不是 gRPC 或仿真验收 |
| WSL alpha_gym 客户端 | 依赖可导入 | SDK 0.1.0、grpcio 1.78.0、protobuf 6.33.6 |
| Windows alpha_gym 服务端依赖 | 缺失 | `grpc`、`google.protobuf`、`alpha_gym_remote` 在 `behavior` 的普通 Python 中均 `ModuleNotFoundError`，对应 distribution 也未安装 |
| 当前在线服务 | 本轮未发现 | 默认端口 50051 / 8000 连接失败；未提供另一个在用地址 |
| 五个 RPC 的真实 Isaac 验收 | 待完成 | 已有 `probe.py`，但当前检查范围内未找到真实 Isaac 的成功 probe 记录 |
| 双 Franka 远程任务 | 尚未接入 | gRPC Provider 仍为单 Franka；双 Franka 录制脚本是独立入口 |
| Windows 包依赖一致性 | 未通过 | `pip check` 返回 1，共 6 项版本冲突，详见下表 |

9 月 26 日“Windows 尚未安装可运行 Isaac”的检查结果已经过时。本次应以 `C:\Users\admin\miniforge3\envs\behavior\python.exe` 为准，不能继续以当时安装失败的 `isaac-alpha-render` 环境判断当前状态。

## 两套通信入口

### BEHAVIOR/openpi

代码位于：

- Windows：`D:\projects\BEHAVIOR-1K\OmniGibson\omnigibson\eval\eval.py`。
- WSL：`/home/zhb/projects/behavior-openpi/scripts/b1k/serve_b1k.py`。

连接方向为：Windows 仿真客户端把观测通过 WebSocket + MessagePack 发给策略服务，策略服务返回动作，Windows 侧继续执行 `env.step`。默认服务端口是 8000，具有 `/healthz` 和策略 reset 消息。这条 reset 重置的是策略状态，不等于 alpha_gym 的远程环境 Reset RPC。

现有两份短程 eval 日志明确写着 `Loaded 1 policy instance(s) (batched): local`，对应 21 步的本地零动作 smoke test。它们能证明场景和渲染运行，不能用作跨系统策略推理证据。

`eval_pi05_full_20260926` 有 3,225 步结果和匹配帧数的视频，但结果 JSON 没有记录通信地址、策略后端或握手信息，所在目录未发现配套连接日志。结合用户已跑通通信的说明，这很可能是用户所指路径；**仅凭该目录名和视频，本轮不独立确认它当时使用了哪个远程端点。**

### alpha_gym 的远程仿真接口

入口是 `integrations/isaac/serve.py`，提供 Describe、Reset、Step、Render、Close，由 WSL 客户端控制 Windows 的仿真生命周期及步进。

- 默认固定监听 `127.0.0.1:50051`，没有 `--host` 参数。
- WSL `.wslconfig` 为 `networkingMode=mirrored`；本轮已用临时端口验证两端 loopback 互通。该结果不涵盖外部机器访问或所有端口的防火墙规则。
- 当前场景为 `diagnostic.isaac_franka_cube_v1`，单 Franka 的动作维度为 8（7 个关节目标及夹爪宽度）。
- `record_dual_franka.py` 不经过这套 RPC；其存在不能证明双臂远程控制已经完成。
- 现有 preflight 本轮在 Windows 返回 `can_attempt_launch=true`。它只检查 Python、Isaac 版本和平台，没有检查通信包是否可导入，也没有验证 RTX 或物理运行，不能作为配置完整性的判据。

## 环境依赖冲突

本轮执行：`C:\Users\admin\miniforge3\envs\behavior\python.exe -m pip check`。

| 包 | Isaac 声明的版本 | 当前版本 |
| --- | --- | --- |
| packaging | 23.0 | 25.0 |
| click | 8.1.7 | 8.5.0 |
| Pillow | 11.3.0 | 11.0.0 |
| psutil | 5.9.8 | 7.2.2 |
| typing_extensions | 4.12.2 | 4.16.0 |
| websockets | 12.0 | 17.1 |

这些是依赖声明冲突，不等于这六个包已经引起运行故障。尤其当前 BEHAVIOR 的网络代码使用 `websockets.asyncio.server` 和新的连接参数，不能不经验证就把环境全部降到 Isaac 的声明版本。本轮没有安装、升级或降级任何包。

## 历史实跑产物

根目录：`D:\projects\BEHAVIOR-1K-demo`。

| 视频 | ffprobe 检查结果 | 对应结果 |
| --- | --- | --- |
| `omnigibson_r1pro_smoke.mp4` | H.264，640×368，75 帧，5 秒 | R1Pro 场景 smoke |
| `eval/videos/turning_on_radio_301_0.mp4` | H.264，672×448，21 帧，0.7 秒 | local policy，success=false |
| `eval_rgbd/videos/turning_on_radio_301_0.mp4` | H.264，672×448，21 帧，0.7 秒 | local policy，success=false |
| `eval_pi05_full_20260926/videos/turning_on_radio_301_0.mp4` | H.264，672×448，3,225 帧，107.5 秒 | JSON steps=3225，success=false |

最后一项的任务失败不能直接归因为通信或安装问题。它说明这次 rollout 没有达成任务成功条件。上述产物也不是双 Franka 场景的验收视频。

## 完成原先最小目标所需的剩余工作

1. 保存现有可运行环境的依赖快照，明确上述冲突的兼容性处理；为 Windows 端安装独立 `alpha-gym-remote` SDK 及其依赖。无需引入 ROS、LeRobot 或新的推理系统。
2. 启动 Windows 的 `integrations.isaac.serve`，记录解释器、ready 文件、端口和依赖版本。在 WSL 执行现有 `integrations.isaac.probe`，实测五个 RPC、seed reset、真实关节运动、RGB-D 与步号对齐，以及 Close。该 probe 会重置并关闭服务，应使用独立验收实例。
3. 若验收目标仍为先前要求的双 Franka 视频，再将双臂场景接入 Provider 并保存真实 RGB 帧、轨迹和 MP4。BEHAVIOR/R1Pro 的已有视频不能替代这项交付。

这些是待完成项，本轮仅检查配置，没有声明它们已执行。

## 本轮证据

- `artifacts/isaac_config_audit_20261002/audit.json`：版本、导入结果、默认端口探测、双向临时 TCP 探测、视频信息及 SHA-256、源码 SHA-256、pip check 输出。
- `artifacts/isaac_config_audit_20261002/windows_preflight.json`：Windows preflight 原始结果。
- `artifacts/isaac_config_audit_20261002/pip_check.txt`：依赖冲突原文。
- 临时探测脚本：`temp/isaac_config_audit_20261002.py`。所有探测监听器均已退出。

本轮没有修改仿真、通信或策略代码，没有重启已有仿真任务，没有把临时 TCP 测试标记为 Isaac 端到端验收。
