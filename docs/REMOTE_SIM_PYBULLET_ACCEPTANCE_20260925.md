# 远程 PyBullet 通信端到端验收记录

日期：2026-09-25。结论：**本次约定的 PyBullet 实现与端到端验收已完成。** 实现对应最小计划的 PyBullet 部分：5 个同步 RPC、独立通信包、Runtime V2 代理与两个现有任务适配。Isaac 接入不属于本轮完成声明。

## 交付

- [最终 MP4 演示视频](https://sii-czxy.feishu.cn/file/TSTzbCPsCoZUyNxx7hwcUCnWnDD)：24 秒，1280×800，20 fps，480 帧。
- 本地视频：`artifacts/remote_pybullet_20260925/remote_pybullet_demo.mp4`。
- 运行记录目录：`artifacts/remote_pybullet_20260925/`；压缩包 `remote_pybullet_run_records.zip` 含测试日志、JUnit、两任务逐步 JSONL 轨迹、进程日志、版本与源码指纹、录制清单和本记录。
- 安装与使用说明：[`SETUP.md`](SETUP.md) 的 Remote PyBullet 章节。

视频的 RGB 和深度全部来自独立服务进程通过 gRPC 返回的帧。本地客户端只读取公开状态、发送 Cartesian/夹爪动作并编码画面，未直接访问服务端 world、规划器或专家。叠加文字显示 endpoint、服务端/客户端 PID、控制步号、物理步号与仿真时间。视频按 20 Hz 仿真控制速率播放；不表示整个画面采集管线达到实时 20 fps。

## 已实现内容

1. `packages/alpha-gym-remote/`：独立 wheel；Protobuf 类型与生成代码、有限类型编解码、同步客户端、单实例服务循环。SDK 不依赖根包、PyBullet、Isaac、Torch。
2. `alpha_gym/remote/`：`connect` 与 RemoteRuntimeV2；复用现有 factory/make_backend 构造服务端；状态随 Reset/Step 返回，Render 按需传输 RGB-D。
3. RPC 仅有 Describe、Reset、Step、Render、Close。保留动作契约、两臂顺序、dtype、单位、episode 与步号；不实现自动重试、续接、快照、实时流或任意代码执行。
4. 网络线程投递请求，仿真线程串行修改世界。重复/过期动作和额外并发请求被拒绝；超时不伪造执行成功，未知执行状态会使客户端失效，需显式重启服务。
5. 新增远程测试、独立安装 smoke、CI remote job、示例和部署说明。原任务注册、make/make_runtime、专家、评测与数据集流程未改写。

## 验收证据

| 检查 | 实际结果 |
|---|---|
| 完整 CPU 回归 | **195 passed in 59.82s**；含 18 项新增远程相关测试 |
| 真 TCP 与本地逐步对照 | 两任务 × seed 0/1/1000 × 20 步，共 120 步；相同机器/版本/配置下结果、机器人、实体、接触、RGB-D 数组精确一致 |
| 时间和终止 | 等待与 Render 不推进物理；帧号对齐；horizon 截断和再次 Reset 正常 |
| 故障注入 | 真 PyBullet 执行后延迟回复导致 deadline；只执行 1 次，客户端拒绝继续，服务标为 faulted；重复/旧 episode、busy、服务 kill/restart 均有检查 |
| Ruff | All checks passed |
| Mypy | 92 个源文件检查通过，包含通信包 |
| Protobuf | 使用 grpcio-tools 1.78.0 再生成，文件字节完全相同 |
| 默认 wheel | Python 3.10 独立安装，不含 gRPC/通信 SDK；两个原任务 smoke 通过 |
| SDK-only wheel | Python 3.10；客户端 NumPy 2.2.6，服务端 NumPy 1.26.4；客户端没有 alpha_gym/PyBullet/Isaac/Torch，完整控制与 RGB-D smoke 通过 |
| 视频 | ffprobe 确认帧数/时长/编码；ffmpeg 全片解码无错误；12 帧预览拼图已做视觉检查 |

本次实际网络环境是 **WSL2 内同一主机、独立客户端/服务端进程、loopback TCP**，不是同进程函数替换。尚未进行两台物理机器或 WAN 网络验收，因此不声称已测远距离延迟。部署说明提供 SSH 转发方式。

## 最终演示运行

UTC 时间：2026-09-25T04:38:45.911709+00:00 至 2026-09-25T04:43:22.957122+00:00。两任务各 240 个控制步及 240 次 RGB-D 请求，最后一步均正确 truncated；每条轨迹记录 action、状态、步号、时间、图像 SHA-256 与调用耗时。

| 场景 | 控制步 | 各臂最大末端位移 | Step RPC p50 / p95 | 原始 RGB 尺寸 |
|---|---|---|---|---|
| 双 Franka | 240 | left: 0.1360 m / right: 0.1360 m | 13.59 / 15.08 ms | 384×288 |
| 双 Flexiv | 240 | right: 0.1359 m / left: 0.1359 m | 19.77 / 23.28 ms | 960×720 |

位移相对 Reset 后初始位置统计；每臂均通过 `0.02 m < 位移 < 0.20 m` 的演示检查。RPC 耗时包括控制请求往返及其服务处理，不包含独立 Render、视频编码，不作泛化性能承诺。

首轮采用循环回程轨迹时，Flexiv 左臂最大初始位置偏移达到 0.391 m。通信/帧号检查未失败，但该画面未作为最终交付；最终改用单程向外、向上的动作，并加入位移上限。`first_take_*` 保留首轮清单与轨迹，清单明确标记 superseded；未改动现有控制器。这次演示证明通信与物理动作，不证明抓放、搭建或完整任务成功。

## 复现命令

在仓库根目录运行：

```bash
uv sync --inexact --extra remote --extra dev --extra data --extra video
.venv/bin/pytest -q -m 'not gpu'
.venv/bin/python examples/remote_sim/demo.py --steps 240 \
  --output artifacts/remote_pybullet_reproduction
```

示例服务会自行选择空闲 loopback 端口，客户端连接 ready 文件给出的 endpoint；每个服务 Close 后退出。脚本依赖系统 ffmpeg/ffprobe。单独启动服务及跨机器连接命令见 SETUP；协议源码和编解码测试可作为其他模拟器适配的边界。

## 版本与范围

- 代码基线：`fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d`；本轮实现位于未提交工作区，实现源码 SHA-256 见 `validation_manifest.json`。不是声称该基线提交已包含本轮实现。
- 主验收 Python：3.11.15 (main, Jun 23 2026, 15:19:43) [Clang 22.1.3 ]。
- PyBullet 3.2.7，NumPy 1.26.4，gRPC 1.78.0，Protobuf 6.33.6。
- 系统：`Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.31`。
- 最终视频 SHA-256：`daeaa2847066d21ed822630d9205c73aa59415aa2d2802f190ef4159c0f69a1b`。
- 支持单实例、单可信控制者、固定场景、默认相机。连接丢失后需停止/重启服务；不实现透明恢复。
- 未引入 LeRobot、ROS/Zenoh、策略服务、任务迁移或 Isaac 占位实现。
