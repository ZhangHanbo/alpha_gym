# Alpha Gym MobilePush 功能与端到端回归

以下是 Windows MobilePush 接入的固定验收清单，同时保留仓库已有的 Linux、RemoteSim、Franka 和 replay 回归。每项保留独立结果。CPU 替身通过说明接口和状态机符合约定。原生 Isaac 通过才证明目标机的物理、资产与相机链路可用。

## 覆盖矩阵

| 层级 | 功能与通过条件 | 固定入口 |
|---|---|---|
| 构建与分发 | 源码通过 Ruff 与类型检查。安装后的 Linux/Windows wheel 能导入客户端、显示自带入口帮助，RemoteSim 客户端与仿真依赖可分环境安装。 | [CI 的 quality、remote、windows-wheel](../.github/workflows/ci.yml) |
| 配置与启动 | 资产与 Kit appdata 可分开配置，默认旧布局仍兼容。Windows AMD64、Linux x86-64 可进入原生预检。版本不符、未接受许可、缺少资产或不支持的主机应阻止启动。 | [预检用例](../tests/remote/test_mobile_push_preflight.py)、Windows 启动器的 `-Preflight` |
| 场景和归档 | same-room 与 cross-room 可按 ID 加载，同一物理时钟只由一个场景管理。原始机器人、场景和目标来自冻结归档。摘要或协议不匹配应报错。 | [归档与 benchmark](../tests/remote/test_mobile_push_benchmark.py) |
| 传输和生命周期 | Describe 返回 36 个关节名及 72 维命令。Reset 恢复对象及底盘状态且零步。一次合法命令只推进规定物理子步。越界命令在写入前拒绝，达到 horizon 后返回 truncated。实际步数错误使会话失效。 | [MobilePush Provider 回归](../tests/remote/test_mobile_push_provider.py)、[RemoteSim 测试](../tests/remote) |
| 相机 | 原相机和俯视相机按描述发现，未声明相机被拒绝。重复 Render 不推进时钟，步进后帧号同步，重置与关闭均释放旧相机。 | [相机回归](../tests/remote/test_mobile_push_provider.py) |
| 评价 | 同时检查目标物体与辅助物体，按稳定窗口验收。对照冻结归档和原有监视器语义，避免把执行器返回成功当作物体达标。 | [终态评价和稳定性用例](../tests/remote/test_mobile_push_benchmark.py) |
| 原生 Windows E2E | 新启动的 Isaac 服务加载指定三物体归档。先做零步 reset 和越界拒绝，再 reset 后执行种子 23 的 180 条有界指令。必须测到机器人状态变化、720 个物理子步、6 秒原生时钟及 90 帧同步 640×480 RGB。俯视画面要有空间细节和跨帧变化。输出 6 秒 H.264 MP4、控制轨迹和 JSON，客户端最后关闭专用服务。 | [原生 acceptance](../tests/e2e/test_mobile_push_native.py) |
| 仓库回归 | PyBullet 行为与闭环执行、训练 smoke、数据与 replay 测试继续按原入口运行。ManiSkill 原生测试仍通过单独开关显式启用。 | `python -m pytest -q -m "not gpu"`，以及 [ManiSkill 原生回归](../tests/integration/test_maniskill_replay_native.py) |

任务成功率和跨平台逐状态一致性是独立验收。当前原生测试用随机控制验证链路，终态成功判定由可控 fixtures 验证，暂未冻结真实推动策略和通过阈值。

## 运行方法

提交前先运行快速功能集，再运行常规回归。长时双 Franka 闭环可以单独运行便于记录耗时，不能把排除该文件的结果当成全量通过。

```bash
python -m pytest -q tests/remote
python -m pytest -q -m 'not gpu'
```

在已配置且已接受 Isaac 许可的 Windows 环境，用 [部署指南](MOBILE_PUSH.md#windows-overhead-recording) 启动**专用于本次测试**的服务器，选择 `same_room_house_upper_living_room_0_setup_a` 和 `-Camera topdown`，horizon 大于 180。等待服务器 ready 后，在有 RemoteSim、FFmpeg 和 FFprobe 的客户端运行：

```bash
ALPHA_GYM_TEST_MOBILE_PUSH_NATIVE=1 \\
ALPHA_GYM_MOBILE_PUSH_ENDPOINT=127.0.0.1:50051 \\
ALPHA_GYM_MOBILE_PUSH_MANIFEST=/path/to/v1/manifest.json \\
ALPHA_GYM_MOBILE_PUSH_OUTPUT=artifacts/mobilepush-native-run \\
python -m pytest -q tests/e2e/test_mobile_push_native.py
```

输出目录必须是新目录，可省略并使用 pytest 临时目录。测试会关闭它连接的服务。每次执行请启动新服务。未启用时公共 CI 明确跳过该用例。显式启用后，端口、资产、编码器或相机缺失都判为失败。
