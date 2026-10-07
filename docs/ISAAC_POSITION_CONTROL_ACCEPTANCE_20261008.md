# Isaac 双 Franka 位置控制实机验收

日期：2026-10-08（Asia/Singapore）。基线提交：`53028a3`。本轮新增独立 Isaac 18D 位置适配器和可复用测试入口。

**结论：真实 Windows Isaac → WSL gRPC 链路及位置命令执行通过；动态跟踪 RMS 超过预设门槛，整体验收未通过。** 本报告保留失败结果，不调整阈值或驱动增益来追求通过。不据此冻结研究 benchmark。

## 环境与覆盖范围

- 服务端：Windows 10.0.26200、Python 3.11.16、Isaac Sim 5.1.0.0、RTX 5090、CPU PhysX、D3D12 RTX 渲染。独立 `alpha-gym-isaac-remote` 环境，安装包后 `pip check` 无依赖冲突。
- 客户端：本机 WSL，gRPC 端点 `127.0.0.1:50051`，使用已安装的独立通信 SDK。测试不经过测试替身。
- 场景：双 Franka、地面、方块、800×600 RGB-D 相机；单环境、240 Hz 物理、20 Hz 控制、每控制步 12 个物理子步。
- 测试对象：空载、小幅关节位置运动，夹爪宽度与显式力上限下发。未覆盖全工作空间、不同负载、碰撞安全监督、抓取放置、BEHAVIOR、速度控制或跨引擎动力学等价。
- 测试窗口：2026-10-08 00:50:16 至 00:51:08（UTC+8）。探针正常完成检查后因精度不达标返回退出码 1；服务通过 Close 正常关闭，进程退出码 0。

## 测试前固定的协议

`native_run/protocol.json` 在连接服务、开始物理执行前落盘，包含阈值、步数、范围和客户端包源码 SHA-256。输出目录不可覆盖，失败和异常也保存结果。

动作采用 `dual_franka_joint_position_width_force_v1`，双臂顺序 left/right，每臂是 7 个关节目标 rad、绝对夹爪宽度 m、每指力上限 N，共 18 维。位置和宽度经过显式限幅，每步在 12 个真实 PhysX 子步中插值。仅 reset 写入初始关节状态；动作运行期间没有逐帧恢复参考状态或物体传送。

轨迹一共 320 步：前 40 步 home，接着 240 步两臂反相正弦关节运动，最后 40 步回 home。每关节振幅分别为 `[0.10, 0.06, 0.08, 0.08, 0.10, 0.08, 0.12]` rad，动态段包含两个 6 秒周期。夹爪宽度按轨迹变化，力上限在 8 N 和 20 N 间交换。第二个 episode 重置相同 seed，回放第一个 episode 的实际电机命令。

以下容差是本项目的预设诊断门槛，不是 NVIDIA 保证的性能或行业标准。RMS 和峰值使用动态段全部 14 个关节的逐步状态与目标之差；静态误差只取最终 20 步；回放比较两个 episode 的全部关节状态。

| 检查 | 实测 | 预设要求 | 结果 |
|---|---:|---:|---|
| 动态关节 RMS | 0.0210054 rad | ≤ 0.020 rad | **失败** |
| 动态关节最大误差 | 0.0411640 rad | ≤ 0.080 rad | 通过 |
| 静态末段最大误差 | 0.00354769 rad | ≤ 0.010 rad | 通过 |
| 同引擎电机命令回放最大差异 | 0 rad | ≤ 0.0001 rad | 通过 |

同引擎回放的 0 rad 只表示本次相同软硬件、初态和轨迹的数组比较结果，不代表跟踪误差为零，也不代表跨机器或跨引擎精确确定性。

动态 RMS 按关节展开如下：

| 手臂 | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| left | 0.023254 | 0.014017 | 0.018616 | 0.018566 | 0.023209 | 0.018558 | 0.027840 |
| right | 0.023254 | 0.013942 | 0.018616 | 0.018726 | 0.023209 | 0.018562 | 0.027840 |

## 通信、执行和边界检查

全部通过：

- Describe 声明实际 18D 布局、关节限位、速度上限、驱动参数和支持能力。
- 两臂位置目标及夹爪力上限经过原生控制器读回，与记录的命令一致。力上限读回采用 PhysX articulation 的 `get_max_efforts`；它不是接触力测量。
- 右臂非法力上限 41 N 在任何物理推进前被拒绝；另一臂不会先执行。
- 超关节限位请求被限幅，结果明确记录 `joint_limit_clipped`。
- 已执行步号的重复 Step 被拒绝，不重复推进物理。
- 第 320 步标记 truncated；随后 Step 被拒绝。每次 reset 恢复 home 初态。
- 空闲和 Render 不推进物理时钟；每个 Step 精确推进 12 个物理子步。
- 每个视频帧对应控制步末状态，RGB 非空，深度含有效正值。
- Close 结束交互并正常清理服务。

总计 **641 个控制步、7,692 个物理子步**：其中 1 步是限位检查，另有 320 步轨迹和 320 步回放。此计数不包含启动/reset 内部初始化更新。

第一条轨迹 Step RPC 中位耗时 **34.80 ms**，不含随后的 Render 调用；这个值不作为跨引擎吞吐排名。

视频为真实 RTX 相机输出，H.264、800×600、20 fps、320 帧、**16.000 秒**，帧数与完整解码检查通过。视频只录制第一条轨迹，第二条回放保存完整数值记录。

## 驱动配置与剩余限制

从实际加载资产读取的七个手臂关节 stiffness 均为 22918.3125，damping 均为 4583.66259765625；最大 effort 为 `[87, 87, 87, 87, 12, 12, 12]`。完整关节、速度和驱动属性记录在 `descriptor.json`，本次没有调整增益。动态误差与伺服滞后相符，但本次没有通过参数对照实验确认因果，不把它当作已完成诊断。

原生 Franka 夹爪使用 mimic 结构，加载时两个手指的独立 stiffness 为 `[400, 0]`、damping 为 `[80, 0]`。本次验证两指 effort 上限可设置并读回，不宣称两个独立指尖的真实接触力已校准，也不宣称与 PyBullet 夹爪动力学一致。

新入口通过 `Describe.capabilities` 明确标记 `velocity_control=false`、`collision_supervisor=false`、`contacts=unsupported`、`task_reward=false`。它适合诊断控制和通信；不能作为带安全监督的抓取任务入口。原来 PyBullet 专家的 6 项失败未被本次测试覆盖或修复。

若后续根据这条轨迹调整增益，应将本次轨迹视为开发用例；调整后需要重新固定设置，用未参与调优的振幅、频率、初态和负载做独立验收。不可通过放宽本次门槛把该记录改为通过。

## 代码与软件回归

- `packages/alpha-gym-isaac/src/alpha_gym_isaac/position.py`：18D 位置 Provider、校验、限幅、物理执行和原生读回。
- `demo_scene.py`：保留旧场景入口，增加速度/驱动属性和可选显式 force 下发。
- `position_probe.py`：可复用的真实 Isaac 验收工具、轨迹、数值结果和视频；功能代码放在包内。
- `serve.py` 与 `integrations/isaac/launch_windows.ps1`：新增 `--position-force` / `-PositionForce` 入口；原有 16D 入口保持兼容。
- `tests/remote/test_isaac_contract.py`：增加限幅语义一致性、原子校验、预算和原生读回错误的替身测试。

本轮针对远程接口、位置/速度控制契约和公平性执行边界的 CPU 回归 **64/64 通过**，其中 Isaac 适配文件 18 项测试是其子集，不重复计数。Ruff 与格式检查通过。替身测试结果与上面的真实 Isaac 测试分别记录。

最终 wheel 增补了测试工具及其可选视频依赖。真实服务使用的 `position.py / demo_scene.py / serve.py / adapter.py / contract.py` 与最终源码逐字节一致，校验记录在 `tested_server_sources.json`；实际测试时安装的 wheel 另存 `wheels_tested/`。没有用重新打包替代物理运行。

## 复现

Windows 安装仓库构建的 `alpha-gym-remote`、`alpha-gym-isaac` wheel 后：

```powershell
.\integrations\isaac\launch_windows.ps1 -PositionForce -Horizon 320
```

WSL 安装独立 SDK 和 `alpha-gym-isaac[render]`（本地 wheel 或仓库包）后：

```bash
python -m alpha_gym_isaac.position_probe \
  --endpoint 127.0.0.1:50051 \
  --output artifacts/isaac_position_new_run --video
```

必须用新的输出目录，320 步应与服务 horizon 一致。探针报告整体通过时退出 0，指标失败或异常退出 1，仍保存 `result.json`。

本次本地证据根目录：`artifacts/isaac_position_20261008/`。

| 路径 | 内容 |
|---|---|
| `native_run/protocol.json` | 执行前协议、源码指纹、阈值 |
| `native_run/descriptor.json` | 实际服务与驱动配置 |
| `native_run/result.json` | 原始验收结果与失败指标 |
| `native_run/episode_0.npz`、`episode_1.npz` | 请求、电机命令、关节状态、力上限读回、步数与耗时 |
| `native_run/isaac_position.mp4` | 真实物理运动和 RTX 录制 |
| `server_first.log`、`probe_first.log` | Windows 服务和 WSL 探针运行记录 |
| `cpu_regression.log`、`contract_tests.log` | CPU 回归结果 |
| `tested_server_sources.json`、`evidence_manifest.json` | 服务源码与交付物哈希 |

原生 articulation 位置命令与 effort API 依据：[Isaac 5.1 官方接口文档](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.core.prims/docs/index.html)。本报告的性能数字全部来自上述本地原始记录。
