# 历史仿真接口对照表

1.0 的目录、能力范围和评测资格见 [Benchmark cards](BENCHMARKS.md) 和 [运行时指南](ENVIRONMENTS.md)。下表保留旧注册表和历史验收入口。

本表描述代码注册与入口；任务运行结果另见带日期的验收报告。
原始失败种子保留，接口运行通过与任务成功分别统计。

| 仿真后端 | 注册任务 | 当前集成 | 限制 |
|---|---|---|---|
| PyBullet | `object_centric.franka_dual_pnp_v1`；`long_horizon.flexiv_rearrange_v1` | Runtime V2、双 Franka 抓放与组合程序、Flexiv T08、5 RPC | 组合任务是同一环境上的 258 个定义；专家成功率需物理验收 |
| Isaac Sim 5.1 | `mobile.mobile_push_v1`（显式启用） | MobilePush 的 BEHAVIOR/OmniGibson 场景、36 自由度 Autolife、Runtime V2 和 5 RPC；原有单/双 Franka 诊断 | MobilePush v1 保留原始终态评价，正式评测仍取决于归档就绪状态；GPU 验收见 [MobilePush](MOBILE_PUSH.md) |
| SAPIEN 3 | 无 | 原生 CPU PhysX + Vulkan 引擎验证 | 没有 alpha_gym 任务适配器，不能用于本项目任务评测 |

请求未实现的后端必须抛 `UnsupportedRuntimeBackendError`，不得回退 PyBullet
并标成 Isaac/SAPIEN。同样，CPU 测试替身不计入真实物理或 RTX 验收。
默认评测任务使用 PyBullet。MobilePush 使用独立启用的 Isaac 服务和原始 v1 任务归档。
三引擎任务等价仍需实际新增适配器及对应物理验收，文档更新不能替代实现。

## 代码边界

- `alpha_gym/`：任务、Runtime V2、PyBullet、数据/评测；兼容 facade 和
  `franka_dual_pnp_compose/legacy_schema.py` 仍有生产调用，必须保留。
- `alpha_gym/remote/`：RemoteSim 协议、客户端和服务端。
- `alpha_gym/simulations/isaac/`：Isaac 场景、控制、Provider、真实物理和渲染执行。
  `TabletopScene` 共享几何与相机，`PhysxScene` 与 `ReplayRenderer` 分别实现
  动作执行和状态参考渲染；物理 runtime 不继承录制器。
- `tools/isaac/` 和 `tools/mobilepush/`：Isaac 主机安装、启动与 MobilePush 验收入口。
- `tools/examples/`：用户示例。验收中的一次性诊断位于忽略的 artifacts。
- `.legacy/diagnostics/`：合成测试动画及已被包内实现替代的旧录制器。
- `surveys/`、历史报告：保留研究与数据来源，尚未批量迁移；不是运行依赖。

参阅 [安装说明](SETUP.md) 和 [历史逐文件审计](CODE_STRUCTURE_FREEZE_AUDIT_20261007.md)。
