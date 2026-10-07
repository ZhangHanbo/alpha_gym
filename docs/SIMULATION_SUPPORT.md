# 仿真支持范围

本表描述代码注册与入口；任务运行结果另见带日期的验收报告。
原始失败种子保留，接口运行通过与任务成功分别统计。

| 仿真后端 | 注册任务 | 当前集成 | 限制 |
|---|---|---|---|
| PyBullet | `object_centric.causal_dual_franka_v1`；`long_horizon.causal_dual_flexiv_t08_v1` | Runtime V2、双 Franka 抓放与组合程序、Flexiv T08、5 RPC | 组合任务是同一环境上的 258 个定义；专家成功率需物理验收 |
| Isaac Sim 5.1 | 无上述注册任务 | 独立包 `alpha-gym-isaac`：单/双 Franka 5 RPC、CPU PhysX、RTX RGB-D、训练数据动作迁移 | 独立诊断/迁移集成；不宣称支持完整 benchmark 或 BEHAVIOR；开环迁移有物理差异 |
| SAPIEN 3 | 无 | 原生 CPU PhysX + Vulkan 引擎验证 | 没有 alpha_gym 任务适配器，不能用于本项目任务评测 |

请求未实现的后端必须抛 `UnsupportedRuntimeBackendError`，不得回退 PyBullet
并标成 Isaac/SAPIEN。同样，CPU 测试替身不计入真实物理或 RTX 验收。
本版本的任务发布范围为 PyBullet；独立 Isaac 集成作为独立能力交付。
三引擎任务等价仍需实际新增适配器及对应物理验收，文档更新不能替代实现。

## 代码边界

- `alpha_gym/`：任务、Runtime V2、PyBullet、数据/评测；兼容 facade 和
  `causal_dual_franka_composition/legacy_schema.py` 仍有生产调用，必须保留。
- `packages/alpha-gym-remote/`：只依赖 numpy/grpc/protobuf 的通信 SDK。
- `packages/alpha-gym-isaac/`：独立场景、控制、Provider、真实物理/渲染执行。
  `TabletopScene` 共享几何与相机，`PhysxScene` 与 `ReplayRenderer` 分别实现
  动作执行和状态参考渲染；物理 runtime 不继承录制器。
- `integrations/isaac/`：Windows 安装/启动入口和兼容 CLI；不放可复用物理功能。
- `tools/`、`examples/`：用户入口与示例；验收中的一次性诊断位于忽略的 artifacts。
- `.legacy/diagnostics/`：合成测试动画及已被包内实现替代的旧录制器。
- `surveys/`、历史报告：保留研究与数据来源，尚未批量迁移；不是运行依赖。

参阅 [安装说明](SETUP.md) 和 [历史逐文件审计](CODE_STRUCTURE_FREEZE_AUDIT_20261007.md)。
