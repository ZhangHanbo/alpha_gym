# 49a906c 版本复审与问题关闭状态

审阅对象：`fix/freeze-audit-20261007`，提交 `49a906c`；对照 2026-10-07 的工程审计 F01–F10、公平性审计 A01–A08，以及 2026-10-08 的 Isaac 位置验收。

**结论：多项原始漏洞已修复，但不能认定之前的问题全部解决，当前仍不适合冻结为通过验收的研究 benchmark。** 全量测试重跑为 **279 通过、6 失败、0 跳过**；严格物理任务失败保留。此外，本次复审复现了安全间距切换和冻结源码绑定两处遗漏。

本轮只审阅和验证，没有调整业务代码、控制增益、阈值、失败断言或数据。全量测试在 10 月 8 日执行，10 月 9 日完成边界复核；期间被审阅的业务源码未变。原有 `third_party/pddlstream` 工作区修改保持原状。

## 仍需修复的两处遗漏

### R01 P1 普通任务也启用了交接专用安全间距

位置：`alpha_gym/benchmarks/causal_dual_franka/env.py:97–104`、`simulations/pybullet/collision.py:52–63`；默认参数在 `simulations/pybullet/config.py:64–68`。

`set_task()` 为两臂同时授权接触任务物体。碰撞监视器把“两臂授权同一物体”解释为交接阶段，因此任意普通任务设置完成后，双臂预测安全间距即由 **6 mm 变成 0.25 mm**。这与代码注明的“仅在交接时使用较小间距”不一致。任务接触权限和临时交接状态被同一个字段承载，不能独立表达。

复现分两部分，不能混为实际碰撞：

1. 在真实 PyBullet 环境中截取生产 `getClosestPoints` 调用参数：设置任务前查询距离 `0.006`，设置普通任务后 `0.00025`，没有执行交接。
2. 向该查询注入一个 **1 mm 正间隙**的合成接触点：设置任务前有 1 项 clearance finding，设置后为 0。这验证判定范围变化，不声称机器人实际发生了该间隙或深穿透。

原 A06 的掌部 21 mm 豁免、指尖无限深度豁免确实已删除；真实子步穿透检查也仍在。因此本问题不能表述成“又放任了 21 mm 穿透”。它是预测安全配置适用范围的漏洞，会使声明的安全协议与执行条件不一致。

修复应将目标物接触权限与交接间距状态分开；由可观测、统一的任务/接触规则进入和退出交接状态，并适用于专家及策略。测试应覆盖普通同侧任务、交接进入/退出，以及两档间距之间的正间隙反例。不能简单通过缩小全局配置消除差异。

### R02 P1 冻结协议未绑定实际加载的实现

位置：`alpha_gym/benchmarks/causal_dual_franka/evaluation.py:63–71,112–137,158`。

冻结和运行校验使用传入 `root/alpha_gym` 的文件哈希，但实际调用的是 Python 已导入的 `CausalDualFrankaEnv` 和 `ClosedLoopDualFrankaExpert`。代码没有验证两者来自同一源码树。安装 wheel 后从另一份 checkout 启动，或 `--root` 指向错误目录时，可能记录源码 A 的指纹而执行源码 B。

本次构造一个仅含无关 Python 文件的独立源码目录，冻结该目录，再调用生产 `run_frozen_protocol`。它接受了协议并执行 **2 个真实 Bullet 用例，各 1 个控制步**：

- 协议记录哈希：`025eeadfc8d98a12fe9a594550af70624218a33b00be19cd3927919b4ef1c2c1`
- 实际主包源码哈希：`bbf34e7620a4a813b10baafa1d504ce224ac0a802cd133f3f9d6d54d2d83bb84`
- 两者不同，运行仍完成。这不是成功率实验，两个用例只用于验证源码绑定。

已有“源码目录变更后拒绝运行”和“协议内容被改后拒绝运行”测试仍通过，但未覆盖上述加载路径错配。需要从实际导入模块/发行包解析实现身份，并校验用户给出的 root 与执行模块来源一致；错误应在创建物理环境前拒绝。服务端与客户端分离时，应分别记录并核对实现身份。

Isaac 位置探针目前自动记录客户端包哈希，descriptor 记录引擎版本和驱动参数，尚无自动的服务端实现哈希握手。上一轮另行保存并校验了 `tested_server_sources.json`，本次再次核实一致；所以这处自动化缺口不推翻那次已经人工核验的原始运行记录。

## A01–A08 逐项复核

| 原问题 | 当前状态 | 本次核验与剩余边界 |
|---|---|---|
| A01 测试集参与调优、oracle 与感知成绩混淆 | **部分关闭** | 文档和评测角色已区分；`evaluate_policy` 仅提供图像、proprio、原始语言，相关测试通过。历史污染不能逆转，未完成独立新任务族评测；冻结实现绑定仍有 R02。 |
| A02 loader 混合 split、归一化污染 | **原漏洞已修复** | 必选 split/audit 模式、混合 row group 逐行过滤、episode 元数据一致性、跨根指纹交集检查、train-only 统计和默认无 teacher history 均有通过的测试。指纹依赖可信元数据，不能把此接口描述为对恶意数据的安全沙箱；跨目录训练入口仍须调用交集检查。 |
| A03 训练动作与真实控制不一致、专家隐藏调力 | **新控制/记录路径已修复，数据迁移未完成** | 公共位置/速度模式确实执行对应电机控制；真实 18D 命令和 measured Cartesian motion 分开；夹爪力显式记录。真实 Bullet 控制/回放测试通过。旧 v7 标签未得到无损修复，默认训练入口拒绝旧格式；全量 v2 再生及接触任务回放仍待验收。 |
| A04 专家越过预算 | **原漏洞已修复** | 1 步预算的真实反例现在只执行 1 步并失败；位置、速度、恢复路径共享执行边界；恰好预算成功与终止后拒绝执行测试通过。 |
| A05 地下/悬持物体被误判成功 | **原漏洞已修复** | 高度、支撑、释放、线/角速度和 5 个不同控制步稳定检查由在线及离线共享。地下、悬空、未释放、运动、重复查询负例均通过。 |
| A06 深穿透豁免与统计不完整 | **部分关闭** | 指尖 2 mm、其他机器人接触 10 μm 边界和逐物理子步统计有效；瞬时违规锁存及恢复后仍拒绝继续执行的测试通过。但 R01 的间距切换仍需修复；“零违规”仍不等于全局几何零穿透。 |
| A07 IK 异常损坏关节速度 | **原漏洞已修复** | `franka.py:272–356` 用 finally 恢复 q/dq；真实 Bullet 注入 IK 异常，0.3 rad/s 速度恢复测试通过。 |
| A08 巨型专家和宽松恢复 | **部分关闭** | expert 从 2,223 行拆为 834 行，motion 329、handover 694、release 496；接触 fallback 限制为 20 mm，并要求目标物手部接触和姿态条件。职责拆分改善，但总策略仍约 2,378 行，恢复消融/独立泛化证据尚不足，严格物理失败仍在。 |

相关生产路径：`controllers.py:26–165`、`supervisor.py:336–490`、`composition/rollout.py:176–244`、`composition/loader.py:22–106,176–183`、`placement.py`、`env.py:179–212,273–315`。这些修复不是通过删掉失败断言获得的。

`handover.py:534,536` 仍直接写机器人目标缓存，是封装的遗留耦合。`FrankaArm.set_targets()` 在这里仅更新缓存，后续执行仍经公共动作和物理循环；本次未发现它导致免费物理步或未记录的实际命令。因此不把这两行直接定性成伪造成功，但后续宜让 motion 层持有目标状态，减少对底层缓存的依赖。

## 本次全量复测

命令：

```bash
.venv/bin/pytest -q tests --junitxml=artifacts/version_review_20261008/pytest.xml
.venv/bin/ruff check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/ruff format --check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/mypy alpha_gym
```

| 检查 | 结果 |
|---|---|
| pytest | **285 项：279 通过、6 失败、0 跳过；258.05 秒** |
| Ruff | 通过 |
| 格式 | 221 个 Python 文件通过 |
| mypy | 100 个主包源文件通过；不代表独立 Isaac 包的完整类型检查 |

6 项失败与公平性修复后的记录一致：

| 测试 | 当前失败 |
|---|---|
| 空中交接 left_to_right | 221 步，SAFETY_VIOLATION |
| 空中交接 right_to_left | 236 步，SAFETY_VIOLATION |
| 中央源区最大物体 rank=2 | 1,131 步，TRACKING_TIMEOUT |
| composition test_id_02 | segment 1，SAFETY_REJECT，右指尖/物块预测距离 -2.04 mm |
| composition train_pair_04 | segment 2，TRACKING_TIMEOUT，姿态误差 1.1454 rad |
| composition test_semantic_00 | segment 0，TRACKING_TIMEOUT，位置误差 87.5 mm、姿态误差 0.1622 rad |

增加的 2 项通过来自 Isaac 位置适配测试，不能把 277→279 解释为物理失败项已修复。CI 的 quality job 运行这些 E2E，当前不能宣称 CI 全绿。此次是当前开发环境全量重跑，没有重新进行干净机器安装或 258 个定义全矩阵物理验收。

## 三引擎与历史工程问题

| 范围 | 当前事实 |
|---|---|
| PyBullet | 已有 Franka、Flexiv T08 注册任务；控制契约修复有效，但 6 项严格 E2E 仍失败。历史 258/258 属于旧控制条件下的开发回归，不能用于证明当前全部通过。 |
| Isaac | 新 18D 位置命令已在真实 Windows Isaac↔WSL 执行；动态 RMS **0.0210054 > 0.020 rad**，性能验收仍失败。无速度控制、任务奖励、碰撞监督及完整注册任务适配；旧动作迁移失败不因接口通过而自动解决。 |
| SAPIEN | 保留真实引擎物理/渲染验证记录，但仍无 alpha_gym 任务适配器。 |

Isaac 原始 NPZ 本次重新计算得到动态峰值 0.041164 rad、静态末段最大值 0.00354769 rad、同引擎回放差异 0 rad，与原报告完全一致；Provider/scene/serve 等源码哈希也与实测快照一致。**本次是数值与源码证据复核，没有重新启动 GPU 仿真。**

工程审计 F01–F10 中，SciPy 依赖声明、异常清理、失败报告保存、Isaac 独立包/场景与录制分离、格式 gate 和普通加载链禁用 pickle 的改动仍在，相关回归本次通过。源码及必要第三方补丁已纳入可追溯结构。之前报告中的 clean checkout / wheel / T08 实测属于历史证据，本次不重新计为新验收。

`.legacy` 已有旧录制器和合成测试动画；活跃的 `legacy_schema.py`、兼容 facade、资产、PDDL、Protobuf 和许可证继续保留是合理的。`integrations/isaac` 主要是兼容入口/PowerShell，新的位置 Provider 和探针在可导入包内，未发现把新控制业务隐藏在一次性 artifact 脚本中的情况。研究来源和历史报告保留，不需要为了“目录干净”再次批量搬迁。

项目顶层许可证选择仍未完成；mypy 非 strict 且主包与独立包覆盖不同；较大的专家/数据模块仍有维护压力。这些不应被“Ruff 通过”替代解释。

## 冻结前仍需完成

1. 关闭 R01 和 R02，并把本次反例纳入正式回归；保留既有日志，不用修改门槛代替修复。
2. 在固定接触/成功/预算协议下修复 6 项物理 E2E，再独立评估任务鲁棒性；旧回归集继续标为开发集。
3. 完成新动作格式的数据再生和接触任务回放验收，不能继续把旧位姿差标签作为等效控制输入。
4. 根据实际发布范围验收 Isaac 的控制性能、速度/任务能力和 SAPIEN 适配。若只发布 PyBullet，应明确其他引擎为诊断能力，不声称三引擎任务等价。
5. 最终 SHA 上完成干净环境和物理验收，再决定冻结；目前可保存开发检查点，不能称为全部通过的研究发布版。

本次证据目录：`artifacts/version_review_20261008/`，包含 `pytest.log/xml`、`ruff.log`、`format.log`、`mypy.log`、`boundary_probe.py`、`boundary_probe_results.json`、源码错配运行的协议/结果和 `isaac_evidence_recheck.json`。探针中 1 mm 间隙为合成输入，源码错配验证使用真实 Bullet；两者都不计为任务成功率。
