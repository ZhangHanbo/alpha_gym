# alpha_gym 修复完成与端到端验收报告

> 状态：完成（当前工作树）  
> 验收日期：2026-09-15  
> 对应计划：`fix_plan.md`

## 1. 结论

`fix_plan.md` 中 M0～M7 的工程整改已完成，并通过静态检查、全量测试、构建、wheel-only 导入验证以及两条真实 PyBullet 端到端任务。核心功能已从脚本迁入 `alpha_gym` 包，Runtime V2、legacy adapter、SceneSpec、backend capability、评测错误语义、PDDLStream 集成和资产发布边界均有正式接口与回归测试。

Isaac Lab 当前被诚实标记为 `translation_only`：在专用硬件和 live assembly 门禁完成前，它不会出现在 runnable backend 列表中。这是 fail-closed 的稳定能力边界，不是静默降级。

## 2. 问题关闭摘要

| 问题 | 关闭证据 |
|---|---|
| I-01～I-04 Runtime 主链路 | 增加严格 Runtime V2 数据契约、runtime factory registry 和 `RuntimeV2SimBackendAdapter`；`make()` 稳定返回 `SimBackend`，`make_runtime()` 稳定返回 V2；真实 reset/step 测试通过。 |
| I-05～I-07、I-17 场景与 reset | 双 Franka 由唯一 SceneProvider/YAML materialize，world 与 manifest 消费同一 SceneSpec；四元数、尺寸、频率、名称与版本严格校验；reset 的 qpos、物体放置和随机化字段均落地；无解 spawn 直接抛错。 |
| I-08～I-10 backend 契约 | `BackendCapabilities` 区分 runnable/translation-only；可选依赖隔离；named camera、状态往返、动力学字段和关节返回类型按能力实现或明确拒绝。 |
| I-11～I-12、I-15 评测语义 | DR 支持 strict/partial provenance；table 与 ground friction 分离；projection、predicate、policy 错误不再被宽泛捕获；EvalResult 区分 configuration/runtime/policy/task failure；注册表返回不可变快照。 |
| I-13、I-16 功能误置和耦合 | T08 solve/execute/audit/render、Franka acceptance video、Flexiv LOD builder 已进入包；`tools/`/`examples/` 仅作兼容入口；用局部 `CachedNpzArchive` 取代全局 monkey-patch；公开 object/collision/collateral API 取代私有字段访问。 |
| I-14、I-20 依赖与发布 | PDDLStream 固定为 submodule/锁定元数据，Fast Downward 仅在隔离 worker subprocess 中加载；移除个人路径；默认使用包内 Flexiv LOD 和来源/许可证/哈希 manifest；补齐 extras、lock、CI 和正式 console scripts。 |
| I-18～I-19 类型与测试 | `mypy alpha_gym` 零错误；增加 Runtime V2、SceneSpec、reset、双机器人 fail-closed、双 Franka/Flexiv integration 和 E2E 覆盖；CI 强制 ruff、mypy、pytest、build、wheel smoke。 |

## 3. 稳定接口与模块边界

- `benchmarks.make(...) -> tuple[TaskSpec, SimBackend]`
- `benchmarks.make_runtime(...) -> tuple[TaskSpec, SimRuntimeV2]`
- V2 的 action/state/contact/entity/camera/result 数据在边界校验 shape、finite、版本并复制为只读数组。
- runtime 通过显式 `runtime_id` 注册，不再从自由格式 metadata 猜测 factory。
- `SceneSpec` 是机器人、实体、相机、质量、摩擦和 reset placement 的单一事实来源。
- backend 先完成结构化 capability negotiation，再构造运行环境；不支持项返回可诊断错误。
- T08 提供包级 `run_t08(T08RunConfig) -> T08RunResult` 与 `alpha-gym-flexiv-t08`。
- Franka acceptance 提供包级 runner 与 `alpha-gym-franka-acceptance-video`。
- Flexiv LOD 构建提供 `alpha-gym-build-flexiv-lod`；wheel 默认携带受控、可审计的 LOD 资产。

## 4. 自动化门禁

| 门禁 | 结果 |
|---|---|
| `pytest -q` | 299 passed、1 skipped、1 个 SAPIEN 软件 Vulkan 提示；无失败 |
| `ruff check alpha_gym tests tools examples` | 通过 |
| `mypy alpha_gym` | 143 个源码文件零错误 |
| `uv build` | wheel 与 sdist 构建通过 |
| wheel 大小 | `alpha_gym-0.6.0-py3-none-any.whl`：12,142,648 bytes；SHA-256 `e9e3159522223424fe742f136ecc98cb43c64c03a08205b72d88aff4a1b1e141` |
| wheel-only smoke | 从临时 wheel 安装目录导入；列出 33 个任务；双 Franka Runtime V2 构造、reset、状态和实体查询通过 |

## 5. E2E-1：Franka 桌面物块摆放

- 指令：把左侧源区中等大小的绿色方块放到右侧目标区。
- 路线：`left_to_right_air_handover`。
- 行为：左臂抓取并规范化姿态，双臂以独立双侧接触完成受力交接，右臂移动到目标区后放置。
- 结果：成功；1,432 个控制步；最终位置 `[0.4209, -0.3436, 0.0248]`，目标 `[0.4200, -0.3400, 0.0248]`。
- 安全证据：双臂接触与 load transfer 均通过；无物体 attachment constraint；最大旁物位移为 0。
- 视频：`artifacts/final_e2e_20260915/franka/franka_tabletop_block_placement_e2e.mp4`
- 视频规格：768×432，269 帧，12 FPS，22.417 秒，1,622,144 bytes。
- SHA-256：`7277dbd0086382c2ea2044927b4aa8ca2a267d899eb72053e776b9633239b637`
- 机器可读报告：`artifacts/final_e2e_20260915/franka/e2e_report.json`

## 6. E2E-2：Flexiv PDDL 长程复杂任务

选择 T08 作为当前 benchmark 中最长、组合技能最多的场景：将 plate 放入 tray、bowl 放入 bin、打开 drawer、将 mug 放入 drawer、关闭 drawer。

- 符号规划：PDDLStream Adaptive + Fast Downward A*/LM-cut。
- 运动规划：MPlib/OMPL RRTConnect。
- 计划代价：8；符号求解耗时 0.0513 秒；6 个运动计划；关节空间路径长度 8.9081 rad。
- 物理调度：`PICK plate` → `PLACE tray` → `PICK bowl` → `PLACE bin` → `OPEN drawer` → `PICK mug` → `PLACE drawer` → `CLOSE drawer`。
- 结果：8/8 action audits 通过；29,790 个物理步；任务物体约束数量为 0。
- 最终谓词：`in(plate_0,open_tray)`、`in(bowl_0,open_bin)`、`in(mug_0,drawer)`、`closed(drawer)`、`objects_above_table`、`all_actions_passed` 全部为 true。
- 视频：`artifacts/final_e2e_20260915/flexiv_t08/T08_three_object_rearrangement_e2e.mp4`
- 视频规格：960×720，277 帧，15 FPS，18.467 秒，1,593,875 bytes；本次执行实时渲染。
- SHA-256：`8cf9e59f22e135587f7c3701b308573270e3e82d6e92b6d35319c493e60b8109`
- 机器可读报告：`artifacts/final_e2e_20260915/flexiv_t08/e2e_report.json`

## 7. 仓库状态说明

实施开始时工作树已经包含大量 modified/untracked 文件。本次保留了这些用户改动，没有做 destructive cleanup、staging、commit 或 history rewrite。实现与验收已在当前工作树完成；如需进入主分支，应由仓库维护者按照 `fix_plan.md` 第 5 节的依赖顺序拆分、审阅并提交 PR。
