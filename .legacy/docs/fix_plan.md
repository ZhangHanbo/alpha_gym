# alpha_gym 全量问题修复计划

> 状态：已实施并验收（当前工作树，详见 `fix_completion_report.md`）  
> 制定日期：2026-09-15  
> 范围：当前工作树中的框架核心、Runtime V2、SceneSpec、仿真后端、benchmark、工具脚本、测试、依赖与仓库治理  
> 基线：`uv run --frozen pytest -q` 为 294 passed / 1 skipped；`ruff check` 通过；`mypy alpha_gym` 为 159 errors / 40 files

## 1. 目标与完成标准

本计划的目标不是逐个打补丁，而是恢复四条可长期维护的系统边界：

1. `benchmarks.make()`、统一评测器与 Runtime V2 之间有稳定、可版本化、可测试的调用契约。
2. TaskSpec、SceneSpec 与实际仿真世界只有一个权威配置来源，backend 不再各自猜测或静默降级。
3. 可复用功能进入 `alpha_gym` 包内；`tools/` 和 `examples/` 只负责参数解析、调用和展示。
4. 新 checkout、wheel 安装和 CI 环境都能复现依赖、任务注册、测试及关键 benchmark 路径。

全部整改完成时必须同时满足：

- 已标记 `implemented` 的任务能够通过统一 `run_one()` 至少完成一个 episode。
- 每个注册 runtime 在构造时通过真实协议检查，而不是只检查 metadata。
- 不支持的 backend/feature 在构造前得到结构化拒绝，不进入半可运行状态。
- SceneSpec 声明的物理、相机和机器人字段要么被 backend 实现，要么在 capability 检查中明确拒绝。
- benchmark 配置错误、代码异常和真实任务失败在结果中可区分。
- 包内 mypy 达到零错误；CI 中 pytest、ruff、mypy、wheel smoke test 均为强制门禁。
- 项目功能不依赖个人绝对路径、未登记的第三方目录或进程级 `sys.path`/monkey-patch。
- 源码仓库不再跟踪 DB/WAL、日志、缓存及 LaTeX 中间产物；基础 wheel 不被大型机器人资产无边界膨胀。

## 2. 问题台账

| ID | 严重度 | 问题 | 主要修复阶段 |
|---|---|---|---|
| I-01 | P0 | Runtime V2 任务无法通过 `run_one()`，`reset` 与 `step` 调用约定冲突 | M1 |
| I-02 | P0 | `CausalDualFrankaEnv` 缓存为 Runtime V2，但缺少 `robot_state/entity_state/contacts` | M1 |
| I-03 | P0 | `benchmarks.make()` 将所有 V2 metadata 硬编码到双 Franka factory | M1 |
| I-04 | P1 | `make()` 根据 metadata 返回不同协议对象，公共返回类型不稳定 | M1 |
| I-05 | P1 | 双 Franka 同时存在动态 SceneSpec、手工 world 和未使用 YAML，容易漂移 | M2 |
| I-06 | P1 | TaskSpec embodiment 与 SceneSpec robot 可不一致，检查对象和加载对象不同 | M2 |
| I-07 | P1 | ResetSpec、RobotSpec 多个公开字段无人消费 | M2 |
| I-08 | P1 | capability gate 错报 Isaac 支持，且 optional dependency 异常隔离不完整 | M3 |
| I-09 | P1 | SceneSpec 的质量、摩擦、阻尼、相机等字段跨 backend 语义不一致 | M3 |
| I-10 | P1 | render、state round-trip、add_actor、joint qpos 等违反 SimBackend 契约 | M3 |
| I-11 | P1 | DR 抽象要求 fail-fast，具体 backend 却默认 skip；table friction 目标错误 | M3/M4 |
| I-12 | P1 | projection、success predicate、expert import 吞掉所有异常，污染评测语义 | M4 |
| I-13 | P1 | 核心资产编译、T08 编排和 acceptance 控制逻辑放在脚本/示例中 | M5 |
| I-14 | P1 | PDDLStream/Fast Downward 未锁定、未登记，且修改全局 `sys.path` | M6 |
| I-15 | P2 | registry、TaskSpec 全局可变，评测器临时修改共享 spec，存在并发污染 | M1/M4 |
| I-16 | P2 | 大模块职责过载，validation/examples 依赖私有方法和内部状态 | M5 |
| I-17 | P1 | SceneSpec 校验不足；spawn 拒绝采样失败后仍接受非法重叠位置 | M2 |
| I-18 | P1 | 包发布 `py.typed`，但 mypy 有 159 个错误，类型不能作为可靠契约 | M7 |
| I-19 | P1 | 测试未覆盖真实 Runtime V2 评测和 Isaac assembly，存在空测试 | M1/M3/M7 |
| I-20 | P1 | 大量关键文件未跟踪，缓存/DB/日志被跟踪，缺少 CI 和资产发布策略 | M0/M6/M7 |

## 3. 目标架构决策

### 3.1 双层 runtime API

保留两个明确入口，禁止一个入口隐式返回两种协议：

- `make(task_id, backend=...) -> tuple[TaskSpec, SimBackend]`：兼容现有评测、策略与数据工具，永远返回 Gymnasium 五元组语义的 `SimBackend`。
- `make_runtime(task_id, backend=...) -> tuple[TaskSpec, SimRuntimeV2]`：面向具名多机器人和 typed state/action 的新 API。

Runtime V2 任务通过正式的 `RuntimeV2SimBackendAdapter(SimBackend)` 接入旧评测器。adapter 必须拥有：

- 注册得到的 action adapter，不猜测 frame、单位或机器人顺序；
- `StepResult -> Gymnasium 5-tuple` 转换；
- reset options 的显式支持矩阵；
- 完整或明确拒绝的 state/save/restore、DR、render、named-entity API；
- 统一的 ownership/close 语义。

### 3.2 显式 factory registry

增加独立 registry：

```python
RuntimeFactorySpec(
    runtime_id="causal_dual_franka.pybullet.v2",
    api_version=2,
    supported_backends=("pybullet",),
    build_runtime=...,
    build_legacy_adapter=...,
)
```

TaskSpec 只保存可序列化的 `runtime_id`，不再通过自由格式 metadata 决定控制流。注册时立即验证 runtime、scene、backend、success predicate、horizon 和 taxonomy。

### 3.3 SceneSpec 单一事实来源

引入 `SceneProvider`：静态场景从 YAML 加载，随机/程序生成场景由 provider 根据 seed 生成 `SceneSpec`。实际 world、manifest、capability check 和 reset placements 必须消费同一个 materialized SceneSpec。

对于 legacy 单机器人任务：`TaskSpec.embodiment_name` 必须等于 SceneSpec 唯一 robot 的 embodiment。对于多机器人任务：机器人集合从 SceneSpec 派生，禁止用一个聚合 embodiment 名称冒充场景中的真实机器人列表。

### 3.4 严格能力协商

用结构化 `BackendCapabilities` 替代单个“robot ok”布尔值，至少包含：

- `runnable` 与 backend 安装/版本状态；
- multi-robot、state round-trip、named camera、link-mounted camera；
- mesh/URDF/projection model；
- dynamics 字段与 DR axis；
- scene mutation 和 articulation 支持。

默认严格模式：声明但无法兑现的字段在构造前失败。只有调用方显式选择 `allow_degraded=True` 时才允许降级，并把降级项写入 EvalResult 和 manifest。

## 4. 分阶段实施

## M0：冻结基线与仓库止血

### 工作项

1. 对当前 modified/untracked 文件做清单，区分源码、测试、资产、报告、缓存和临时产物；不在此步骤删除用户数据。
2. 将 `uv.lock`、确认需要发布的新 package/test/scene 文件纳入版本控制。
3. 扩充 `.gitignore`：`artifacts/`、`temp/`、`statistics/`、DB/WAL/SHM、日志、LaTeX 中间文件、构建目录和本地 profiler/cache。
4. 对已跟踪的生成物制定迁移清单：从 Git 索引移除，但保留本地副本；需要长期保存的报告归档到项目云盘或 release artifact。
5. 建立“基础 wheel / 可选资产包 / 运行时下载”三选一的资产 ADR。默认建议基础 wheel 不携带 37 MB+ 的机器人资产，使用带 SHA-256 的可选资产包或显式下载缓存。
6. 建立基线报告：pytest、ruff、mypy、wheel contents、wheel size、任务 registry 快照。

### 验收

- `git status` 中不存在不明来源的关键实现文件。
- 新 clone 能依靠仓库声明还原锁定环境。
- CI/打包不会自动摄入 `artifacts`、数据库或个人工作目录。

### 回滚边界

只调整跟踪与忽略策略，不删除本地内容；每类生成物单独提交，便于恢复索引状态。

## M1：修复 Runtime V2 与统一评测主链路

### 工作项

1. 在 `simulations/runtime_v2.py` 补齐运行时校验：
   - `ActionCommand.contract/frame` 合法性；
   - RobotState、EntityState、Contact、CameraFrame、StepResult 的 shape、finite、copy/immutability 校验；
   - protocol 版本常量和兼容性检查。
2. 让 `CausalDualFrankaEnv` 直接实现并公开 `robot_state()`、`entity_state()`、`contacts()`；不要求调用方访问 `world`。
3. 将 `reset` 约定统一为 `seed: int | None` 和受版本控制的 typed options；不可支持的 option 返回结构化错误。
4. 新建真正继承 `SimBackend` 的 V2 adapter；补齐 `step`、render、close、state 和 action conversion。
5. 增加 runtime factory registry，删除 `benchmarks.make()` 中对 `causal_dual_franka` 的硬编码 import。
6. 让 `make()` 永远返回 SimBackend，让 `make_runtime()` 永远返回 SimRuntimeV2；补 overload/type annotations。
7. `run_one()` 不再修改共享 `spec.sim_kwargs`：使用 immutable copy/`dataclasses.replace()` 传递 observation override。
8. 定义评测异常分类：`unsupported`、`configuration_error`、`runtime_error`、`policy_error`，避免把构造 bug 标成普通 skipped。

### 必须新增的测试

- 真实 `make_runtime(causal_dual_franka)` 满足 `isinstance(runtime, SimRuntimeV2)`。
- 真实 `make(causal_dual_franka)` 返回 `SimBackend` adapter。
- `run_one(..., episodes=1)` 完成 episode，不出现 reset/step 形态错误。
- adapter 的 action contract、机器人顺序、frame 错误均 fail-fast。
- 同一 TaskSpec 并发构造不会互相修改 `sim_kwargs`。
- 未注册 runtime_id、错误 api_version、unsupported backend 在构造前失败。

### 验收

- I-01～I-04、I-15 的主链路部分关闭。
- 新增测试在不启动 GUI 的 CPU 环境稳定运行。

## M2：统一 TaskSpec、SceneSpec 与 world 所有权

### 工作项

1. 为双 Franka 建立唯一 `SceneProvider`；删除未被使用的空实体 YAML，或将其改成真正的模板并由 provider 显式加载，二者只能保留一种权威形式。
2. `CausalDualFrankaEnv` 不再手工根据 `CausalSceneSpec` 重新拼装另一套对象参数；`DualFrankaWorld.from_scene_spec()` 消费 materialized SceneSpec。
3. manifest 直接序列化实际用于建 world 的 SceneSpec，并记录 provider/runtime/backend/version/SHA-256。
4. 注册时验证：
   - single-robot TaskSpec embodiment 与 SceneSpec robot 一致；
   - multi-robot task 只能走 Runtime V2；
   - robot/entity/camera 名称全局唯一；
   - success projection 引用存在且长度正确；
   - horizon、频率、尺寸、质量和动力学参数处于有效范围。
5. 明确处理 ResetSpec：实现 `qpos_overrides`、`object_placements`、`randomization_keys`，或者在下一 major version 删除；在此之前禁止“声明后 warning 并忽略”。
6. 明确 RobotSpec 字段消费位置：controller 由 runtime/controller registry 解析，collision profile 由 backend adapter 解析，home/initial qpos 由 reset pipeline 解析。
7. 修复 `sample_spawns`：
   - 预先登记所有 fixed placements；
   - rejection sampling 超限后抛 `SpawnSamplingError`；
   - 校验 bounds、实体几何半径和 min separation；
   - 消除实体声明顺序对结果的影响。
8. 补全 schema validation 和 migration：尺寸/shape/finite/range、四元数归一化、camera width/height、projection pair 长度、schema 版本字段门控、YAML 顶层类型和错误定位。

### 必须新增的测试

- TaskSpec/SceneSpec embodiment 不一致时注册失败。
- materialized SceneSpec 与 world manifest 哈希一致。
- 不可能满足的 spawn 条件稳定抛错，不再返回重叠结果。
- fixed/random entity 调换声明顺序仍产生等价约束结果。
- 每个 schema version 的合法、非法和迁移 fixture。
- ResetSpec 每个公开字段均有消费测试。

### 验收

- I-05～I-07、I-17 关闭。
- 场景物理参数只在一处定义，manifest 能证明运行时实际消费的配置。

## M3：重建 backend capability 与契约一致性

### 工作项

1. 增加 `BackendCapabilities` 与 `check_scene_support(scene) -> CapabilityReport`。
2. capability checker 必须隔离所有 optional dependency 异常，包括 `ImportError/ModuleNotFoundError`，并返回 unsupported reason，不能让一个 backend 的缺包破坏其他 backend 查询。
3. Isaac 在 `assemble/reset/step/render` 真正实现并通过 live test 前，标记为 `translation_only`，不得出现在 runnable backend 列表。
4. 实现 Isaac assembly 后再开放 backend：固定支持版本，建立可运行机器 CI 或定期硬件验证任务；当前空测试改为真正调用 `assemble()`。
5. 建立 SceneSpec 字段到 backend 的支持矩阵。ManiSkill/Isaac 对 mass、friction、restitution、damping、table friction、projection model 等必须实现或严格拒绝。
6. named camera：
   - PyBullet 从 SceneSpec camera 生成 view/projection，不再固定视角；
   - ManiSkill 能按 name 获取 sensor；
   - link-mounted/fisheye 未实现时 capability 阶段拒绝。
7. state contract：定义完整快照 schema，包括机器人 qpos/qvel/base、actors、articulations 和 backend RNG/step counter；每个支持 backend 做 round-trip 测试。
8. `add_actor/add_articulation` 要么按抽象接口支持 URDF/mesh/primitive 和完整 pose，要么从稳定公共 ABC 移出到可选 capability protocol。
9. 统一 `get_joint_qpos` 类型：无 joint 返回 ndarray，指定 joint 返回 float，使用 overload 明确表达。
10. 校验 `sim_freq/control_freq > 0` 及整除/调度策略，禁止通过整数除法静默改变控制频率。

### 必须新增的测试

- 最小依赖子进程中 capability 查询不会因缺少 PyBullet/ManiSkill/Isaac 崩溃。
- `supported_backends()` 只列真实 runnable backend。
- 每个 backend 的 named camera 选择、未知相机拒绝、state round-trip。
- SceneSpec 每个动力学字段的应用测试或 unsupported 测试。
- 双机器人场景在 legacy backend 构造前 fail-closed。

### 验收

- I-08～I-10、I-19 的 backend 部分关闭。
- “支持”严格等于可以构造、reset、step、render/observe 和 close。

## M4：评测、DR 与错误语义收敛

### 工作项

1. `apply_dr()` 默认 `strict=True`；未知或不支持 axis 抛 `UnsupportedDRAxisError`。需要矩阵尽量运行时，由评测器显式传 `allow_partial=True`，并将 applied/skipped axis 写入结果。
2. 修复 PyBullet table friction：通过具名 SceneSpec handle 修改 table，而不是 legacy `_plane`；ground 与 table 使用不同 DR axis。
3. projection 构造期验证绑定；运行时只捕获预期的 `StateUnavailableError`，其余程序异常继续抛出。
4. success registry 未知名称、predicate bug 和缺失输入分别使用不同异常/状态；不再全部转换为 False。
5. `_load_scripted()` 只捕获明确的 optional dependency 导入错误，保留 traceback/cause；策略不存在与策略代码损坏分开报告。
6. EvalResult 增加 `failure_kind`、`exception_type`、`degraded_features` 和 machine-readable diagnostics；科研汇总默认排除 configuration/runtime error cell。
7. registry 和 TaskSpec 改为只读快照：注册后冻结，metadata/sim kwargs 使用 immutable mapping；测试专用 override 通过显式 context/factory 参数注入。
8. 清理 runtime 对 supervisor/expert 私有 API 的调用，为 collision findings、orientation、motion primitives、collateral metrics 建立公开协议。

### 必须新增的测试

- predicate 内部异常被记录为 configuration/runtime error，而不是任务失败。
- 缺 sensor 与错误 binding 可区分。
- DR strict/partial 两种模式及 result provenance。
- owned-scene table friction 确实改变 table dynamics。
- broken expert import 保留原始错误类型。

### 验收

- I-11、I-12、I-15 剩余部分关闭。
- benchmark success rate 中不混入基础设施和配置故障。

## M5：脚本瘦身与模块解耦

### 工作项

1. 将 `tools/build_dual_flexiv_visual_lod.py` 拆为：
   - `alpha_gym.asset_pipeline.flexiv_lod`：数据模型、mesh/collision 构建、校验、manifest、缓存；
   - `alpha_gym.cli.build_flexiv_lod`：参数解析和摘要输出；
   - `tools/` 中仅保留兼容 wrapper，并给出弃用周期。
2. 将 T08 的 solve/execute/audit/render 流程移入 benchmark 包的 `runner.py`/`recording.py`；提供 `run_t08(config) -> T08RunResult`。脚本只解析参数并调用。
3. 为 dual Flexiv 创建 TaskSpec/runtime factory，接入 registry、统一评测和 capability gate；不再只能从脚本运行。
4. 将双 Franka acceptance 的 `_dual_action/_move_dual`、碰撞恢复和成功判定移入 `benchmarks/.../acceptance` 或公共 motion skill 模块；example 只选择 case、路径和展示格式。
5. 用局部 `CachedNpzArchive`/loader abstraction 代替对 `NpzFile.__getitem__` 的进程级 monkey-patch；关闭 archive 时释放缓存。
6. 为 validation/recording 暴露只读公开接口：object handles、collision findings、robot states、episode object ids；禁止读取 `_episode_object_ids`、`_collateral_motion` 和 expert 私有方法。
7. 拆分超大模块：
   - `expert.py`：task planning、motion primitives、phase state machine、result/report；
   - Flexiv `executor.py`：skill executors、scheduler、safety/audit；
   - composition `dataset.py`：schema、writer、index、population；
   - `rollout.py`：policy loop、recording、validation、result serialization。
8. 在 `pyproject.toml` 增加 console entry points，确保 wheel 安装后可调用；保留旧脚本一个发布周期并发出 deprecation warning。

### 必须新增的测试

- 包内 asset builder 使用小 fixture 完成 deterministic manifest 测试。
- T08 包级 API 可在无视频模式下运行，并且不读取 private attributes。
- acceptance primitives 有单元测试，example 只做 smoke test。
- Npz 缓存不修改全局类，两个并发 archive 相互隔离。
- wheel 安装环境中所有 console entry point 可显示 help 并导入。

### 验收

- I-13、I-16 关闭。
- `tools/`/`examples/` 中不再保存唯一实现或科研判定逻辑。

## M6：第三方依赖、路径和发布治理

### 工作项

1. 为 PDDLStream 选择并记录固定来源。推荐方案：登记为固定 commit 的 git submodule，并在许可证清单中记录版本；若改用包依赖，则必须锁定不可变版本/hash。
2. Fast Downward 通过独立 subprocess/adapter 调用，不把 translator 目录插入全局 `sys.path`；构建步骤、版本、二进制 hash 和平台约束写入 preflight。
3. 消除顶层 `tools` 模块名冲突；所有内部导入使用 `alpha_gym.*` 命名空间。
4. `flexiv-rearrangement` extra 明确声明 PDDLStream、planner、视频与 mesh 依赖；缺依赖时 capability/preflight 给出安装命令。
5. 删除个人绝对路径默认值。source root、auditor、asset cache 通过 CLI 参数、项目配置或环境变量传入；默认路径必须基于包资源或 XDG cache。
6. 建立资产发布策略：manifest、来源、许可证、hash、LOD 版本、下载缓存与离线模式；基础包不得递归吞入未经预算的大目录。
7. 构建 wheel 后在全新临时虚拟环境验证：不依赖源码 checkout、相邻仓库或当前工作目录即可 import、列任务、运行最小 backend。
8. 更新 README/SETUP：只给出锁定环境和正式 entry point，去除个人 shell/PYTHONPATH 假设。

### 必须新增的测试

- fresh clone/submodule 初始化后的 PDDL preflight。
- wheel-only subprocess 不包含 repo root `sys.path` 时完成 import 和任务构造。
- 缺 planner/asset 时得到结构化、可操作的错误。
- wheel 内容与大小预算测试；资产 hash/provenance 测试。

### 验收

- I-14、I-20 的依赖与打包部分关闭。
- 所有运行路径均可由锁文件、extra、submodule commit 或资产 manifest 解释。

## M7：类型系统、测试矩阵与 CI 门禁

### 工作项

1. 增加 mypy 配置。先区分第三方 stub 缺失与内部类型错误；第三方仅做最小、带注释的 module override，禁止全局 `ignore_missing_imports` 掩盖内部问题。
2. 按边界清零错误：runtime contracts → scene/task spec → backends → evaluation → benchmark → datasets/baselines。
3. 对所有公共方法补精确返回类型、overload 和 Optional 收窄；numpy arrays 使用 shape 文档/typing alias，外部输入在边界转换和复制。
4. 在类型清零前，CI 采用“总错误数不得增长 + touched modules 必须零错误”；最终切换到全包零错误。
5. 建立 CI jobs：
   - ruff format/check；
   - mypy；
   - minimal-dependency unit tests；
   - locked CPU full tests；
   - Runtime V2/legacy adapter contract tests；
   - wheel build + isolated install smoke；
   - generated file、超大文件、secret 和 dirty-codegen guard。
6. 建立可选 backend matrix：PyBullet 必跑；ManiSkill 走可运行 CPU smoke；Isaac 在专用 runner 上运行，未配置 runner 时明确显示 not validated，不用空测试冒充。
7. 删除/修正 vacuous tests：Isaac test 必须实际调用 assembly；Runtime V2 测试必须用真实环境，不只检查 metadata/fake object。
8. 增加 API compatibility tests，冻结 `make/make_runtime/reset/step/render/state/apply_dr` 的签名、返回结构和异常类型。
9. 对超大模块设置渐进式复杂度/文件体积告警，不以机械行数失败代替设计评审，但阻止继续无边界增长。

### 验收

- I-18、I-19、I-20 剩余部分关闭。
- `mypy alpha_gym` 零错误；所有 CI required checks 通过。
- 新 API 的兼容性由测试保护，不能通过 metadata 或宽泛 `Any` 绕过。

## 5. 建议 PR 顺序与依赖

| PR | 内容 | 依赖 | 合并门槛 |
|---|---|---|---|
| PR-01 | 复现测试、异常分类、禁止 shared spec mutation | 无 | 当前失败被测试稳定复现 |
| PR-02 | Runtime factory registry + 真实 SimRuntimeV2 实现 | PR-01 | protocol contract tests 通过 |
| PR-03 | Legacy adapter + `make/make_runtime/run_one` 收敛 | PR-02 | 双 Franka 一 episode E2E 通过 |
| PR-04 | SceneProvider + 双 Franka 单一 SceneSpec/world | PR-03 | manifest/scene/world 一致性通过 |
| PR-05 | SceneSpec 强校验、spawn 修复、ResetSpec 落地 | PR-04 | schema/property tests 通过 |
| PR-06 | BackendCapabilities + optional dependency 隔离 | PR-03 | supported 等于 runnable |
| PR-07 | PyBullet/ManiSkill camera、state、dynamics、DR 修复 | PR-05/06 | backend contract suite 通过 |
| PR-08 | Isaac 状态降级；后续独立 PR 完成真实 assembly | PR-06 | 不再误报 runnable |
| PR-09 | projection/success/expert fail-fast 与 EvalResult provenance | PR-03/07 | 错误不再计入失败率 |
| PR-10 | asset builder、T08 runner、acceptance 迁入包内 | PR-03 | scripts 仅为薄 CLI |
| PR-11 | PDDLStream/Fast Downward 固定与路径清理 | PR-10 | fresh clone planner smoke 通过 |
| PR-12 | 包资产策略、entry points、wheel-only 验证 | PR-10/11 | isolated wheel smoke 通过 |
| PR-13 | 仓库生成物治理与文档更新 | M0 决策 | 无数据丢失、Git 清洁 |
| PR-14 | mypy 清零、CI 全面门禁 | 前述 PR | 全部门禁 required |

不要把 PR-02～PR-09 合成一个大改动。先用测试固定外部行为，再逐层替换内部实现，保持每个 PR 都能独立回滚。

## 6. API 兼容与迁移策略

1. 当前 `benchmarks.make()` 保持名称，但从下一补丁版本起稳定为只返回 SimBackend。
2. 新增 `make_runtime()`；直接依赖当前 V2 隐式返回行为的调用方提供一个发布周期 deprecation warning 和迁移说明。
3. `RuntimeV2SimBackendFacade` 更名为 `RuntimeV2SimBackendAdapter`，旧名保留 alias 一个发布周期。
4. SceneSpec schema 升级时保留明确 migration function；禁止悄悄改变已有字段单位或默认值。
5. `apply_dr` 从默认 skip 改为 strict 属于行为变更：先增加显式参数和 warning，下一 minor version 切换默认值。
6. 已弃用脚本保留 wrapper，输出对应 console entry point；确认下游迁移后再删除。
7. EvalResult 新字段只追加不删除；旧 `status/reason` 保留，但科研汇总改用 machine-readable `failure_kind`。

## 7. 测试与验证矩阵

| 层级 | 重点 | 运行环境 |
|---|---|---|
| Schema unit | shape/range/version/migration/spawn property | 最小 Python 依赖 |
| Contract unit | runtime、adapter、backend、异常类型 | CPU + fake backend |
| Optional dependency | 缺 PyBullet/ManiSkill/Isaac/planner 时 fail-closed | 隔离 subprocess |
| Backend integration | reset/step/render/state/DR/dynamics | PyBullet/ManiSkill CPU |
| Runtime E2E | 双 Franka 经 `make_runtime` 与 `run_one` | PyBullet headless |
| Benchmark E2E | T08 无视频快速路径和完整计划/执行路径 | planner-enabled runner |
| Isaac live | assemble/reset/step/render | 专用 Isaac runner |
| Packaging | sdist/wheel 内容、大小、isolated install、entry points | 临时 venv |
| Static | ruff、mypy、公共 API snapshot | 所有 PR |
| Reproducibility | manifest/hash/seed/cross-backend tolerances | nightly/专用 job |

跨 backend parity 不应要求浮点逐位一致；应按字段定义容差，并分别验证“初始化输入一致”“物理能力等价”“结果在声明容差内”。无法等价的 feature 必须进入 capability/degradation report。

## 8. 风险与回滚策略

- **接口迁移风险**：通过 adapter、alias、warning 和 API snapshot 测试控制；禁止一次删除旧入口。
- **场景行为变化**：修复 SceneSpec 单一来源可能改变现有轨迹。修复前冻结若干 golden manifests/seed traces，变更后审查差异并显式升级 benchmark version。
- **科研指标变化**：fail-fast 会减少“可计分”cell 数量，但这是修复错误统计。旧结果保留 provenance，禁止与新版本无标识混合汇总。
- **资产迁移风险**：先校验 hash 和远端归档，再调整 Git 跟踪；不直接删除本地资产。
- **planner 供应链风险**：固定 commit、许可证和 binary provenance；Fast Downward 运行在 subprocess，设置资源上限。
- **mypy 改造风险**：禁止为了清零而大面积 `Any`/ignore；按公共边界分批收紧。

每个阶段应有独立 feature flag 或可回退 adapter。任何导致 golden behavior 改变的提交，都必须更新 benchmark/runtime/schema 版本并附迁移说明。

## 9. Definition of Done

只有满足以下全部条件，才可以宣布本次问题修复完成：

- 问题台账 I-01～I-20 均有对应合并提交、测试和关闭证据。
- 双 Franka `implemented` 任务通过统一评测完成至少一个确定性 episode。
- 真实 runtime 通过结构协议和行为契约测试。
- SceneSpec、world、manifest 对同一 seed 的机器人、实体、相机和动力学配置一致。
- capability 查询不会误报未实现 backend，也不会因无关 optional dependency 崩溃。
- DR、projection、success 和 policy 错误不会被静默计作任务失败或 nominal cell。
- `tools/`、`examples/` 不再持有唯一的功能实现；wheel 中存在正式 CLI。
- fresh clone/wheel 环境可以复现任务注册和最小运行路径。
- pytest、ruff、mypy、wheel smoke、仓库卫生检查全部通过。
- `.gitignore`、资产策略、第三方依赖、开发文档和迁移文档已同步更新。

## 10. 第一批立即执行任务

建议第一批只做下面五件事，以最小改动解除主链路风险：

1. 为当前 Runtime V2 `run_one()` 失败加入回归测试。
2. 给 `CausalDualFrankaEnv` 补齐真实 `SimRuntimeV2` 方法并添加结构检查。
3. 引入 runtime factory registry 和 legacy adapter，稳定 `make()` 返回类型。
4. 停止 `run_one()` 修改共享 TaskSpec，建立明确错误分类。
5. CI 增加上述真实端到端测试，阻止任务在不可评测时被标记为 `implemented`。

完成这批后，再进入 SceneSpec 单一来源和 backend parity 改造；不要在主链路仍断裂时先做大规模文件拆分。

## 11. 实施结果（2026-09-15）

本计划中的 M0～M7 已在当前工作树实施。I-01～I-20 均已有代码修复、自动化测试或明确的 fail-closed 边界；其中 Isaac Lab 在没有 live assembly 验证前保持 `translation_only`，不会被误报为 runnable backend。

最终门禁结果：

- `pytest -q`：299 passed、1 skipped；skip 为显式可选环境，不是空测试冒充通过。
- `ruff check alpha_gym tests tools examples`：通过。
- `mypy alpha_gym`：143 个源码文件零错误。
- `uv build`：sdist 与 wheel 构建通过；wheel 为 12,142,648 bytes。
- wheel-only smoke：从临时安装目录导入，发现 33 个任务，并完成双 Franka Runtime V2 构造、reset、机器人状态和实体名称读取。
- Franka 桌面物块放置 E2E：通过，包含跨工作区空中交接；视频 269 帧、12 FPS、22.417 秒。
- Flexiv T08 PDDL 长程 E2E：通过，8/8 物理动作和全部最终谓词通过；视频 277 帧、15 FPS、18.467 秒。

详细问题关闭证据、接口决策、构建结果和视频校验值见 `fix_completion_report.md`。本次没有清理、覆盖或提交开始工作前已经存在的用户改动；commit/PR 拆分仍由仓库维护者按第 5 节建议执行。
