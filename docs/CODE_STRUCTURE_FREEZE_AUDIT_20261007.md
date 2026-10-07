# alpha_gym 代码、目录结构与版本冻结审计

审计日期：2026-10-07。审计对象：当前工作区，基准提交 `fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d`，声明版本 `0.6.0`。**这不是对该提交本身的验收：远程通信、Isaac 集成等代码仍在未提交工作区。** 配套运行结果见 `SIMULATION_ACCEPTANCE_20261007.md`。

## 1. 结论与范围

目前不宜宣布“三种 simulation 的所有任务均通过”并打稳定版本标签。核心 PyBullet 包和独立通信 SDK 能构建、能在隔离环境安装并运行；真实 Windows Isaac ↔ WSL 通信也通过。但存在可复现的干净测试环境依赖缺失、物理任务失败，以及 SAPIEN 任务适配缺失。可以保留此次审计快照，修复冻结阻塞项后再验收提交。

本次对 787 个业务源码、资产、配置、测试及研究文件建立逐文件保留/归档清单，对其中 188 个 Python 模块做 AST、导入、规模与可疑模式检查；人工复核注册、Runtime V2、PyBullet 世界/动作/接触、任务专家、数据生成/验证、评测入口、远程协议/服务、Isaac 适配/动作执行、构建/CI 和资产引用链。运行回归、隔离 wheel、真实物理、视频及故障路径探针。此范围不等于形式化正确性证明，也不包括逐行审计第三方引擎、二进制和整个 Git 历史。

逐文件结果：[FILE_RETENTION_MATRIX_20261007.csv](https://sii-czxy.feishu.cn/file/VJPzbIpGAozNruxHRtfchRFknCg)（原始副本 `artifacts/freeze_audit_20261007/file_inventory.csv`）；AST/哈希：`source_inventory.json`。787 的统计不含第三方 checkout、虚拟环境、忽略的运行产物和本地 `.agents` 工具包。后文另列这些目录，不能把它们当成不存在。

## 2. 确认的问题（按冻结影响排序）

| 编号 | 级别 | 问题与证据 | 最小修复 / 复验条件 |
|---|---|---|---|
| F01 | P1 | `pyproject.toml:23–36` 的 dev/remote extras 没有 SciPy；`tests/remote/test_isaac_cartesian_controller.py:5` 和 `test_isaac_replay.py:8` 在收集阶段直接导入 SciPy。隔离 main+SDK wheel 环境加 pytest 后，remote 测试出现 2 个 `ModuleNotFoundError`。`.github/workflows/ci.yml:37–40` 同样只安装 dev+remote。随后使用 Python3.10 和 `uv sync --frozen --extra dev --extra remote` 在另一干净目录复现相同2项错误（`logs/ci310_tests.log`）。开发机215项通过掩盖了这项依赖。 | 将软件层 Isaac 测试所需依赖纳入明确 extra/dev 依赖并更新 lock；在干净 Python 3.10、3.11 环境运行对应 CI 命令。不要依赖另一任务偶然安装 SciPy，也不要把所有真实 Isaac 依赖塞进基础包。 |
| F02 | P1 | 当前 Franka 可视验收仅 7/9：中区分配 `TRACKING_TIMEOUT`，右→左空中交接 `DONOR_GRASP_LOST`；258个组合定义首试246通过/12失败；full工程验收8/10通过，抓取矩阵7/9，桌面接力200/200。完整结果见运行报告。Isaac 原动作重跑仅 1/3 放置达标。 | 固定本轮 seed/动作作为失败复现；修复控制/抓取后复跑。不能更换 seed、删除失败片段或仅引用单元测试宣称所有任务通过。若空中交接明确降为实验能力，需要同步 capability、测试和文档声明。 |
| F03 | P1（针对三后端发布承诺） | `alpha_gym/benchmarks/__init__.py:69`、运行时注册只支持 PyBullet。对两个 task 分别请求 isaac/sapien/maniskill 均明确报 UnsupportedRuntimeBackendError。Isaac 为独立诊断和动作迁移集成；SAPIEN 没有任务 adapter。 | 冻结清单必须区分“已注册任务”“独立集成”“引擎探针”。若版本承诺三引擎任务等价，需完成适配后重验；单纯移动文件不能补齐。 |
| F04 | P1（发布可复现性） | `alpha_gym/remote/`、`packages/`、`integrations/`、`tests/remote/` 等为未跟踪文件；部分 CI/依赖文件已改，Git HEAD 不能复现本次工作区。PDDLStream checkout 还有必要的本地补丁。 | 明确提交清单，将源码/协议/测试/启动说明全部纳入提交；保留并自动应用已登记 third-party 补丁。对最终提交 SHA 从新 clone/新环境复验后再 tag。 |
| F05 | P2 | `alpha_gym/baselines/data_gen/generators.py:145–164`：`driver.start()` 在 try 外，`driver.stop()` 在 finally 中又先于 `backend.close()`；启动或停止抛异常都会泄漏后端。`teleop_cleanup_probe.json` 两个故障注入均确认 close 未调用。 | 嵌套 try/finally，确保创建后端后每条退出路径均关闭；只对已启动驱动做相应停止，并保留原异常。增加 start/stop 异常资源释放测试。 |
| F06 | P2 | `causal_dual_franka/acceptance_video.py:467–472` 先遇失败 raise，后写聚合 JSON/拼视频。真实失败时 CLI 只留下分片，没有结构化报告。本轮用审计 harness 保存结果并拼接完整失败证据。 | 先持久化每章结果和证据，再用非零退出码表达失败；CI 收集失败时仍上传报告。 |
| F07 | P2 | Isaac 可复用场景/物理逻辑和录制入口耦合：`physx_dataset_actions.py:25` 的 `PhysxScene` 继承 `render_dataset_replay.py:28` 的 `ReplayRenderer`。后者同时拥有场景、相机、材质、状态回放和 CLI；动作执行器同时负责运行、统计和录制。 | 将共享 scene/cameras、物理 runtime、录像/报告分开留在隔离的 Isaac 集成包；CLI 只处理参数与调度。先保证行为等价再迁移，不以重构代替失败修复。 |
| F08 | P2 | `pyproject.toml:39–43` wheel 只包含 `alpha_gym*`，不含 `integrations`。Isaac 的 Windows launcher 依赖预建 Python 环境、原解释器 DLL 和历史输入/缓存，constraints 文件也不是完整环境安装清单。SDK0.1.0 通过 uv 本地 path 解析。 | 现有SETUP已经说明源码集成和专用环境边界；应进一步固化可执行的独立环境安装入口，或将独立集成正式打包。对外分发明确两个 wheel 的安装顺序/来源。当前隔离 wheel smoke 已通过，但不能据此声称新机器 Isaac 一条 pip 即可复现。 |
| F09 | P2 | Ruff lint 通过，但 format check 有 62 个文件不符合当前 formatter；CI 未做 format gate。Mypy 覆盖 92 个文件且允许部分 missing imports，不是严格类型全覆盖。 | 独立格式化提交，避免混入行为修复；CI 补 format check，并逐步收紧重点边界类型。 |
| F10 | P2（输入信任边界） | `baselines/dataset_io.py:514` 用 `np.load(...allow_pickle=True)`，`baselines/train_bc.py:155` 用 `torch.load(...weights_only=False)`。仅适用于可信本地训练文件。组合 NPZ 路径及网络 codec 已采用无 pickle/白名单方案。 | 文档明确输入可信来源；旧对象数组格式单独迁移为数值数组+JSON，检查点采用合适的安全加载格式。这里没有执行恶意样本测试，也没有声称存在远程 RPC 任意代码执行漏洞。 |

P1 表示不应带着相反的成功声明冻结；P2 表示已确认的健壮性/维护问题，需在冻结范围或后续 issue 中明确处理。F02 的跨引擎偏差是物理/控制迁移未完成的证据，不应直接等同为 PhysX 引擎错误。

## 3. 当前目录与保留职责

| 目录/文件 | 当前职责 | 处置 |
|---|---|---|
| `alpha_gym/simulations/` | Runtime V2、兼容 facade、PyBullet Franka/Flexiv 实现、动作/状态、域随机化 | 必须保留；公共协议与引擎实现分层总体合理 |
| `alpha_gym/benchmarks/` | TaskSpec/注册、任务谓词、Franka 专家与验收、composition 计划/数据、Flexiv T08/PDDL/执行器、评测 | 必须保留；task 与 simulator 并非一一对应，composition 是任务族而不是 258 个引擎 |
| `alpha_gym/scenes/` | SceneSpec、投影/支持检查及场景库 | 必须保留；当前只有 PyBullet 实际解释链，不应从“sim-agnostic”名字推断已有多后端实现 |
| `alpha_gym/remote/` | SDK 到 Runtime V2 的映射/代理、PyBullet provider | 必须保留并纳入提交 |
| `packages/alpha-gym-remote/` | 仅 numpy/grpc/protobuf 的独立 SDK、5 RPC 协议、codec、服务循环/客户端 | 必须保留；引擎依赖隔离有实际 wheel 证据 |
| `integrations/isaac/` | 真正的 Windows Isaac 场景、provider、控制器、preflight、RPC探针、轨迹与动作录制、PowerShell启动 | 必须保留；需要 F07/F08 收敛，不是可整目录归档的临时代码 |
| `alpha_gym/baselines/` | 数据 I/O、BC、数据生成和遥操作基础接口 | 保留；可信输入与异常清理见 F05/F10 |
| `alpha_gym/asset_pipeline/` | Flexiv LOD 构建/资产处理 | 保留，可执行功能已放在包内 |
| `alpha_gym/assets/` | URDF/mesh/贴图/LOD、manifest、provenance | 保留资产依赖闭包，不按扩展名删除 |
| `tools/` | CLI 薄封装、数据生成/检查、物理预检和外部审计编排 | 保留当前入口；多数确实调用包内实现 |
| `examples/` | Franka/Flexiv 示例与远程通信录制示例 | 保留真实可运行示例；合成测试视频例外见归档表 |
| `tests/{unit,integration,remote}/` | 协议/数据/环境/接口回归 | 保留；补干净安装和失败路径覆盖 |
| `.github/` | CI、wheel smoke、SDK-only client/server smoke | 必须保留，F01/F09 需修 |
| `docs/` | 维护文档、方案、历史验收、论文源文件与渲染件混合 | 保留维护文档；历史部分可迁移但保持链接和溯源 |
| `third_party/`、`.gitmodules` | PDDLStream/FastDownward 等依赖与 gitlink | T08 必须；保留锁定修订、patch 和安装说明，构建目录不必入库 |
| `surveys/` | 研究文章/综述/引用与渲染结果 | 非运行依赖；可归档为 `.legacy/research/surveys/`，保留源文件与引用完整性 |
| `search_cache/` | 历史检索片段/检索缓存 | 非运行依赖；有证据用途的归档，其余可重新生成的缓存不必装入 `.legacy` |
| `README.md`、`pyproject.toml`、`uv.lock`、`.gitignore` | 项目入口、依赖和发布元数据 | 必须保留；README 应指向新的能力矩阵，lock 需随依赖修复更新 |
| `fix_plan.md`、`fix_completion_report.md`、`simulation_benchmark_review_20260915.md` | 根目录历史计划/完成与调研记录 | 逐条检查引用后归档 `.legacy/docs/`，根目录仅留维护入口 |
| `.lark-project-files.json` | 项目远端交付物映射，不含凭据 | 按项目规则保留；不会自动上传到云盘 |
| `.agents/` | 本地项目交付技能与多项目路由 | 开发工具，不是运行包；推送前检查跨项目路径/目录信息是否应共享，不盲目 git add |
| `.codex/` | 本地 agent 配置 | 不影响 runtime；团队约定保留或本地排除 |
| `.venv/`、`.mypy_cache/`、`.pytest_cache/`、`.ruff_cache/` | 环境及工具缓存 | 本地保留/重建，排除发布；不搬到 `.legacy` |
| `artifacts/`、`output/`、`statistics/`、`temp/` | 视频、轨迹、验收、规划统计、临时文件 | 交付证据单独归档；数据/缓存不批量塞入 Git；本轮审计 harness 在 artifacts 中不是产品功能 |
| `build/`、`dist/`、`alpha_gym.egg-info/` | 构建中间件和发行包 | dist 可作发布附件；其余重建，排除源码提交 |
| `.git/` | Git 对象与索引 | 保留，任何归档计划均不触碰 |

一层依赖方向应维持：`entrypoints → benchmark / runtime → backend`；`remote SDK` 不导入 `alpha_gym` 或物理引擎；Isaac 保持独立依赖环境。现有主要问题在集成模块复用边界与发布状态，而不是需要再建一套通用框架。

## 4. 可以放入 `.legacy` 的具体清单与条件

清单分类是审阅建议，不是删除证明；本轮没有移动源码或改变导入。

| 候选 | 推荐位置 | 前置条件 |
|---|---|---|
| `examples/remote_sim/cpu_test_video.py` | `.legacy/diagnostics/cpu_test_video.py` | 明确标记“接口测试替身/合成输入可视化”，从正式物理验收入口移除；此前该视频未满足用户要求 |
| `integrations/isaac/record_dual_franka.py` | `.legacy/diagnostics/record_dual_franka.py` | 先确认真实功能被 `demo_scene`+`probe`/动作录制覆盖，更新所有文档引用；它目前可用，不应直接删除 |
| `surveys/**`、`search_cache/**`（清单合计429项） | `.legacy/research/` 或独立研究归档 | 保留 `.tex/.bib` 引用和有价值 PDF/HTML；数据库、日志、pid 等可再生缓存不需要继续版本化 |
| 清单标记 `LEGACY_DOC_REVIEW` 的25个文件 | `.legacy/docs/`，也可统一 `docs/history/` | 根据是否仍是唯一运行手册逐个确认；历史验收与数据谱系必须保留；维护文档先吸收仍有效内容 |
| 根目录旧 fix / review 文档 | `.legacy/docs/` | 检查链接后迁移；在索引写原路径、新路径、替代文档 |

目前 787 项分类为 KEEP 308、KEEP_REVIEW 23、LEGACY_DOC_REVIEW 25、LEGACY_CANDIDATE 2、LEGACY_RESEARCH 429。KEEP_REVIEW 并非“可删除”，仍需核对配置/维护文档用途。精确路径见 CSV。

**以下文件必须保留，即使名字很像遗留代码：**

- `causal_dual_franka_composition/legacy_schema.py` 是当前计划、场景、rollout、dataset 的冻结语义依赖。把它移动到 `.legacy` 会直接破坏当前功能。
- `integrations/isaac/render_dataset_replay.py` 被真实 `PhysxScene` 继承。只能先抽取共享场景，再考虑归档旧 replay CLI。
- `simulations/base.py` 与 `runtime_v2.py` 都有活跃调用链。兼容 facade 不等于废弃实现。
- `remote_sim.proto` 和生成的 `*_pb2.py`、`*_pb2_grpc.py`、`.pyi` 是 SDK 发行内容；生成文件应由固定工具版本再生，不能当缓存删除。
- URDF/SRDF、PDDL、mesh、纹理、manifest、许可证/provenance、`pddlstream.lock.json` 和 `pddlstream_temp_dir.patch` 都属于可复現运行闭包。审计到47个唯一 URDF mesh 引用和114条资产包路径；仍应继续沿 MTL/纹理/凸分解关系核对，不能只依赖 Python import 扫描。

迁移后应验证 README/文档链接、包数据、wheel-only smoke、T08、Franka 和数据验证器。`.legacy` 需明确排除 setuptools、lint/test 默认路径；移动后被旧导入路径继续使用的代码不算完成清理。

## 5. 是否存在常见的生成式代码问题

| 检查点 | 实际判断 |
|---|---|
| 功能藏在脚本中 | PyBullet 大部分已正确落在 package 内；`tools/run_*`、`build_*` 等是薄入口。Isaac recorder 文件确实承担可复用 runtime/scene 职责，需拆职责。 |
| 过度抽象/重复框架 | 不需要再加 ROS、LeRobot、任务服务或并行环境协议。现有5RPC保持当前范围；基类/兼容 facade 有实际用途。 |
| 假成功/替身混算 | 当前208/215 CPU测试不能代表RTX物理任务成功。合成视频要归档；本轮所有视频均来自真实物理/渲染，并把运行通过和任务成功分别统计。 |
| 静默降级 | remote 不支持 contact/snapshot 时明确抛错，优于伪造空状态；保留capability约定。部分可选依赖/渲染fallback要继续保证报告注明所用路径。 |
| 吞异常/资源泄漏 | 不能把全部 `except Exception` 都定性为问题，批任务失败保留和 best-effort close 有用途；Teleop 的释放缺口已实证。 |
| 巨型文件 | expert1975行、executor1093行、rollout958行、asset_pipeline942行、dataset938行是维护压力。按职责和现有验收分拆，不为行数机械拆成更多“manager”。 |
| 测试镜像实现而缺业务断言 | unit/API均通过而任务失败，说明需把真实任务门槛纳入单独验收job；不可仅增加若干“方法被调用”断言。 |
| 干净机器不可复现 | 本轮独立wheel客户端/服务端通过，是优点；SciPy漏声明、Isaac环境bootstrap、未提交源码和third-party补丁仍需闭环。 |
| 名称/文档与实现漂移 | “SAPIEN已安装”“SceneSpec后端无关”不等于任务支持；历史文档应带日期与被替代关系，维护能力矩阵必须来自注册/探针。 |

## 6. 冻结与推送的最小步骤

1. 按 F01 修正依赖，按 F05/F06 修正明确的异常路径与失败报告；保持每个修改可单独审阅。
2. 固定 F02 的失败用例和门槛。决定版本明确支持哪些生产任务、哪些实验路径。SAPIEN 当前只能标 engine diagnostic，Isaac 不宣称与 PyBullet 全任务等价。
3. 完成 `.legacy` 引用检查与小批迁移；不要把日志、虚拟环境、数据集和视频加入源码提交。
4. 单独格式化并补format gate；核对README、安装说明、capability/task矩阵。确认仓库顶层目前没有 LICENSE 文件，发布前由项目维护者明确项目代码许可及第三方归属（本审计未替项目选择许可）。
5. 提交源码、协议、测试、文档、lock、必要patch；确认PDDLStream补丁可在fresh clone自动重现。检查未跟踪目录和 `.agents` 路由的共享范围。
6. 在最终 SHA 的干净环境跑 CI、wheel-only、物理任务门槛和 Windows Isaac 探针；将证据绑定精确 SHA、依赖版本、数据哈希。
7. 所有该版本承诺的门槛通过后，再生成 release note / tag / push。当前报告不能作为“全部通过”的 release certificate。

本轮仅生成审计和验收交付物、必要的一次性验证 harness，并新建独立 Windows SAPIEN 审计环境；没有重构业务源码、移动 `.legacy`、提交、打标签或推送。这样保留了失败现场，避免在审计过程中把验收对象悄悄改成另一份代码。
