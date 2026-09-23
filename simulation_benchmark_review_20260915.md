# alpha_gym simulation / benchmark 实现审阅

审阅日期：2026-09-15。对象：`/home/zhb/projects/alpha_gym` 当前工作树，以及本群从建群至本轮请求的聊天记录。

## 一、结论

**已有能运行的仿真、物理专家和数据生产链，但尚不能认定统一 benchmark 实现完备。上一轮“全部问题关闭”的结论过强。**

最成熟的三条实际执行链是：

1. **单 Franka 抓方块：ManiSkill / PyBullet。** 本轮分别用规划专家运行 3 个 episode，两个后端都是 3/3 成功；但 PyBullet 的通用夹爪 action 映射仍有缺陷。
2. **双 Franka 桌面搬运、跨桌交接、组合数据：PyBullet。** 有接触驱动专家、桌面 relay / 空中 handover、三相机和已经生成的 12,900 条组合数据。本轮专用 relay 入口在 seed 0、1 的左右两个方向共 4/4 成功；统一 eval 入口的任务绑定和多 episode reset 有确定性错误。
3. **双 Flexiv R1 + UMI3 的固定 T08 整理任务：PyBullet + PDDLStream / Fast Downward + MPlib / OMPL。** 本轮独立重跑 8/8 个物理动作通过，29,790 个物理步，约 29.5 秒，不含视频渲染。它目前是固定场景的符号计划加物理执行演示，尚未形成规划中的完整整理 benchmark。

单 Franka 的开门、开抽屉、转水龙头、插销和堆叠场景也能在 ManiSkill / PyBullet 执行。**可执行不等于成功计分正确，更不等于已有可靠专家成功率。** Allegro / TriFinger 场景能建立，但计分链存在严重问题。

注册表实际为 **33 个任务：10 implemented、1 smoke、22 spec_only**。这三个数字是注册标签，不是 10 个任务全部通过正式评测验收的证明。

## 二、审阅范围与证据强度

- 群历史：9 月 6 日建群至本轮请求，共 2,268 条，46 页，分页完成。阅读用户决策、机器人总结、相关过程记录；重复累计进度卡按内容去重理解。
- 代码：任务注册、SceneSpec / interpreter、两套 backend、Runtime V2 / adapter、reset / action / state / camera、成功谓词、统一 runner / split / DR、双 Franka 专家与组合数据、Flexiv T08 场景 / PDDL / motion / executor / 资产、相关测试与构建配置。
- 历史资料：`fix_plan.md`、`fix_completion_report.md`、现有两条最新 E2E 报告、视频的 12 帧审阅图、组合数据的 protocol / metadata / COMPLETE 与实际分片索引。
- 本轮重新执行：全量 pytest、ruff、mypy；18 个 implemented-task × backend 的完整单 episode 循环；双 Franka 多 episode / test split 及专用 relay 的 4 个成功 episode；成功判定反例；reset / action / snapshot 反例；单 Franka 专家 6 个 episode；T08 独立物理执行。
- 环境：本机已有依赖与资产。ManiSkill 使用软件 Vulkan fallback，测试出现 SAPIEN ICD 提示。本轮没有在全新机器重建全部依赖，也没有全量重放 12,900 条数据或逐帧重新观看所有历史视频。
- 代码基准：HEAD `7d675c7`；审阅开始时有 42 个 modified 条目、72 个 untracked 条目（目录按 Git status 条目计）。结论对应当前工作树，不能直接归属到该 HEAD 的干净 checkout。
- 本轮仅审阅和产出报告，没有修改仿真实现，也没有提交或推送代码。

下面使用三个证据标签：**实测**＝本轮有反例或运行结果；**静态确认**＝代码路径直接可见；**验收缺口**＝现有证据不足以支持更广泛承诺。

## 三、群内演进：哪些属于当前实现

| 阶段 | 实际内容 | 当前应如何计入 |
|---|---|---|
| 9/6 起双 Franka | Panda 双臂、接触抓取、跨桌 relay / air handover、安全检查、三相机 | 当前仍有代码、测试和数据链 |
| 9/8 双 Franka composition | 12,900 episodes，7 个 split，原子分片、H16、生成重试与发布审计 | 已有历史冻结数据；不能把数据生成完成等同于策略训练/评测完成 |
| 早期 Flexiv 工业 workcell | 门、互锁、输送、恢复等复杂场景与方案 | 后续被用户明确替代；旧报告/视频不能计入当前功能 |
| 旧 tabletop organization | 28 模板、11 技能、9×15=135 pilot；曾使用约束和碰撞降级 | 已被后续简化方案替代，相关旧实现被删除；遗留数据仅是旧 prototype |
| 9/12–13 简化整理方案 | T01–T08，PICK / PLACE / OPEN / CLOSE，5×15=75 pilot，4 个评测 track | 当前实际落地重点是 T08；全套任务、population 与评测协议尚未齐备 |
| 9/14 LOD | Flexiv 视觉资产简化、碰撞版本和 manifest、渲染优化 | 当前 T08 使用包内 LOD 资产 |
| 9/15 重构 | Runtime V2、adapter、SceneSpec、capability、包入口、类型和测试 | 架构改善真实存在；仍有本文列出的连接和语义错误 |

用户后来已放弃“必须证明双臂不可替代”的复杂约束。因此，T08 采用双臂串行动作本身不是违背当前需求；问题在于不能把一个固定调度推广成任意双臂 TAMP 能力。

## 四、现在有哪些机器人 / 后端 / benchmark

### 4.1 组合矩阵

符号：**成功**＝有本轮专家成功证据；**可执行**＝完整循环能走完，但未验证对应专家成功率；**计分错误**＝不能作为可信 benchmark 分数；**专用入口**＝独立任务链可用，统一 runner 有问题。

| 机器人 | benchmark / task | ManiSkill | PyBullet | 当前限制 |
|---|---|---|---|---|
| 单 Franka Panda | `object_centric.franka_tabletop` | 成功 3/3 | 成功 3/3 | 简化方块抓举；PB 夹爪 action 映射须修 |
| 单 Franka Panda | `articulated.door_open` | 可执行 | 可执行 | owned 简化门模型，尚无本轮专家成功率 |
| 单 Franka Panda | `articulated.drawer_open` | 可执行 | 可执行 | owned 简化抽屉模型，尚无本轮专家成功率 |
| 单 Franka Panda | `articulated.faucet_turn` | 可执行 | 可执行 | owned 简化转轴模型，尚无本轮专家成功率 |
| 单 Franka Panda | `object_centric.peg_in_hole` | 可执行 / 指标不足 | 可执行 / 指标不足 | 当前中心距离不能证明真实插入，力阈值缺输入 |
| 单 Franka Panda | `object_centric.stack_blocks` | 可执行 / 计分错误 | 可执行 / 计分错误 | 任务谓词与 scene 不一致，错误上下顺序可通过 |
| Allegro hand | `dexterous.allegro_inhand_cube` | 可执行 / 计分错误 | step 后计分报错 | 原生 success 与 owned 场景语义脱节 |
| TriFinger | `dexterous.trifinger_rotate_cube` | 可执行 / 计分错误 | step 后计分报错 | 同上；当前不能算正确旋转 benchmark |
| 双 Franka Panda | `object_centric.causal_dual_franka_v1` | 未接入 | 专用入口可用 | 统一 runner 第 2 个 episode / test seed 报错；默认 task=None |
| 双 Franka Panda | `causal_dual_franka_composition` | 未接入 | 专用数据生成 / 加载链 | 独立于普通 eval 的任务与 split；已有 12,900 条数据 |
| 双 Flexiv R1 + UMI3 | `long_horizon.causal_dual_flexiv_t08_v1` | 未接入 | T08 专用专家 8/8 成功；普通循环可执行 | 固定场景，泛化、严格终态指标、闭环 TAMP 尚缺 |
| Franka（smoke） | `dexterous.cabinet_open` | 上游 OpenCabinetDoor smoke 接口 | 不属于 owned 跨后端任务 | 它不是灵巧手 benchmark；本轮未列入 18 格主矩阵 |
| LEAP | in-hand / DexGraspNet 等 spec | 未形成 runnable benchmark | 未形成 runnable benchmark | 仅注册 / 集成规划，不能由名称推导可用 |
| Stretch / Fetch | mobile tasks | 未形成 runnable benchmark | 未形成 runnable benchmark | 存在 embodiment / upstream 目录不等于完成系统接入 |
| Franka + LIBERO | 10 个 curated spec | 当前 fallback 实际是 PickCube | 未接入真实 LIBERO | spec_only；不是 LIBERO 环境 |
| 长程 RoboCasa | 8 个 spec | 未接入真实任务 | 未接入真实任务 | 数据 adapter 与在线仿真接入是两回事 |

**Isaac Lab：当前为 translation_only，无可运行组合。**

**MuJoCo / robosuite：当前 alpha_gym 没有贯通的统一运行后端。** `third_party` 中的仓库、URDF、数据导入器不等于已经可由 `alpha-gym-eval` 正确运行对应 benchmark。

18 格本轮循环实测：六个单 Franka任务×2 后端=12 格；Allegro / TriFinger×2=4 格；两个双臂 runtime 各 PB=2 格。**16 格完成循环、2 格报错**；16 格中仍包括错误计分和未绑定实际任务的格子。

### 4.2 三条主要实现链

**通用 owned 场景链：** TaskSpec → SceneSpec YAML → capability 检查 → ManiSkill 或 PyBullet interpreter → SimBackend → projection → TaskSpec success → eval / demo / BC。结构合理，但 task 与 scene 同时声明 success，已经发生漂移。

**双 Franka：** 两个 Panda 独立 articulation、共享 PyBullet 世界；240 Hz 物理 / 20 Hz 控制；14D `[left 7 | right 7]`，每臂为世界坐标平移增量、rotvec 旋转增量、米制夹爪宽度；中央安全门禁、接触证据、旁物位移检查；主相机加双腕鱼眼。专家含直接搬运、桌面 relay、空中 load transfer。历史大规模生产主要使用 relay 路线，空中成功演示不能代表整个 population 的成功率。

**双 Flexiv：** R1 双 Rizon + UMI3，共享 articulation；20D `[right 10 | left 10]`，每臂为 TCP 局部平移、rotation6D、归一化夹爪宽度；IK 加 PyBullet 位置/速度增益伺服，不能称为实物力控或完整 PID。T08 使用盘子→托盘、碗→箱子、杯子→抽屉并关闭抽屉的固定目标。PDDLStream 负责符号计划，MPlib / OMPL 处理部分关节转移，接触动作由专用 Cartesian / gripper executor 执行。

### 4.3 已有数据

`/home/zhb/datasets/alpha_gym/causal_pybullet_dual_franka_composition_v1`

| 项目 | 当前本地 metadata |
|---|---:|
| Episodes | 12,900 |
| Semantic segments | 64,100 |
| H16 windows | 16,022,048 |
| Actions | 63,397,322 |
| Shards | 807 |
| Train / validation | 6,600 / 300 |
| 五个 test split | 各 1,200 |
| Recipe | `franka_corrective_v6` |
| 发布标记 | `COMPLETE.json: PASS` |
| 生成拒绝尝试 | 305 |

五个测试集为 `test_id / test_composition / test_semantic / test_visual / test_paraphrase`。图像主要按保存状态确定性重渲染，不是 1,602 万窗口各自已有完整 RGB 文件。`COMPLETE: PASS` 是历史数据生产审计状态，不是当前代码兼容性或 learned policy 成功率。本轮核验索引、元数据和源码哈希，没有重新校验全部 24 GB 数据字节。

## 五、问题清单

优先级：P1＝会导致错误分数、错误切分、默认入口失败或关键复现不成立；P2＝接口边界、鲁棒性、发布和验证缺口。每项都应通过明确验收后再关闭。

### R01 · P1 · Allegro / TriFinger 的成功判定已经失效【实测＋静态确认】

- 位置：`benchmarks/dexterous/allegro_inhand_cube.py:29`、`trifinger_rotate_cube.py:33`；`scenes/interpreters/maniskill.py:310`；`simulations/pybullet_backend.py:248`。
- TaskSpec 仍使用 `native_success`，owned YAML 实际声明旋转误差谓词。ManiSkill owned env 的 `evaluate()` 返回恒 false 的 neutral success；PB 只投影状态，没有 native success。
- 将 Allegro 方块姿态设置为目标后：scene predicate=true，ManiSkill TaskSpec=false；PB 抛 `MissingSuccessInputError`。TriFinger 的同构接线加矩阵运行证实同类问题。
- 修复方向：只有一处权威 success 定义；注册阶段校验 scene 与 task 一致；加入成功姿态、失败姿态、掉落和两个后端的反例测试。

### R02 · P1 · 堆叠任务存在假阳性【实测】

- 位置：`benchmarks/object_centric/stack_blocks.py:20`；`scenes/library/stack_cubes.yaml:38`。
- task 只检查 A/B 中心距离≤4 cm，scene 要求 A 高于阈值并对齐 B；上下颠倒时两中心仍相距 4 cm。
- 实测 A 在下、B 在上：task=true、scene=false。文件又写“stack three cubes”，实际场景只有两块，subtask 描述也未完全同步。
- 应检查指定对象在指定支撑对象上、相对高度、稳定接触、释放与速度，并统一文字、场景和指标。

### R03 · P1 · 双 Franka 的统一 runner 无法运行多 episode / test split【实测】

- 位置：`benchmarks/causal_dual_franka/env.py:103`；`spec.py:19`；`benchmarks/__init__.py:149`；`evaluation/runner.py:362`。
- factory 固定构造 seed=0 的 immutable scene，runner 复用 env 并调用 seed=0、1、2…；换 seed 被环境主动拒绝。
- `episodes=2, train` 在第二次 reset 报错；`episodes=1, test` 的 seed=1000 第一次就报错。CLI 默认 episodes=5 因而受影响。
- 应由 episode factory 按种子构造 scene，或支持完整重建 reset；必须测试多个 episode、跨 split 和失败恢复。

### R04 · P1 · 双 Franka 默认 runtime 没有实际任务【实测＋静态确认】

- 位置：`causal_dual_franka/env.py:49,140`；`causal_dual_franka/spec.py:19`。
- `benchmarks.make_runtime(...)` 得到 `task=None`；`_success()` 因此恒 false。专用 expert 会绑定任务，所以专用 E2E 能成功，普通 policy 入口却没有相应 task 语义。
- 必须把 task instance / instruction / scene seed 放入 episode 构造合同，避免用“零分”表达“没有定义要做什么”。

### R05 · P1 · train / test 种子隔离会被 CLI 自己破坏【实测】

- 位置：`evaluation/splits.py:65`；`evaluation/runner.py:284,645`。
- 声明 train `[0,1000)`、test `[1000,2000)`，runner 计算 seed 后不校验上界；CLI 对第 s 组使用 `s*1000`。
- `train + seed_base=1000` 实测 status=ok；因此 `--split train --seeds 3` 会包含 test 区间和区间外种子。过大 episodes、负数或零 episodes 也没有合理的输入门禁。
- 应分开 repetition seed 与环境初态 split，用 split 内显式索引，禁止范围越界；demo collection 也应共享同一分区校验。

### R06 · P1 · spec_only 未被 runner 隔离，可输出伪 benchmark 行【实测】

- 位置：`evaluation/runner.py:257,614`；`long_horizon/libero_100.py:40`。
- `implementation_status` 只是可选 filter，默认 `--tasks all` 没有强制门禁；EvalResult 不记录该标签。
- `long_horizon.libero_100_00` 实际构造 `PickCube-v1`。给正确的 7D action 后完整执行 600 步并输出 `status=ok`，任务名仍是 LIBERO。默认 zero policy 反而因 8D/7D 不匹配报错。
- 默认只允许 implemented；smoke 明确隔离；spec_only 返回 unsupported，并把真实 env / scene / implementation status 写入报告。

### R07 · P1 · 双 Franka 默认数据 loader 混合 train / validation / test【静态确认＋数据索引核验】

- 位置：`causal_dual_franka_composition/loader.py:21`。
- `DualFrankaSampleDataset(root)` 扫描全部 `shards/shard_*/samples.parquet`，无 split 参数，不过滤 episode，也不返回供调用者可靠分区的 split 字段。
- 当前 root 确实包含 7 个 split。直接按示例创建 loader 再训练会把 held-out 数据读进训练；这不代表已经证明某次历史训练污染，但默认 API 有此风险。
- 要求显式 split，按 episode / pair / source lineage 划分并检查集合互斥，禁止在混合 root 上默认全量训练。

### R08 · P1 · 数据冻结版本与当前代码已脱节，lazy RGB 缺兼容门禁【实测＋静态确认】

- 位置：`causal_dual_franka_composition/dataset.py:69`、`render.py:86`；数据 `protocol.json`。
- protocol 记录 16 个源码 SHA-256，本轮重算 12 个已不匹配（完整名单见附录）。历史数据不会因为代码变化自动作废，但不能声称当前代码等于生成版本。
- `render_episode_frames` 使用当前 Scene / config / world 重建 RGB，不检查 renderer / source 兼容性。原先 hash allowlist 也未覆盖所有新依赖、相机实现和 YAML。
- 应保留可安装的生成源码快照、完整资产/renderer digest；新旧数据/渲染版本分开，兼容变更需回放与图像对照验收。

### R09 · P1 · T08 的 seed 不产生 held-out 场景【实测】

- 位置：`causal_dual_flexiv_tabletop_rearrangement/world.py:126`、`scene.py`。
- reset 创建 RNG 后重新配置同一个固定 scene，RNG 未用于目标/物体采样。
- 两个新 world 分别 reset(seed=0)、reset(seed=1000)，三件物体完整 pose 的最大差值为 **0.0**。同一 world 连续 reset 的细微物理差异不能构成受控泛化划分。
- 普通 runner 的 train / test 标签目前不能解释为 T08 的 unseen scene。需要独立 population manifest 与按因素隔离的 split。

### R10 · P1 · T08 成功条件不是严格终态完成【静态确认】

- 位置：`world.py:154`；`executor.py:1070` 附近的 `final_predicates`；`evaluation/runner.py:391`。
- 盘/碗主要检查 XY footprint，再检查物体高于桌面；没有容器内部的上限高度、释放、静止、姿态或支撑关系。悬在容器上方的物体也可能满足这些几何条件。
- runner 成功为“任一步出现过 success”的 OR；之后跌落不会撤销。T08 runtime 一成功即 terminated，也没有保持窗口。
- 最新方案要求 success_at_end。应明确任务级计分模式，规定终态静置窗口，增加“上方悬停、仍被抓住、放入后跌出”的负例。

### R11 · P1 · 插销的几何和力指标不足以证明插入【静态确认】

- 位置：`scenes/library/peg_insertion.yaml:52`；`benchmarks/object_centric/peg_in_hole.py:20`；`success_registry.py:207`。
- `peg_z_in_hole` 实际投影为 peg 与 hole center 的三维距离；未验证轴线、孔内深度、朝向和配合关系。缺 `max_contact_force_N` 时按 0 处理，力阈值可能空过。
- task 和 scene 阈值又不一致：2 cm / 50 N 与 3 cm / 100 N。
- 应定义孔坐标系中的深度/横向/角度误差，要求真实力输入，缺失时拒绝给出 force-critical 分数。

### R12 · P1 · PyBullet 单 Franka 的 action / 夹爪映射不符合 8D 合同【实测＋静态确认】

- 位置：`simulations/embodiments/franka.py:34`；`simulations/pybullet_backend.py:248`；`planning/executors.py:27`。
- embodiment 声明 7 个臂关节＋1 个夹爪标量，PB 直接按 9 个 movable joint 顺序写入 action，8D 只覆盖到第一根手指，第二根没有对应映射；这里没有实现通用夹爪联动转换。专家的夹爪 ±1 又被直接当作物理关节目标，而非先转换成有效行程。
- 短到 7D 的 action 也被静默接受，剩余关节保留先前控制。专家 3/3 成功不能证明控制合同正确。
- 应显式用关节名映射、把单夹爪通道转为两指目标，并严格验证 action shape / finite / 范围；跨后端比较应验证物理含义，不能只比 shape。

### R13 · P2 · SceneSpec 仍不是全部字段的唯一事实来源【实测】

- 位置：`pybullet_backend.py:138,180,222`；`scenes/spec.py` 中 RobotSpec；`benchmarks/__init__.py:149`。
- 设置 scene 的 `initial_qpos=[0.11]*9` 后，PB reset 仍使用 embodiment 默认值；任意 controller / collision_profile 名称被接受但没有对应实现或拒绝。
- `qpos_overrides={'arm':[0.222]}` 也只改第一关节，并不拒绝错误长度。
- RuntimeV2 的 `make(..., sim_kwargs_override=...)` 路径直接忽略 override。应逐字段明确 consume / reject，不能接收后无效。

### R14 · P2 · named camera 合同仍未兑现【静态确认】

- 位置：`simulations/maniskill_backend.py:277`。
- `render(mode=..., camera=...)` 两个参数都未使用，只调用 env.render()。上一轮报告称“named camera 按能力实现或拒绝”，此路径不符合。
- 应按 camera 名选择传感器输出，不支持的 mode / camera 立即报错；测试至少用两台不同外参/分辨率相机，验证不是同一图像。

### R15 · P1 · snapshot 往返未保证动力学续跑等价【实测】

- 位置：`simulations/pybullet/flexiv_world.py:355,388`；`causal_dual_franka/env.py:309`；`pybullet_backend.py:346`。
- Flexiv snapshot 保存实际 q / qdot，却不保存 motor target。restore 把 target 改为 measured q；本轮设定相差 0.1 rad 的目标后，get/set state 使目标改变 **0.1 rad**。
- 双 Franka snapshot 也未完整覆盖 task、接触历史/抓取 tracker、安全许可等控制状态；普通 PB 未包含所有 motor / DR 状态。
- “保存后数值相同”不足以验收。应从 snapshot 分叉，运行完全相同的后续 action，比较轨迹、接触、成功和终止结果。

### R16 · P2 · T08 的 stream 是占位证书，尚无连续可行性反馈【静态确认】

- 位置：`pddl_worker.py:39`；`tamp.py:69`；`tamp.py:128`；`executor.py:1056`。
- grasp / IK / motion streams 都返回字符串 token；符号搜索没有真正调用几何或运动检查。真实 IK / RRT 在返回计划之后执行。
- 场景、初态、目标和责任臂硬编码；schedule 固定为八动作，PICK / PLACE 按对象名分发，忽略计划中的多数连续参数。
- 这是真实 PDDLStream 求解加真实物理执行，不能称为完整 closed-loop TAMP。应接通有失败证据的 streams、重规划与替代 grasp / arm / placement，或清晰限定为固定 T08 executor。

### R17 · P2 · 运动规划的碰撞覆盖不完整【静态确认／风险未量化】

- 位置：`motion_planning.py:39`；`executor.py:142,159` 及 Cartesian 执行路径。
- planning URDF 删除了 rack 碰撞；环境点云默认 None，仅部分调用显式加入少量对象。载荷没有作为 attached collision geometry 完整参与 planning。
- 多段 Cartesian servo 依赖 IK 和物理接触响应，不能由一次 RRT 成功推导整段全环境无碰撞。
- 当前固定 T08 已成功，本文没有据此断言它发生了违规碰撞。应增加全场景/双臂/载荷连续碰撞验收，并记录最小距离、接触许可和失败分布。

### R18 · P2 · 可配置 scene 与固定 T08 语义不一致【静态确认】

- 位置：`scene.py` 中 scene validator；`world.py:154`；`pddl_worker.py:52`。
- scene 接口接受 1–3 个物体等变体，但 goal 固定访问 plate_0 / bowl_0 / mug_0，solver 又固定所有物体在桌面和抽屉闭合。合法 scene 变体不一定能进入同样的 step / solve。
- 应限制 API 为 canonical T08 并早报错，或从 scene/task 实例生成全部初态、目标和谓词。

### R19 · P2 · 当前物理模型只支持限定的工程解释【静态确认／验收缺口】

- 位置：`world.py:429` 附近的物体 collision 构造；`executor.py:894` 的抽屉动作。
- 盘子使用专门可抓的 carrier，碗/杯使用简化 box/cylinder 碰撞体；视觉扫描并不代表相同精度的接触几何。质量、摩擦、伺服参数尚无当前实物标定证据。
- 抽屉动作期间关闭 motor，靠接触拉/推；成功后重新启用 position hold。关闭时目标是 0，会辅助完成阈值内最后一小段，不能解释成纯被动摩擦模型。
- 这些近似可用于仿真研究，但报告应声明 asset / collision / actuator variant；进行力控、插入、sim2real 或细几何评测前需独立验证。

### R20 · P2 · 掉落判断使用了错误坐标含义【静态确认】

- 位置：`scenes/library/allegro_cube.yaml:44`、`trifinger_cube.yaml:46`；`success_registry.py:261`。
- `cube_z_in_palm` 实际是 world z，而 predicate 仅当 z < -0.05 才认为掉落。落到 z≈0 的地面上并不能被这项条件排除。
- 先修 R01 仍不够；还应计算相对掌心/工作区坐标及接触、物体高度/位置约束。

### R21 · P2 · runner 的异常、聚合与 CI 退出语义仍有漏洞【静态确认＋部分实测】

- 位置：`evaluation/runner.py:321,404,527,550,660`。
- DR 在主要 try 外，只捕获 NotImplementedError；其他异常可能中断整个矩阵并泄漏已创建 backend。
- 某格在若干 episode 后报错，会丢失已完成 episode 统计；本轮双 Franka 第二次 reset 失败后结果 episodes=0。
- 聚合排除所有非 ok 行；虽有 n_skipped，但 headline 不区分配置失败/运行失败/不支持。coverage 不同的实验直接比较会产生偏差。
- 聚合 cell key 没有 backend / robot / policy，合并多后端结果时会混合不同组合。
- CLI 不因格子 runtime/configuration error 统一返回非零；空/全失败矩阵可以表现为进程成功。`mean_contact_force` 实际为每 episode 最大力的均值。
- 应保存逐 episode 结果、完整 cell key 和 coverage，规定失败如何计分，提供 strict exit 模式与准确指标名称。

### R22 · P2 · 可复现发布依赖仍不完整【静态确认／干净环境未实测】

- 位置：`.gitmodules`、`pyproject.toml`、`README.md:87`、`tamp.py:44`、`pddl/pddlstream.lock.json`。
- 当前 `.gitmodules` 有 PDDLStream stanza，但 `git ls-files -s third_party/pddlstream` 无 gitlink 输出；新增代码、lock、CI 大量仍 untracked。其他机器只拉当前提交不会得到本机状态。
- runtime 需要 Fast Downward release build 和 caller-temp-dir patch，README 的 submodule init 加 run 命令不足以完成全部前置工作；runtime 只检查 patch 片段，未严格核验锁定 commit。
- wheel 不包含外部 PDDLStream / Fast Downward；可用环境变量定位，但应提供完整 bootstrap 与验证。`all` extra 也未包含全部 Flexiv / MPlib 依赖。
- 应补全可审阅提交、真实 gitlink / dependency lock、离线或可重建安装过程，并在全新 venv/container 跑真实 reset/step 与 T08。

### R23 · P2 · CI 通过不能证明完整支持矩阵【静态确认】

- 位置：`.github/workflows/ci.yml:17`；相关 integration / e2e tests。
- CI 安装 dev + pybullet；MPlib 没有被该 extra 明确保证，部分规划测试靠 importorskip，可能静默跳过。wheel smoke 仅 import / list / help，未验证物理运行或外部 solver。
- 当前 299 项测试能通过，但未覆盖上面多个最小反例。测试大多证明单步、shape 或已调通样例，不能代替任务语义验收。
- 应要求 supported matrix 的必选依赖和测试不能 skip，增加多 seed / 多 episode / negative-success / state-continuation / clean-wheel 工作流。

### R24 · P2 · learned policy 与观测合同仍不足以支撑完整 benchmark【静态确认／验收缺口】

- 位置：`evaluation/runner.py:147`；`baselines/train_bc.py`；composition loader。
- 目前普通 BC 主要用 qpos / time feature，输入维度不匹配会补零/截断；容易把错误 observation schema 变成能输出 action 的策略，而不是显式拒绝。
- composition loader 返回 observation_reference，实际 RGB materialization / 视觉策略接入还需额外链路。没有本轮证据证明四个规划 track 都有可比较基线。
- 固定 T08、单任务 BC smoke、历史成功演示都不能作为视觉语言长程策略泛化结果。应明确 policy input allowlist、checkpoint 合同、task conditioning 与评测 population。

### R25 · P2 · 版本与文档声明仍会误导使用者【静态确认】

- 位置：`README.md:38,143`；`fix_completion_report.md:23`；`evaluation/runner.py:487`。
- README 仍写 8 implemented；LIBERO fallback 注释、stack 三方块、hand native semantics 等与当前代码不一致；“implementation_status enforced”“named camera 已关闭”超过实现事实。
- 统一 provenance 主要记录 HEAD、alpha_gym / ManiSkill / Python，缺工作树内容 hash、PB / MPlib、scene、controller、资产、policy checkpoint 等指纹。
- 应由运行结果/注册表自动生成能力表，将“已实现”“已验证”“受限”“未支持”分开，并将本报告 R01–R24 作为重新打开的问题单。

## 六、上一轮整改：哪些确实进步，哪些应重开

| 上轮主题 | 本轮判断 |
|---|---|
| V2 factory / legacy adapter、包级入口 | 架构确有改善；任务绑定、seed 生命周期和 override 尚未贯通 |
| SceneSpec 统一 / reset | 相比旧版更明确；initial_qpos、controller 和错误长度仍有失效路径 |
| backend capability | Isaac translation_only 与双机器人拒绝逻辑合理；named camera 等声明仍需核验 |
| 错误诊断 / DR provenance | 比旧版改善；错误分类、资源回收、完整聚合与退出状态未闭环 |
| 全局 monkey-patch / 私有 API 耦合 | 局部 cache 与包入口迁移是有效改进；T08 固定任务耦合仍重 |
| PDDL 子进程隔离 | 能避免全局导入污染；不等于连续几何 streams 已实现 |
| LOD / 包内资产 / CLI | 当前可用，已有新 E2E；外部 solver 的干净安装仍未证明 |
| mypy / ruff / pytest | 本轮重新通过；不能覆盖计分语义和泛化协议漏洞 |

因此建议将“重构落地完成”与“benchmark 完整验收完成”拆成两个状态。当前可以接受前者的大部分成果，但不能关闭后者。

## 七、可直接使用的入口及限制

以下命令面向本机当前已配置环境；它们不代表全新 checkout 已自动准备完全部依赖。

### 7.1 单 Franka 抓方块专家

```bash
uv run --frozen alpha-gym-eval \
  --tasks object_centric.franka_tabletop \
  --backend pybullet --policy scripted:pick_cube_expert \
  --episodes 3 --seeds 1 --split train --state-obs \
  --out-dir /tmp/alpha-gym-pick-pb

uv run --frozen alpha-gym-eval \
  --tasks object_centric.franka_tabletop \
  --backend maniskill --policy scripted:pick_cube_expert \
  --episodes 3 --seeds 1 --split train --state-obs \
  --out-dir /tmp/alpha-gym-pick-ms
```

需要 PyBullet / MPlib 等本机已安装依赖；ManiSkill 无 GPU 渲染能力时可用本项目的 `enable_software_rendering_fallback()`。此处保留 `--seeds 1` 以避开 R05。

### 7.2 双 Franka：使用专用 acceptance

```python
from alpha_gym.benchmarks.causal_dual_franka.acceptance import run_closed_loop_acceptance

report = run_closed_loop_acceptance(
    seeds=(0, 1),
    directions=("left_to_right", "right_to_left"),
    handover_strategy="table",
)
print(report.to_dict())
```

专用入口逐 scene 创建环境并绑定任务，可避开当前统一 runner 的 R03 / R04。`air` 路线另有本轮 pytest E2E 成功和最新视频，但不应由此推导任意 seed 的成功率。

### 7.3 Flexiv 固定 T08

```bash
uv run --extra flexiv-rearrangement alpha-gym-flexiv-t08 \
  --output-dir /tmp/alpha-gym-t08-review
```

前提：已准备 lock 指定的 PDDLStream / Fast Downward、release build 和安全 patch。该命令会运行并渲染。当前 `--no-render` 要求目录已有视频和封面，不是新目录的纯物理运行入口；本轮使用包内 solve / schedule / executor API 单独验证物理链。

不要把普通 zero-policy T08 eval 行解释成 PDDL expert benchmark，也不要把双 Franka composition 的 7 个 split 直接套用普通 runner 的 train/test 种子段。

## 八、建议验收顺序

1. **先保证分数正确：** R01、R02、R10、R11、R20；每个任务均须成功/失败反例，特别是“目标附近但未完成”的状态。
2. **再保证 episode 与数据隔离：** R03–R09；任务明确绑定、多 episode 可运行、split 可证明互斥、loader 默认安全。
3. **修运行合同：** R12–R15；双指控制一致、SceneSpec 字段 consume/reject、相机按名返回、snapshot 可续跑。
4. **扩完整 benchmark：** T01–T08 population、四个 track、scene/task 生成、失败反馈与重规划、全场景碰撞和实际终态指标。
5. **最后冻结发布：** 完整源码/资产/依赖指纹、干净安装、多 seed 矩阵、失败统计和文档自动生成。

准入标准应是“任务定义正确、反例拒绝、专家成功、失败可解释、split 不泄漏、干净环境可复现”同时满足，而不是仅看 pytest 总数或一条成功视频。

## 附录 A：关键复现结果

| 检查 | 本轮结果 |
|---|---|
| `uv run --frozen pytest -q` | 299 passed，1 skipped，1 warning，27.46 s |
| ruff | 通过 |
| mypy | 143 个源文件，0 错误 |
| implemented task × supported backend 单 episode | 18 格，16 个完成循环，2 个 hand/PB 计分报错 |
| 单 Franka planned expert | PB 3/3，MS 3/3 |
| 双 Franka 专用 table relay | seeds 0、1 × 两个方向，4/4 成功，全部满足专用 acceptance 门禁 |
| 双 Franka train / episodes=2 | 第 2 次 reset 报 immutable scene seed 错误 |
| 双 Franka test / episodes=1 | seed=1000 reset 报错 |
| 默认双 Franka runtime | task=None |
| Allegro 完美目标姿态 | scene=true；MS task=false；PB task exception |
| 颠倒堆叠 | task=true；scene=false |
| spec_only LIBERO + 正确 7D action | 真正运行 PickCube，600 steps，status=ok |
| train + seed_base=1000 | status=ok，跨出 train 区间 |
| PB scene.initial_qpos=[0.11]*9 | 被忽略，返回 embodiment 默认 qpos |
| PB 单元素 reset qpos / 7D action | 均被静默接受 |
| T08 两个新 world 的 seed=0 / 1000 | 三物体 pose 最大差值=0.0 |
| Flexiv snapshot 前后的 commanded target | 变化 0.1 rad |
| T08 独立 solve + physical execute | 8/8 audits，29,790 physics steps，29.465 s，全终态谓词 true |
| 数据冻结源码 SHA-256 | 16 项中 12 项与当前代码不一致 |

诊断材料保留在本机 `/tmp/alpha_gym_*audit*`、`/tmp/alpha_gym_*probes*`；未上传原始群聊天导出，避免将整群记录复制为项目交付物。

## 附录 B：与 composition 生成时哈希不一致的源码

```text
alpha_gym/benchmarks/causal_dual_franka/env.py
alpha_gym/benchmarks/causal_dual_franka/expert.py
alpha_gym/benchmarks/causal_dual_franka/scene.py
alpha_gym/benchmarks/causal_dual_franka_composition/dataset.py
alpha_gym/benchmarks/causal_dual_franka_composition/legacy_schema.py
alpha_gym/benchmarks/causal_dual_franka_composition/rollout.py
alpha_gym/benchmarks/causal_dual_franka_composition/scene.py
alpha_gym/benchmarks/causal_dual_franka_composition/validate.py
alpha_gym/simulations/pybullet/config.py
alpha_gym/simulations/pybullet/grasp.py
alpha_gym/simulations/pybullet/supervisor.py
alpha_gym/simulations/pybullet/world.py
```

哈希变化不直接证明历史轨迹损坏；它证明必须单独解决当前版本与冻结数据之间的兼容性，不能默认等价。

## 附录 C：当前注册表全部任务

下表为本轮从注册表自动读取；默认后端只是字段值，spec_only 不代表该后端实际支持。

| Task ID | Embodiment | Status | 默认 backend | Horizon |
|---|---|---|---|---:|
| `articulated.door_open` | franka | implemented | maniskill | 200 |
| `articulated.drawer_open` | franka | implemented | maniskill | 200 |
| `articulated.faucet_turn` | franka | implemented | maniskill | 200 |
| `dexterous.allegro_inhand_cube` | allegro | implemented | maniskill | 300 |
| `dexterous.cabinet_open` | franka | smoke_placeholder | maniskill | 200 |
| `dexterous.dexgraspnet_static` | leap | spec_only | maniskill | 1 |
| `dexterous.leap_inhand_cube` | leap | spec_only | maniskill | 400 |
| `dexterous.trifinger_rotate_cube` | trifinger | implemented | maniskill | 250 |
| `long_horizon.causal_dual_flexiv_t08_v1` | dual_flexiv_umi3 | implemented | pybullet | 4000 |
| `long_horizon.libero_100_00` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_01` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_02` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_03` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_04` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_05` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_06` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_07` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_08` | franka | spec_only | maniskill | 600 |
| `long_horizon.libero_100_09` | franka | spec_only | maniskill | 600 |
| `long_horizon.robocasa_load_dishwasher_with_plate` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_make_tea_with_kettle` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_open_close_microwave_then_run` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_pour_milk_into_cup` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_put_groceries_on_shelf` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_set_table_two_seats` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_wash_dishes_with_sponge` | stretch | spec_only | maniskill | 1500 |
| `long_horizon.robocasa_wipe_counter_with_sponge` | stretch | spec_only | maniskill | 1500 |
| `mobile.robocasa_pickplace` | stretch | spec_only | maniskill | 400 |
| `mobile.stretch_navigate_pick` | stretch | spec_only | maniskill | 600 |
| `object_centric.causal_dual_franka_v1` | dual_franka | implemented | pybullet | 1600 |
| `object_centric.franka_tabletop` | franka | implemented | maniskill | 120 |
| `object_centric.peg_in_hole` | franka | implemented | maniskill | 300 |
| `object_centric.stack_blocks` | franka | implemented | maniskill | 200 |
