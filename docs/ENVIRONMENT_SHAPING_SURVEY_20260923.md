# 环境塑造：搭建、装配与空间改造资源调研

检索与核验日期：2026-09-23。面向 alpha_gym 双 Franka / 双 Flexiv 项目。

## 1. 结论与建议

**已有可复用资源，足以启动实验；但需要组合使用。** 积木小屋、互锁积木、家具装配、室内移动整理分别已有任务、数据和仿真工具。在本次核查的资源中，尚未发现一个已公开且完整覆盖“移动机器人建造可使用的庇护所—使用它完成后续任务—遭遇损坏后修复”的统一基准。这个结论限定于本报告的检索范围，不是对所有研究的不存在性证明。

建议优先采用以下组合：

| 项目目标 | 首选资源 | 复用方式 | 我们仍需新增 |
|---|---|---|---|
| 尽快跑通积木小屋 | [BulletArm](https://github.com/ColinKohler/BulletArm) | 小屋生成、物体资产、专家规划、终态判断 | 双臂执行、结构使用、扰动与恢复评价 |
| 研究物理风险和结构失效 | [BrickSim](https://github.com/intelligent-control-lab/BrickSim) + [StableLego](https://github.com/intelligent-control-lab/StableLego) | 互锁连接、装拆/崩塌、结构稳定性标签 | 真实材料校准、风险校准与失败代价 |
| 语言条件结构设计 | [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) | 文本—结构—稳定性监督 | 功能需求、可达性与完整执行序列 |
| 双臂协同搭建 | [APEX-MR](https://github.com/intelligent-control-lab/APEX-MR) / [VAMP-MR](https://github.com/vamp-mr/vamp-mr) | 任务分配、支撑/装配次序、异步运动规划 | Franka/Flexiv 机器人模型与接触执行适配 |
| 会议室布置、室内长程作业 | [BEHAVIOR-1K / OmniGibson](https://behavior.stanford.edu/) | 房屋尺度状态、移动双臂、长程任务和示教 | 会议室布局目标、通道/可达性与持续维护 |

这些推荐是结合公开资源和本地架构作出的工程判断。**如果只选一个近期起点，选 BulletArm 的任务定义并接入现有 PyBullet；如果研究重点是互锁砖的受力和失败，优先单独验证 BrickSim。** 不建议为调研立刻把所有仿真器重新加入 alpha_gym 主依赖。

## 2. 与任务书的对应关系

已读取用户提供的[科研任务书](https://sii-czxy.feishu.cn/docx/Nc0ddAI8qoEk4YxjPx3cf9YSnIg)，文档 revision 926。本报告只提炼研究目标，不复制申请表中的人员、预算等信息。

任务书要求机器人通过物体操作改变未来作业条件，并强调持久状态、物理风险、闭环规划、全身协同和无人兜底。由此可把相关任务分为三层：

1. **结构重建**：按指定布局搭积木、装家具，评价几何/连接正确性。
2. **功能建造**：搭出的结构要承重、跨越障碍、提供支撑或遮蔽，评价功能是否实现。
3. **持续环境塑造**：机器人利用改造后的环境继续工作；扰动或损坏后能够发现、维修并恢复功能。

第三层最接近任务书。“机器狗给自己建一个房子”应落实为入口可通行、内部可容纳、结构稳定、能够进入并持续使用等条件；仅有外观像小屋的积木终态不足以验证它。会议室布置则要验证人/机器人通路、座位和设备可达性、后续会议服务是否变容易。

检索覆盖 robotic construction、house building、block stacking、interlocking brick assembly、functional assembly、environment augmentation、rearrangement、long-horizon manipulation 等词族，优先读取论文、作者项目页、官方仓库和数据卡。另一个同名方向 [Automatic Environment Shaping](https://arxiv.org/abs/2407.16186) 指自动调整 RL 训练环境的观测、动作、奖励等，不等于机器人在物理世界里改造环境，未把它当作本项目已有基准。

## 3. 资源总览

本次整理 **24 组资源**，完整可筛选清单见 [CSV 资源矩阵](ENVIRONMENT_SHAPING_RESOURCE_MATRIX_20260923.csv)。P0/P1/P2 是本报告的项目优先级，不是资源官方排名。

| 资源 | 可获得的内容 | 主要用途 | 关键限制 |
|---|---|---|---|
| [BulletArm](https://colinkohler.github.io/BulletArm/api/tasks.html) | PyBullet 任务、资产、planner | 小屋、堆叠、随机形状搭建 | 桌面单臂；终态结构不等于长期功能 |
| [Ravens / CLIPort](https://github.com/cliport/cliport) | 任务、语言、演示生成、学习基线 | 金字塔堆叠、套件装配 | pick/place 原语接口；迁移到连续双臂需重新采集 |
| [ManiSkill 3](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/tasks/index.md) | GPU 仿真、堆叠/双机器人任务、按任务演示 | 扩大采样规模 | 具体任务的资产、演示和机器人支持须逐卡检查 |
| [BrickSim](https://arxiv.org/abs/2603.16853) | 互锁砖连接力学、装拆/崩塌仿真 | 物理风险与支撑规划 | Isaac Sim 依赖；不是现成全身建房 benchmark |
| [StableLego](https://github.com/intelligent-control-lab/StableLego) | 结构布局、体素、稳定性结果 | 稳定性预测与结构筛选 | 静力标签，无机器人示教 |
| [BrickGPT / StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) | 文本、砖布局、稳定性数据与生成模型 | 目标生成与结构先验 | 离散网格；无低层动作 |
| [APEX-MR / VAMP-MR](https://github.com/intelligent-control-lab/APEX-MR) | 双臂规划、任务配置、执行框架 | 异步协同搭建基线 | 原机器人模型需适配；物理接触另验证 |
| [LTRON / Break and Make](https://github.com/aaronwalsman/ltron) | 交互拆装、结构数据和评测 | 结构认知、拆解后重建 | 结构操作动作不是机械臂力控 |
| [WorkBenchMark](https://github.com/WorkBenchMark/dataset) | 400 个 Duplo 目标与对应初态真值 | 标准化结构目标 | 数据已发布；官方 sim 链接仍 TBD |
| [FurnitureBench / FurnitureSim](https://github.com/clvrai/furniture-bench) | 真机任务、示教、Isaac Gym 仿真 | 家具装配与精细接触 | 桌面模型家具；旧仿真依赖 |
| [FMB](https://functional-manipulation-benchmark.github.io/) | 真机演示、可打印部件与协议 | 重抓、插入、多步技能组合 | 原始基准主要是真机；不能直接当完整 sim |
| [RoCo](https://github.com/rocochallenge/roco_dataset_devkit) | 双臂齿轮箱 sim/real 数据与生成器 | 协同精密装配 | 工业件任务；硬件与本项目不相同 |
| [AssemblyBench](https://github.com/merlresearch/AssemblyBench) | 工业件、手册、6-DoF 轨迹、物理评价 | 装配顺序和轨迹可行性 | 零件轨迹不是机器人控制数据 |
| [dm_construction](https://github.com/google-deepmind/dm_construction) | 抽象物理建造任务与 Docker 环境 | 物理规划消融 | 仓库已归档；无真实机械臂 |
| [BuildArena](https://build-arena.github.io/) | Besiege 中的工程建造与测试 | 桥梁承载、功能性设计 | 游戏构造 API；不验证机器人操作 |
| [MineRL BASALT / BEDD](https://arxiv.org/abs/2312.02405) | Minecraft 建房任务、图像动作数据 | 长程语义规划、人类偏好评价 | 游戏物理不等于真实结构力学 |
| [Assembly101](https://assembly-101.github.io/) | 人类拆装视频、手姿、错误标注 | 过程感知与错误检测 | 无机器人 action |
| [IKEA ASM](https://ikeaasm.github.io/) | 人类家具装配视频和标注 | 步骤与状态理解 | 无接触物理环境 |
| [BEHAVIOR-1K](https://behavior.stanford.edu/) | 全屋任务、仿真、移动双臂示教 | 会议室/室内布置与长期操作 | 没有直接对应的野外建房任务 |
| [Habitat / ReplicaCAD](https://aihabitat.org/datasets/replica_cad/) | 可动物体、室内布局、物理参数 | 移动重排、布局与通行 | 是房屋内部操作，非房屋建造 |
| [Blox-Net](https://bloxnet.org/) | 语言设计—仿真—真实积木搭建系统 | 设计和执行闭环参考 | 本轮未核实完整可下载基准包 |
| [Learning to Build](https://arxiv.org/abs/2602.23934) | 15 个 2D 目标/障碍条件搭建实验 | 无固定蓝图的适应性建造 | 本轮未核实公开代码和数据包 |
| [TERMES](https://wyss.harvard.edu/robotic-construction-crew-needs-no-foreman/) | 群体建造与施工可达性方法 | 建阶梯辅助后续施工 | 专用砖/机器人，非通用即装环境 |
| [Autonomous Dry Stone / HEAP](https://www.gramaziokohler.arch.ethz.ch/web/e/forschung/382.html) | 非规则石材的室外闭环施工系统 | 开放环境材料认知与施工 | 未核实统一开放仿真/轨迹包 |

## 4. 重点资源的可用性分析

### 4.1 BulletArm：最接近现有 alpha_gym 的小屋任务

官方文档列出 HouseBuilding 1–4：从方块加三角屋顶，到多支撑、多层横梁和屋顶；另有随机形状底座的 Improvise House Building。代码还包含坡面、不平整地面及拆解变体。它已经提供环境和 planner，适合先复用任务而后生成数据。[任务文档](https://colinkohler.github.io/BulletArm/api/tasks.html)、[源码](https://github.com/ColinKohler/BulletArm/tree/main/bulletarm/envs)。

本地查看 HouseBuilding2 的成功判据，核心是屋顶同时位于两个底座上。这可以验证简单支撑关系，但没有直接检查长时承载、机器人进入、外力扰动后的稳定性或建筑空间功能。底层 `fast_mode=True` 默认会跳过部分机械臂运动的物理仿真；研究物理风险时必须显式记录并设置相关选项，不能把快速模式结果当完整接触执行证据。[环境配置](https://github.com/ColinKohler/BulletArm/blob/main/bulletarm/envs/configs.py)、[HouseBuilding2 判据](https://github.com/ColinKohler/BulletArm/blob/main/bulletarm/envs/block_structure_envs/house_building_2_env.py)。

建议先保留官方单臂版本作为对照；在 alpha_gym 内重新定义双臂版本及额外评测，不混用二者的排行榜成绩。坡面变体是在坡面上搭结构，不应误写成“机器人自主搭坡道”。

### 4.2 BrickSim：适合互锁积木的连接、承载与崩塌

BrickSim 是 2026 年公开的 Isaac Sim 扩展，用单独的连接力学模型和凸二次规划处理互锁受力，刚体运动由底层引擎承担。它展示了装配、拆卸和结构崩塌；论文报告在 150 个真实结构上的静态稳定性验证。该结果是作者报告的特定测试集性能，本轮没有复现实验，也不能据此保证任意 LEGO 或真实建筑材料都准确。[论文](https://arxiv.org/abs/2603.16853)。

仓库有 assembly、in-hand、teleop/record/replay 示例。当前开发配置要求 Python 3.11、Linux x86-64；依赖 NVIDIA/Isaac Sim 和原生扩展，因此建议独立环境或容器。它与 `bricksim.org` 上同名 CAD 项目不是同一资源。[代码与安装](https://github.com/intelligent-control-lab/BrickSim)、[版本约束](https://github.com/intelligent-control-lab/BrickSim/blob/main/pyproject.toml)。

项目价值在于评价“中间结构能否暂时站稳”“第二只手是否必须支撑”“何时会断开”。对重力堆叠木块可先用 PyBullet；对互锁砖不宜只用固定约束粘住就声称模拟了卡扣受力。泡沫板、磁吸件、榫卯等连接也不能直接继承 LEGO 参数。

### 4.3 StableLego 与 StableText2Brick：结构数据，不是机器人轨迹

StableLego 论文给出 50k+ 三维对象的积木布局和稳定性结果；仓库提供体素、任务图和稳定性分数，求解依赖 Gurobi。数据包含不稳定设计，不能把总规模写成稳定成功样本数。[论文](https://arxiv.org/abs/2402.10711)、[数据入口与格式](https://github.com/intelligent-control-lab/StableLego)。

StableText2Brick 的官方数据卡列出 42,604 个训练结构、4,785 个测试结构，共 47,389 个，来自 28k+ 独立对象，覆盖 21 类，结构限于 20×20×20 网格。它补充了文本描述和稳定结构监督。实际表字段是 `bricks`，数据卡说明部分仍沿用 `lego` 名称，写读取器应以实际 schema 为准。[官方数据集](https://huggingface.co/datasets/AvaLovelace/StableText2Brick)、[BrickGPT](https://github.com/AvaLovelace1/BrickGPT)。

可用于训练目标生成、关系图和稳定性预测；要训练操作策略，还需把结构转换成可执行装配顺序，并采集双臂观测、动作、接触和失败恢复数据。划分数据应按 `object_id` 或结构族分组，不能只随机拆分同一对象的多个 caption/布局。

### 4.4 APEX-MR / VAMP-MR：直接相关的双臂规划对照

APEX-MR 提供双臂 LEGO 的任务分配、运动规划和异步执行，并含论文中 9 个结构的实验入口。默认使用 MoveIt fake hardware 进行碰撞检查与 RViz 展示，Gazebo 为可选可视化；不能把默认运行解释为已经完成接触动力学验证。原实现使用双 GP4，迁移本项目仍需机器人、工具和抓取/支撑姿态适配。[官方仓库](https://github.com/intelligent-control-lab/APEX-MR)。

其后续 VAMP-MR 已公开，使用 CPU SIMD 加速多臂规划且不依赖 ROS；2026 年的新实验可优先评估该实现。APEX 的 Gurobi 需求与抓取/支撑姿态搜索配置有关，并非所有默认模式都必须运行同一求解链。[VAMP-MR](https://github.com/vamp-mr/vamp-mr)。

建议将它作为规划层对照，独立比较串行双臂、同步双臂与异步双臂的 makespan、互等时间、碰撞/支撑违约及失败后重规划。

### 4.5 WorkBenchMark：任务确实已发布，仿真尚未完整交付

项目页面描述 400 个 LEGO Duplo 任务、四档难度和 MuJoCo + LIBERO 仿真，但页面下方仍显示 simulation link 和启动步骤 TBD，许可也标为 planned。**不能把它整体写成“尚无任何数据”，也不能写成“环境已经即装即跑”。** 官方数据仓库确有目标 YAML 与用于评价的初态真值。[项目页](https://workbenchmark.github.io/)、[数据仓库](https://github.com/WorkBenchMark/dataset)。

本轮下载并逐个解析 800 个 YAML，核对 400 对目标一致性、位置/旋转维数，得到：

| 档位 | 目标数 | 实际每任务积木数 | README 标称 |
|---|---:|---:|---|
| Tier 1 | 100 | 2 | 2 |
| Tier 2 | 100 | 2–4 | 3 |
| Tier 3 | 100 | 4–11 | 4–7 |
| Tier 4 | 100 | 6–12 | 6–12+ |

此外 README 说 y 为竖直轴，但 Tier1/001 的两个竖直堆叠部件在 z 上相差 0.0191，y 相同。**这是文档/样例不一致的核查结果，不据此断言全部数据的坐标约定。** 接入前需渲染典型实例确认单位、轴向、部件原点和连接几何。仓库树中本轮未见 LICENSE 文件；计划许可不能替代正式许可。[README](https://github.com/WorkBenchMark/dataset/blob/main/README.md)、[具体样例](https://github.com/WorkBenchMark/dataset/blob/main/benchmark_tasks/tier1/task_001.yaml)。

`ground_truth/initial_blocks` 只能交给 evaluator/reset，不得作为感知型 policy 的输入。当前最适合复用其目标规格与分层思路，等环境和协议补齐后再报告官方可比成绩。

### 4.6 家具、功能装配和工业装配

FurnitureBench 同时给出真机任务、FurnitureSim 和 5,100 条成功遥操轨迹，约 219.6 小时；适合插接、旋拧、装配阶段等连续操作研究。它使用桌面家具模型，不是搬运真实会议室桌椅；FurnitureSim 基于 Isaac Gym/Factory，也不是当前 Isaac Lab 的同名直接替代。[数据文档](https://clvrai.github.io/furniture-bench/docs/tutorials/dataset.html)、[仿真安装](https://clvrai.github.io/furniture-bench/docs/getting_started/installing_furniture_sim.html)。

FMB 提供 22,550 条演示和可打印 CAD，任务涉及借助环境夹具重定向、重抓和插装，适合研究“改变/利用作业条件”。这些轨迹包含不同技能阶段，不能等同于 22,550 次完整多件装配。官方 HF 数据卡为 CC-BY-4.0。[项目](https://functional-manipulation-benchmark.github.io/)、[数据](https://huggingface.co/datasets/charlesxu0124/functional-manipulation-benchmark)。

RoCo 更贴近双臂工业装配，提供仿真和真机的 RGB-D、关节状态、动作以及 HDF5 devkit；原 benchmark 环境在独立仓库。注意其 Galaxea R1/R1 Lite 与 alpha_gym 的双 Flexiv R1＋UMI3 不能按名称直接视为同一动作空间。[devkit](https://github.com/rocochallenge/roco_dataset_devkit)、[环境](https://github.com/rocochallenge/gearboxAssembly)。

2026 年 AssemblyBench 提供 2,789 个工业对象、多模态装配手册、零件与 6-DoF 运动轨迹；仿真评价使用单独锁版本的 Newton 环境。它适合装配顺序、轨迹几何/物理可行性研究，不能直接替代机器人示教。代码 AGPL-3.0-or-later，数据还需区分其发布许可与 Fusion 360 上游条款。[代码与数据入口](https://github.com/merlresearch/AssemblyBench)、[评价环境](https://github.com/merlresearch/AssemblyBench/blob/main/tools/evaluation/README.md)。

### 4.7 从桌面扩展到房屋尺度

BEHAVIOR-1K 的价值是全屋物体状态、移动操作和长时程任务。当前 2026 Challenge 官方页面给出 100 个任务、20,000 条遥操示教；LeRobot V3 数据约 3.27 TB，原始 HDF5 重放数据约 1.44 TB。它与“会议室布置”方向更接近，但任务总库的 1,000 类与挑战中 100 类不可混称，数据集也不是全 1,000 类都等量示教。[挑战](https://behavior.stanford.edu/challenge/index.html)、[数据](https://behavior.stanford.edu/challenge/dataset.html)。

ReplicaCAD 提供可动家具、关节对象、碰撞几何和质量/摩擦等物理参数，可以支持室内重排；静态房屋扫描和房间模型本身不包含建造过程。资产采用 CC-BY-4.0，公开下载覆盖的场景与论文总场景数也有保留测试集的区别。[官方资产页](https://aihabitat.org/datasets/replica_cad/)。

建议将室内布局路线与桌面搭建路线共享任务图、观测状态和评测格式，而不是强行将两个仿真器的原始控制接口混为一体。

## 5. 数据该如何选

| 需要训练/评价的能力 | 优先数据 | 能直接监督什么 | 还缺什么 |
|---|---|---|---|
| 文本生成目标结构 | StableText2Brick | 语言、砖布局、稳定性 | 功能意图、可达性、动作 |
| 判断结构稳不稳 | StableLego；BrickSim 结构实验 | 稳定性与连接受力 | 本项目材料的真值校准 |
| 学双臂搭建策略 | 自采 BulletArm 迁移任务；RoCo | 本机双臂动作；外部装配先验 | 控制空间映射、失败/恢复演示 |
| 学精密装配技能 | FurnitureBench；FMB | 真机观测和动作 | 跨机器人、跨物体迁移 |
| 理解过程、检测错误 | Assembly101；IKEA ASM | 人类步骤、手物状态 | 机器人动作与触觉真值 |
| 学室内长程策略 | BEHAVIOR 2026 demos | 语言、移动双臂、RGB-D、状态 | 本项目会议室与硬件适配 |
| 学结构记忆与重建 | LTRON | 交互拆解与重建 | 接触动力学和全身运动 |
| 学开放式建房规划 | BASALT/BEDD | 建房操作与人类评价 | 真实物理、机械臂动作 |

Assembly101 含 4,321 个拆装视频以及错误/纠正行为；2026 年官网已宣布向官方 Hugging Face 迁移，适合本项目状态维护和失败识别方向。[官网与入口](https://assembly-101.github.io/)、[HF](https://huggingface.co/datasets/cvml-nus/assembly101)。BEDD 的约 26M 图像动作对和近 14k 视频覆盖 BASALT 多种任务，并非全是建房；房屋搭建是其中的 BuildVillageHouse 子任务。[论文](https://arxiv.org/abs/2312.02405)、[官方数据索引](https://github.com/openai/Video-Pre-Training/blob/main/README.md)。

**目前最缺的是与项目目标一致的“失败—恢复—继续使用”数据。** 这个判断来自上述资源的任务和数据范围对比。建议把成功演示作为启动材料，同时主动采集支撑滑移、连接未到位、临时障碍、材料短缺、局部坍塌、误判后恢复；避免数据全是规划器成功回合。

## 6. 哪些资源只能作辅助

LTRON 的 Break and Make 强于通过拆解建立结构认知；官方 README 推荐稳定论文分支，并提醒 master 存在不稳定/未公开依赖。它的动作是对积木结构的操作，不能证明具身抓取能力。[LTRON](https://github.com/aaronwalsman/ltron)、[2024 扩展论文](https://arxiv.org/abs/2410.01111)。

dm_construction 适合低成本研究关系图、物理预测与搜索，官方仓库已于 2022 年归档，运行依赖 Docker。BuildArena 的桥梁承载等功能评价很有参考价值，但其构造 API 和 Besiege 游戏环境没有机械臂抓取、执行可达性验证。[dm_construction](https://github.com/google-deepmind/dm_construction)、[BuildArena](https://build-arena.github.io/)。

Blox-Net 展示语言到设计、物理反馈和真实搭建的完整思路；Learning to Build 研究不固定蓝图、由目标与障碍定义的 15 个 2D 任务。这两项值得作方法对照，本轮没有将未核实的下载包标成“已可直接使用”。[Blox-Net](https://bloxnet.org/)、[Learning to Build](https://arxiv.org/abs/2602.23934)。

TERMES 会为后续施工搭建可攀爬阶梯；环境改造直接影响机器人的可达域。另一项 [Optimal Structure Synthesis for Environment Augmenting Robots](https://arxiv.org/abs/1812.04190) 明确研究如何用有限积木扩展环境可通行性，两者对任务定义特别有价值。Autonomous Dry Stone 则提供不规则材料、实时扫描和施工偏差反馈的真实室外范例。它们应作为科学问题和系统参考，本轮未确认可直接复用的完整现代 benchmark 套件。[TERMES](https://wyss.harvard.edu/robotic-construction-crew-needs-no-foreman/)、[Dry Stone](https://www.gramaziokohler.arch.ethz.ch/web/e/forschung/382.html)。

## 7. 建议的 alpha_gym 任务集与评价协议

以下是本报告提出的设计建议，尚未实现，也不是已有论文的官方协议。

### 任务族

| 任务族 | 初态与目标 | 环境塑造特征 | 主要复用 |
|---|---|---|---|
| 小屋结构 | 散乱材料 → 支撑/横梁/屋顶 | 先建立搭建链和结构图 | BulletArm |
| 可承载桥梁 | 两侧区域隔开 → 搭桥并运送物体 | 建造改变后续通行能力 | BulletArm 资产 + 新功能测试 |
| 临时支撑/脚手架 | 原目标不可达/不稳定 → 添加支撑 → 完工撤除 | 中间结构服务后续动作 | StableLego + 双臂规划 |
| 互锁庇护所 | 散砖 → 可进入空间 → 进入/停驻 | 同时验证连接、空间与使用 | BrickSim + 新移动机器人接口 |
| 结构维修 | 已建结构部分损坏 → 诊断 → 维修 → 使用 | 长程记忆和恢复 | 同一任务族的扰动扩展 |
| 作业空间布置 | 杂乱房间 → 可通行、可服务的布局 | 改变未来任务成本 | BEHAVIOR/ReplicaCAD |

每个 episode 应记录 `scene_before`、`modification_trace`、`scene_after`、`downstream_rollout`，以及支撑/连接/通行关系的变化。双臂版本要允许一臂暂时支撑、另一臂装配，并显式记录双臂占用和接触约束。

### 评价指标

不能只报告最终物体位姿或累计奖励，建议至少分开报告：

- **建造成功**：结构/连接图满足目标，机器人松手，静置后仍满足条件。
- **功能成功**：实际载荷、通行、进入或后续操作完成；承载阈值和测试时长预注册。
- **塑造收益**：与不改造、随机改造、预布置理想环境作匹配对照，测后续成功率、时间/能耗差异，并计入建造成本。
- **过程风险**：坍塌、失控滑移、碰撞、不可恢复损坏和近失效次数，保留最坏回合而不只看平均。
- **恢复能力**：故障检测率/延迟、恢复成功率、恢复额外时间、材料消耗、人工干预率。
- **状态认知**：支撑/连接/遮挡关系准确度，状态估计误差和置信度校准；评分用真值但策略端不泄漏真值。
- **协同效率**：makespan、双臂等待时间、无效动作、支撑违约；执行失败后的重规划次数与成功率。

“塑造收益”要避免初态难度差异造成伪提升。仿真可从同一快照分出有/无改造两个分支；真机用配对布置、多次随机重复与预先规定的成本统计口径。风险/收益建议报告分布和置信区间，不强行合成单一分数。

### 泛化划分

按结构拓扑/对象族、材料与连接参数、机器人、场景和扰动类型分别划分。至少包含未见结构、未见材料组合、位置/摩擦/质量偏移、局部损坏四类。来自同一 CAD 对象的多种布局和文本描述须放在同一分区；规划器使用全状态的对照应单列 oracle track。

## 8. 接入现有代码的建议顺序

当前主线只维护双 Franka 与双 Flexiv 的 PyBullet Runtime V2，任务注册、场景、控制、数据和评测层已分离。以下工期仅为工程估计，假设现有硬件、数据格式和依赖环境可用，不是已完成承诺。

| 阶段 | 工作 | 验收条件 | 粗略工作量 |
|---|---|---|---|
| 1 | 独立运行 BulletArm；迁移小屋目标/资产到现有双臂 runtime | 单臂对照可跑；双臂 reset/step/观测/成功判据一致；保存失败 | 约 1–2 周 |
| 2 | 加桥梁/支撑/承载测试及结构分组 split | 改造前后功能差异可量化；无真值泄漏 | 约 2–4 周 |
| 3 | 独立 BrickSim + APEX/VAMP 原生任务验证 | 校准连接；小规模真机与仿真失效排序一致 | 约 2–4 周 |
| 4 | 将数据结构接入 StableText2Brick/StableLego，生成双臂轨迹 | 统一对象/连接图；按对象族划分；复现生成种子 | 与阶段 2–3 部分重叠 |
| 5 | 房屋尺度移动操作与损坏恢复 | 有移动携料、通行/进入、损坏检测与修复全链 | 独立系统阶段，需另评估 |

最小可发表问题可以聚焦“为后续任务构建支撑/桥梁，并在扰动后修复”，其额外贡献由功能性评价、风险与恢复数据证明。不要只把 HouseBuilding 换成双臂、增加几种颜色就称为全新的环境塑造能力。

## 9. 可复现性、许可和运行门槛

| 资源 | 本轮核实的门槛/状态 | 接入处理 |
|---|---|---|
| BulletArm | 官方最后 push 为 2023-11-17；LICENSE 为 MIT，README 留有 GPL 旧描述 | 固定源码版本、保存 LICENSE；隔离旧依赖 |
| CLIPort | README 有旧 Python/Torch 安装组合；任务来自 Ravens，部分 U-Net 使用 GPL | 环境与学习模型分开；按文件保留上游声明 |
| BrickSim | 当前开发依赖 Python 3.11、Linux x86-64、Isaac Sim 和原生组件 | 单独 uv 环境，不并入 alpha_gym 基础 extras |
| StableLego | Gurobi；静力求解不能直接证明动态安全 | 先采样校准，再批量生成标签 |
| APEX/VAMP | APEX 为 ROS/MoveIt 传统栈；VAMP-MR 为独立新实现 | 固定机器人、配置和算法版本，比较同一输入 |
| FurnitureSim | Isaac Gym / Factory | 固定驱动与镜像，勿默认为 Isaac Lab 兼容 |
| WorkBenchMark | 本轮数据仓库未见 LICENSE；sim 链接 TBD | 保留待确认状态，不发布重新打包数据 |
| BEHAVIOR | 代码与场景资产不同条款，部分场景资产加密 | 使用官方获取方式，不能按代码 MIT 推断资产许可 |
| AssemblyBench | 代码 AGPL；数据涉及上游 CAD 许可；Newton 评价单独锁版本 | 分清代码、数据、模型、资产各层来源 |

上述是资源发布信息核查，不代替正式授权审查。依据：[BulletArm LICENSE](https://github.com/ColinKohler/BulletArm/blob/main/LICENSE)、[CLIPort README](https://github.com/cliport/cliport)、[BrickSim pyproject](https://github.com/intelligent-control-lab/BrickSim/blob/main/pyproject.toml)、[BEHAVIOR 资产说明](https://behavior.stanford.edu/getting_started/important_concepts.html)、[AssemblyBench](https://github.com/merlresearch/AssemblyBench)。

本轮没有下载 TB 级数据，也没有在主项目安装 Isaac Sim/OmniGibson。对这类资源，“已核实”指官方代码、数据入口或发布说明可见，不表示在本机完成安装、全量下载或论文性能复现。

## 10. 本轮核查与交付记录

- 读取任务书 revision 926，并据此区分搭建终态与持续环境塑造。
- 检查 24 组资源的官方论文/项目/代码/数据入口；对主要 GitHub 仓库另外查询默认分支、许可元数据、归档状态和最后 push 时间。仓库活跃度不作为物理准确性的证明。
- 下载并逐个解析 WorkBenchMark 的 400 个目标和 400 个真值 YAML；没有将第三方数据重新提交到 alpha_gym。
- 检查 BulletArm 小屋成功判据、运行选项和专家入口；完成下述五任务冒烟运行。
- 推送已有双臂改造至 `ZhangHanbo/alpha_gym` 的 `master`，提交 `d0fc22a`。本轮验证：177 项 pytest 通过；Ruff 通过；Mypy 检查 84 个源码文件通过。
- PDDLStream 工作副本包含既有隔离补丁，已将其保存为可应用的有效 unified diff，并核对 reverse-apply；主库固定公开 upstream commit，未向第三方仓库提交。主库中报告的 submodule dirty 状态对应该已记录补丁。

资源矩阵：[ENVIRONMENT_SHAPING_RESOURCE_MATRIX_20260923.csv](ENVIRONMENT_SHAPING_RESOURCE_MATRIX_20260923.csv)。所有“建议、工期和新任务协议”均为本报告提出；公开项目性能和规模按上文官方来源区分，未混作本机测试结果。

### BulletArm 本机冒烟结果

配置：Python 3.11.15、PyBullet 3.2.7、NumPy 1.26.4、SciPy 1.17.1、scikit-image 0.24.0；Panda、`render=False`、`fast_mode=False`、seed 0，每任务最多请求 20 个 planner 动作，保留其他官方默认设置。源码在临时目录，额外图像依赖使用 uv 临时环境；没有把 BulletArm 加入 alpha_gym 依赖。

| 任务 | reset/step | planner 动作数 | 末步 reward | done | 本轮解释 |
|---|---|---:|---:|---|---|
| block_stacking | 通过 | 6 | 1 | true | 达到该环境成功条件 |
| house_building_1 | 通过 | 8 | 0 | true | 终止但未成功 |
| house_building_2 | 通过 | 4 | 1 | true | 达到该环境成功条件 |
| house_building_3 | 通过 | 6 | 0 | true | 终止但未成功 |
| house_building_4 | 通过 | 20 | 0 | true | 终止但未成功 |

五个环境均可实例化并执行动作，但本轮两个任务成功、三个未成功。**`done=True` 不等于成功。** 这只证明环境接口和部分专家回合可运行；每任务仅一个 seed，没有统计成功率或复现论文性能。不能据此声称 Panda 动态模式下所有小屋专家已可靠可用；接入时需单独检查专家、控制参数、终止原因和种子鲁棒性。

核心运行代码（在安装官方依赖并能导入 `bulletarm` 的独立环境中）：

```python
import pybullet as p
from bulletarm import env_factory

tasks = ["block_stacking", "house_building_1", "house_building_2",
         "house_building_3", "house_building_4"]
for task in tasks:
    env = env_factory.createEnvs(
        0, task,
        {"render": False, "seed": 0, "fast_mode": False, "robot": "panda"},
    )
    try:
        obs = env.reset()
        for step in range(1, 21):
            obs, reward, done = env.step(env.getNextAction())
            if done:
                break
        print(task, step, float(reward), bool(done))
    finally:
        if p.isConnected():
            p.disconnect()
```

GitHub 源码树快照（tree SHA，不是 commit SHA）：BulletArm `dbe0a42d5c724d283f5d643856ad65b82265a556`；WorkBenchMark/dataset `589b3b930a290e479adf0c2ab0d100e2c96cb915`。源代码/数据来自当日官方 main 分支归档，审计与运行中间文件在 `/tmp/alpha_environment_survey`，不属于持久交付或已发布数据集。
