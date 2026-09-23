# Dual-Flexiv 桌面物品整理 Benchmark：Pilot 实现与验收报告

日期：2026-09-10  
数据集 ID：`causal_pybullet_dual_flexiv_tabletop_organization_v1`  
状态：**prototype pilot，非 canonical release**

## 1. 本轮交付范围

本轮按照《Dual-Flexiv Tabletop Organization Benchmark Plan》实现了可执行的桌面整理 benchmark，并只生成小规模 pilot：

- 28 个任务模板全部进入实际数据人口；
- 11 类有限原子技能全部由统一专家接口执行和标注；
- 9 个冻结集合各生成 15 条，共 135 条 episode；
- 每条 episode 包含三相机 RGB-D、20 维 UMI 动作、机器人与场景状态、PDDL problem、Goal Graph、语义段、H16 窗口、元数据和文件校验和；
- 没有生成规划中的完整规模数据；
- 所有 episode 都经过生成时检查、根级复核、独立数值审计和可视化抽查。

数据位于：

```text
artifacts/dual_flexiv_tabletop_organization_pilot_v1/
```

## 2. 实现结构

核心代码位于：

```text
alpha_gym/benchmarks/causal_dual_flexiv_tabletop_organization/
├── ontology.py       # 物体、容器、布局、split 和技能本体
├── tasks.py          # 28 个任务模板与 11 类原子技能
├── scene.py          # 确定性场景采样、槽位、目标位姿与 OOD 因子
├── graph.py          # 状态相关 Goal Graph、PDDL problem 和验证
├── world.py          # PyBullet 桌面、物体、容器、相机和传感器状态
├── expert.py         # 双臂调度、技能执行、恢复和轨迹记录
├── dataset.py        # episode writer、H16、检查和根清单
├── assets.py         # 开源资产缓存、许可与哈希清单
└── pddl/domain.pddl  # PDDL domain
```

命令行入口：

```text
tools/generate_dual_flexiv_tabletop_organization.py
```

生成器支持 `--resume`，并支持确定性的 `--shard-count/--shard-index`。分片只负责互不重叠的 episode；完整根清单由非分片 finalization 统一写入，避免多个 worker 竞争写根文件。

## 3. 任务和技能覆盖

28 个任务分为四个具有生活语义的 family：

- `PA`：按类别、属性或指定容器归置物品；
- `TT`：把餐具整理到托盘、碗架或指定桌面区域；
- `CM`：需要先打开、解锁或按键开启容器，再归置物品并关闭；
- `ST`：包含依赖、并行或双臂 Guard 的多阶段整理。

固定的 11 类技能为：

1. `PICK`
2. `PLACE_IN`
3. `PLACE_ON`
4. `STACK`
5. `OPEN_LID`
6. `CLOSE_LID`
7. `OPEN_DRAWER`
8. `CLOSE_DRAWER`
9. `PRESS_BUTTON`
10. `SLIDE`
11. `HOLD`

高层复杂性来自物体类别、数量、容器 affordance、桌面布局、初始状态、依赖边和合法并行顺序的组合，不通过无限增加低层技能制造复杂度。

## 4. 场景与观测

场景包含四类桌面布局、八类常见家庭物品、六类容器以及 1--3 个真实物理 distractor。视觉模型采用可辨认的复合几何，碰撞模型保持简单、可审计；Asset OOD 使用独立视觉变体而不改变任务语义。

每条轨迹按以下频率记录：

- 物理：240 Hz；
- 控制、动作和状态：20 Hz；
- 主相机与两路腕部 RGB-D：5 Hz，并强制记录首尾帧；
- 相机记录 RGB、米制深度、内参、`world_from_camera` 外参和时间戳。

模型输入不包含仿真器 full observability。完整状态只用于：构造 PDDL problem、生成 ground-truth Goal Graph、驱动专家、计算成功谓词以及离线审计。

## 5. 数据人口与 split

本轮严格生成以下规模：

| Split | Episode 数 | 变化因素 |
|---|---:|---|
| train | 15 | 训练分布 |
| validation | 15 | 训练分布中的独立 scene/seed |
| test_id | 15 | ID 测试 |
| test_binding_ood | 15 | 未见物体--容器任务绑定 |
| test_count_ood | 15 | 未见目标物数量 |
| test_graph_ood | 15 | 未见依赖/并行图结构 |
| test_layout_ood | 15 | 未见桌面布局 |
| test_asset_ood | 15 | 未见视觉资产变体 |
| test_language_ood | 15 | 同一程序的未见语言表达 |
| **合计** | **135** | **28 个任务模板全部覆盖** |

每个 episode 独立保存：

```text
trajectory.npz  h16.npz  scene.json  plan.json  problem.pddl
segments.jsonl  metadata.json  hashes.json
```

根目录保存不可变 population、实际 manifest、任务目录、资产清单、协议、汇总审计和 `COMPLETE` 标志。

## 6. 最终数据审计

根级 `audit.json` 的最终结果：

| 项目 | 结果 |
|---|---:|
| Episodes | 135 |
| Actions | 91,577 |
| Semantic segments | 1,179 |
| 同步三相机时间点 | 23,085 |
| H16 windows | 24,997 |
| 动作长度 min / median / p95 / max | 130 / 575 / 1508.6 / 2441 |
| 语义段数量 min / median / p95 / max | 2 / 8 / 19 / 21 |
| 控制器拒绝动作 | 0 |
| 最坏物体终点误差 | 14.05 mm |
| 发布门限 | 20 mm |
| 所有 episode gate | PASS |

H16 窗口不会跨越语义节点、Guard 边界或恢复边界。训练采样协议规定先均匀采 episode，再在该 episode 内均匀采窗口，并限制单条长轨迹贡献；禁止把所有 H16 全局混池，否则最长轨迹会被严重过采样。

## 7. 生成过程中发现并处理的问题

### 7.1 工作空间与场景打包

初始布局中存在容器、物体和双臂可达空间竞争。通过显式桌面槽位、容器 footprint、目标容量和确定性 rejection sampling 修复，并为每个 scene 保存最终布局与 lineage，保证重跑可复现。

### 7.2 移动容器内物体的碰撞策略

在 G0 未标定前，移动抽屉/盒盖与内部小物体的接触容易引入高能穿透和 solver 不稳定。因此 pilot 对移动容器--物体碰撞采取显式禁用，容器动作用有界关节电机代理；状态和标签均明确声明该限制，不能用于宣称已验证的真实接触动力学。

### 7.3 抽屉目标高度偏差

独立按容器类型统计终点误差时，发现 29 条 episode、43 个抽屉目标存在系统性的 24--28 mm Z 偏差。原因是目标位姿按照视觉抽屉底面计算，但 pilot 中物体实际由静态支撑面承载。

修复内容：

- 将抽屉目标支撑高度改为真实静态支撑面；
- 新增抽屉目标高度回归测试；
- 将 29 条旧 episode 移到可恢复目录，而不是直接删除；
- 完整重生成这 29 条轨迹、相机和哈希；
- 将根级终点误差门限从宽松值收紧为 20 mm。

修复后抽屉目标最大误差为 4.29 mm，所有容器类型的全局最大误差为 14.05 mm。旧版本位于：

```text
artifacts/dual_flexiv_tabletop_organization_pilot_v1_pre_drawer_z_fix_20260910/
```

### 7.4 根清单确定性序列化

任务目录中的 `frozenset` 在首次根清单写入时无法 JSON 序列化。现已使用排序后的稳定表示，新增对应单元测试，保证跨运行的任务目录和根哈希确定。

### 7.5 长轨迹对训练采样的偏置

轨迹长度范围为 130--2441 步。若直接把所有 H16 窗口混合，长任务会对训练分布产生约 19 倍的隐式权重。协议已冻结为 episode-first sampling，并在 writer 和 protocol 中记录此要求。

### 7.6 相机与渲染

跨 split 的起止帧和长任务多时刻三相机画面均已人工抽查：

- 主相机能看到桌面初态、容器和整理后的结果；
- 执行侧腕部相机在抽查的操作节点能看到目标或容器；
- 非执行侧腕部在个别姿态被自身机械臂遮挡，这是已知的 pilot 限制；
- 当前无可用 EGL，使用 TinyRenderer，因此视觉质量适合数据结构和语义审计，但不作为最终 photorealistic 视觉域验收；
- 蓝白棋盘背景和参数化低多边形容器需要在 canonical 视觉资产阶段替换。

## 8. 测试结果

新增专项测试覆盖：

- 28 个任务和 11 类技能目录完整性；
- 9 split 各 15 条的确定性 population；
- ID/OOD 因子隔离；
- PDDL problem 生成和解析；
- Goal Graph 拓扑、Guard 和语义段；
- 桌面、物体、六类容器与按钮状态；
- 20 维动作、T/T+1、时钟和相机同步；
- H16 边界和 episode 哈希；
- 抽屉支撑高度回归；
- 根清单稳定 JSON 序列化。

最终全仓回归：

```text
346 passed, 1 skipped, 0 failed, 2 warnings
```

两个 warning 分别来自 SAPIEN 的本机 Vulkan ICD 探测，以及 Tamer 不支持 timeout；当前数据生成使用 PyBullet 路径，且 PDDL 验证完成，因此不影响本轮结果。

## 9. 开源资产缓存

缓存目录：

```text
~/.alpha_gym/cache/dual_flexiv_tabletop_organization/v1/
```

已缓存 YCB bowl 和 mug 的 Google 16k 公开模型包，并记录来源、许可、原始文件哈希和缓存路径。它们目前作为尺寸/视觉参考资产保留；pilot 的主动碰撞几何仍使用可审计的参数化模型。任何 canonical 发布都必须逐项完成许可复核，并固定最终使用的 visual/collision mesh 哈希。

## 10. 当前不能宣称的能力

这 135 条数据是完整的软件链路 pilot，但明确不是 canonical sim-to-real 数据。以下条件尚未满足：

- 双臂、夹爪、容器和桌面的实物质量/惯量与接触参数尚未完成 G0 标定；
- 抓取使用有记录的 fixed-constraint proxy；
- 容器开闭使用有界关节电机 proxy；
- robot--scene collision 与 self-collision 当前未开启；
- 移动容器--物体碰撞在 G0 前禁用；
- 尚未完成 constraint-free grasp、真实容器按钮机构和实物 mirror rollout；
- 最终视觉资产、背景和非执行腕部遮挡仍需改进。

因此 `canonical=false` 会一直保留。必须完成 G0 参数辨识、无约束抓取验证、碰撞启用、真实镜像场景和独立 holdout 后，才能生成并发布完整规模数据。

## 11. 根文件校验值

```text
audit.json          111d2e3d61a39adeb7082d9e3ac4357dddb46704045734fca939bf704ca1f087
manifest.jsonl      08288301f1f400c2d11ae3673261436e94f5e74384c4bebea5ad9fb63394939f
population.jsonl    a679f20f7f3376f6468f8013c7f6221602ecbcb6f899eb23d60178621a4e8dff
task_catalog.json   070469da9fc5ac43c8b649b21f489157f0f601bb1764069e93a099e12ed41723
asset_manifest.json 4033ed0ace4232451ec60888c112293702abbb642cb84afe61942d8006671409
protocol.json       cdfc6bf5c182fea496f44db5b11c7ae4afe60fcc0bdd7dc78a250a08c3feed2f
COMPLETE            ec97bd9b513d90c4bbfc8923384d001699cad1f7a3865422ac4c40fdc4a10ca0
```

数据目录总大小约 2.9 GiB；检测到 135 个 `metadata.json`，没有残留 `failure*.json` 或临时文件。

