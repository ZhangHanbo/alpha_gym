# 代码质量与实验公平性专项审计（2026-10-07）

审计对象：`fix/freeze-audit-20261007`，HEAD `a5bdfe0e7729cb6ea2bf3cd5f9852a5e3340b967`，
功能代码 `ce31c0d9c746b5adc714ab43723f35d9e6166b4e`。对照修复前 `fbce8aa7`。
本轮只审阅代码、运行反例并写报告；没有修改被审计的控制器、数据集或成功门槛。
源码位置以下均以该快照为准。本地探针与结果：`artifacts/fairness_audit_20261007/`。

## 结论与对上一轮结果的限定

**存在影响实验公平性、结果解释和代码可靠性的问题，当前不应冻结为可信研究基准。**
问题包括：测试集参与控制器调优、训练加载器不隔离 split、动作标签与实际控制不一致、
专家不遵守步数预算、成功谓词可误判，以及碰撞统计的豁免边界没有与“无穿透”说法区分。

这不是对人为造假的判断。本次检查没有发现正式物理执行路径按 `test_id_02` 等具体测试 ID
硬编码成功，也没有发现通过把目标物块直接写入目标位置来实现专家成功的路径。
但“真实物理运行”“没有改最终阈值”和“240 项测试通过”，都不足以证明实验公平。

上一轮的 **258/258 应解释为已用于调优的固定用例上、特权专家的工程回归通过率**，
不能用作独立测试集的泛化成绩、视觉语言策略成绩或原动作的可执行性证明。
上一轮我围绕已知测试失败继续修改恢复逻辑，并使用同一集合复测，却没有足够明确地标注
这个研究评测边界；这是本次需要纠正的结论范围。此前物理执行与回归日志本身仍保留，未撤销或改写。

## 发现清单

P1 表示会影响研究结论或关键行为、应在研究版本冻结前解决；P2 表示应处理的维护性或协议风险。

| 编号 | 级别 | 发现 | 证据类型 |
|---|---|---|---|
| A01 | P1 | 固定 test 用例参与调优；验收绕过视觉与语言理解 | 提交差异、历史运行记录、实际调用链 |
| A02 | P1 | composition loader 无 split 隔离 | 两行合成分片反例复现 |
| A03 | P1 | joint-servo 的运动结果被标为 executed/requested action；专家额外控制夹爪力 | 源码、现有 v7 真实轨迹检查 |
| A04 | P1 | 专家忽略 truncated，超预算仍可成功 | 真实 PyBullet：预算 1 步，执行 616 步并成功 |
| A05 | P1 | 成功判定缺高度下界、释放与稳定时间条件 | 合成状态反例：z=-1 m 仍成功 |
| A06 | P1 | 接触豁免允许深穿透；安全统计不能支撑全局“无穿透” | 源码、真实接触距离与过滤指标对照 |
| A07 | P2 | IK 异常可破坏调用者的物理状态 | 异常注入：关节速度 0.3 rad/s 被清零 |
| A08 | P2 | 专家恢复和容差规则过度集中，日志理由与实际条件不完全一致 | 源码、模块规模、修改差异 |

### A01：调优集与测试集混用，且 oracle 验收不测试感知与语言

定位：

- `tests/e2e/test_causal_dual_franka_closed_loop.py:57`：把 `test_id_02`、`test_semantic_00` 等作为修复回归用例。
- `docs/FREEZE_FIXES_ACCEPTANCE_20261007.md`：明确记录中间 250/258、255/258、256/258，修复后再跑同一集合。
- `alpha_gym/benchmarks/causal_dual_franka/expert.py:815`：增加第四次抓取与停靠重抓；`:1224` 后的释放恢复等也经过这些失败用例调试。
- `alpha_gym/benchmarks/causal_dual_franka_composition/rollout.py:851`：从场景真值与 `ProgramSpec` 直接选择物体；`:863` 构造完整 `MoveBlockTask`；`:895` 把该对象交给专家。
- `artifacts/freeze_fixes_20261007/harness/composition_verified.py:28`：传入 `plan.program`，没有把原始 `plan.task_name_en` 交给语言理解策略。

**影响：** 这些测试用例已经成为开发反馈。继续命名为 test 不会恢复其独立性。
此外，视觉域改变时专家仍读取真值而非图像；改写指令的字符串没有经过策略理解。
`test_visual`、`test_paraphrase` 的通过不能说明视觉 OOD 或语言改写鲁棒性。
历史 split 汇总中 test_id、test_paraphrase、test_visual 都为 121,437 控制步；这是与调用链相符的观测，
不是仅凭相同数字推断作弊。

**修复要求：** 当前集合保留为 development/regression；先固定协议与控制器，再建立未参与调试的评测集合。
若声称组合/语义 OOD，还需保留未用于设计的组合或任务族，不能只换随机 seed。
分别输出“oracle 物理可执行性”和“只接收规定观测的策略评测”，后者实际接入图像、原始语言与自主执行循环。
回归用例可以继续保留，不能因暴露问题而删除。

### A02：训练加载器会包含测试样本

定位：`alpha_gym/benchmarks/causal_dual_franka_composition/loader.py:21`、`:28`、`:63`。
构造函数只有 `root`，遍历全部 shard/row group；没有 `split` 或 episode allowlist。
`__getitem__` 也不返回 split，普通使用者难以在加载后可靠筛选。
`samples.py:37` 的 Parquet 明明保存了 split，但加载器没有使用它。

**复现：** 用一个有效样本的结构构造两行独立夹具，split 分别为 train 和 test_semantic；
`DualFrankaSampleDataset(root)` 返回两行，且返回值中没有 split。
这项试验没有训练模型；因此结论是“直接用于训练会泄漏”的接口缺陷，**不是声称已经训练的某个模型使用过测试集**。
当前仓库中检出的直接调用主要是 `validate._loader_audit`，它遍历全量数据做格式审计本身合理。

**修复要求：** 训练构造入口必须显式选择 split 或冻结的 episode allowlist；全量审计必须显式使用 audit/all 模式。
检查 train/validation/test 的 episode 身份集合及内容 hash 交集，训练统计量只从 train 计算。
元数据可保留 split 供审计，但不可当作模型输入。增加混合分片、跨 row group 的隔离测试。

### A03：动作标签并非实际执行的同一种命令，专家还有策略不具备的控制权限

定位：

- `rollout.py:181`–`:208`：joint-servo 步骤使用下一状态减上一状态的末端位姿差、下一状态的夹爪实测宽度，覆盖 requested/executed action。
- `samples.py:114`：action chunk 直接取上述 `executed_action`；`loader.py:73` 将其作为训练 target。
- `expert.py:399`：专家可调用 `step_joint_targets`，绕过每个 Cartesian 步骤重新求 IK 的路径。
- `expert.py:637`、`:763`、`:1427` 等：专家直接设置夹爪力倍率；14D Cartesian 动作没有此维度。
- `rollout.py:235`：v7 新增 motor 审计字段，但没有改变原 action chunk 的生成方式。

**数据证据：** 上轮生成的 v7 smoke 轨迹有 3,174 个动作，其中 **830 个（26.15%）**属于 joint-servo。
这些步的 requested/executed 数组相同；记录的每指力限制在该轨迹中为 **1.6–20 N**，
控制器其他路线还允许 2 倍默认力，即 40 N。

**影响：** 已实现的位姿变化不等价于驱动它的电机目标。重新执行这组 Cartesian 数组仍会经过 IK、
限速、安全缩放、伺服误差与接触，不能保证原冗余姿态或动力学过程。
同一字段混合“发出的命令”和“测得的状态差”，使训练标签与部署执行器的契约不一致。
新增 motor 字段修复的是可追溯性，**没有完成训练动作语义修复**。
此前 Isaac 原动作回放失败也不能全部归因于两个物理引擎不同；源动作本身不完整指定专家控制。
这不是因为监督学习标签来自未来就构成信息泄漏，而是字段所宣称的执行语义不成立。

**修复要求：** 选择并版本化一种明确动作契约；专家和策略使用相同执行接口与底层控制配置。
若保留 joint-space 专家，真实 motor command 与 realized motion 必须分开保存和命名；
不能继续把 realized delta 宣称为无损等效执行动作。先做同引擎、同初始状态、同控制器的动作回放一致性验证，
再做跨引擎验证。旧数据不静默重写，按 recipe 标注可用用途与限制。

### A04：专家的步数预算未执行

定位：`env.py:207` 设置 `truncated`；`expert.py:362`–`:407` 的控制循环只处理 supervisor 结果；
`:2170` 最终成功没有检查预算。`_hold_width` 等路径也没有统一终止处理。
通用 `alpha_gym/benchmarks/evaluation/runner.py:384`、`:413` 则按 horizon 并在 truncated 时停止。

**真实物理反例：** seed=4，同侧搬运最大方块，`DualFrankaConfig(max_control_steps=1)`：

```json
{"expert_success": true, "control_steps": 616,
 "truncated_steps": 616, "first_truncated_step": 1, "failure_code": null}
```

**影响：** 给专家和策略同样的预算参数，执行约束仍可能不同；恢复动作的成本没有被一致限制。
这不等于证明上一轮 258 项靠超预算通过：已查最终记录，最大为 **10,738 步**，均未超过其 composition 配置的 20,000 步。
该反例证明的是接口漏洞，不能反推未发生的历史超时。

**修复要求：** 在共享执行边界执行 episode 预算，专家统一处理截断；重试、停靠、恢复、回 home 都计入预算。
组合任务的子目标成功与整条程序终止要区分，不能简单遇到任意子目标 `terminated=True` 就终止整个程序。
增加“预算内失败/成功、恰好预算、超过预算拒绝执行”的测试，并使用同一评测驱动比较策略。

### A05：成功谓词可把桌面以下的物体判为成功

定位：`alpha_gym/benchmarks/causal_dual_franka/env.py:140`。
只检查 XY 误差、`z <= target_z + 0.025`、线速度不大于 0.08 m/s；没有高度下界。
也没有检查是否释放、是否由桌面支撑、角速度或持续稳定时间。
这些条件直接决定 step 的 reward/terminated（`:238`）。

**合成反例：** task 目标 `[0.525, -0.24, 0.0216]`，注入静止物体位置 `[0.525, -0.24, -1.0]`，
调用生产 `_success()` 得到 **True**。该输入是专门构造的谓词夹具，未宣称真实 rollout 中发生过这样的姿态。

专家最终释放恢复可以减少它自己遇到这些状态的概率，却不能补全所有策略共同使用的 reward 契约。
composition 的 `dataset.validate_rollout:270` 还只独立复核 XY，不能作为完整物理终态的第二重防线。

**修复要求：** 根据任务几何检查物体在目标支撑面上的合法高度、释放/接触关系，以及明确的静止保持窗口；
在环境、专家、数据校验和后端评测中共享定义。对掉桌、夹爪悬持、运动中经过目标等负例进行验证。
具体阈值必须先按任务定义冻结，不能看失败轨迹后逐一放宽。

### A06：碰撞豁免与安全参数需要成为可审计的实验条件

定位：`alpha_gym/simulations/pybullet/supervisor.py:139`–`:157`。
目标物允许接触时：

- finger link 的接触直接被豁免，没有按穿透深度设上限；
- `panda_hand` 到目标物的 signed distance 在 **-0.021 m** 以上也被豁免；
- `minimum_forbidden_distance_m` 只统计过滤后的 findings（`env.py:208`），不是全局最深穿透。

真实 616 步探针中，finger/目标接触最小 signed distance 为 **-1.592 mm**，
同时 `minimum_forbidden_distance_m=0`。这说明两个指标含义确实不同。
接触求解产生小量重叠并不自动构成错误；本轮也没有实测出 21 mm 掌部穿透。
问题是当前代码允许的范围及统计口径，无法支持笼统的“所有实际穿透均禁止”表述。
控制后检查发生在控制步边界，预测性的关节插值检查也不等于逐物理子步记录实际接触。

配置还存在必须显式区分的实验条件：

| 配置 | 普通 runtime | composition |
|---|---:|---:|
| 预测安全裕量 | 6 mm | 0.001 mm（1 µm） |
| 交接裕量 | 0.25 mm | 0.0005 mm（0.5 µm） |
| 控制步预算 | 1,600 | 20,000 |
| 默认/任务 XY 容差 | 45 mm | 100 mm |

来源：`config.py:55`、`:59`、`:80`，`rollout.py:35`，`programs.py:27`，composition `scene.py:231`。
这些差异与接触豁免均在修复前已存在，**不能指称上一轮偷偷降低它们换取通过**。
不同任务可以定义不同参数，但比较方法或后端时必须按同一任务协议锁定，不能混合为同一个成功率。

**修复要求：** 将允许接触与禁止接触分别报告；保留未过滤的深度、持续时间、力及异常穿透统计。
为 finger/palm 容许范围提供与网格和物理精度相符的依据，改为显式配置并验证负例。
配置与成功条件写入每次评测结果并校验一致性。

### A07：IK 失败路径会留下被改动的关节状态

定位：`alpha_gym/simulations/pybullet/franka.py:276`、`:284`、`:343`。
多起点 IK 与 FK 检查临时 `resetJointState`，正常返回前恢复，但恢复没有置于 `finally`。

**异常注入证据：** 将七个关节速度设置为 0.3 rad/s，然后令 `calculateInverseKinematics` 抛错；
异常抛出后七个速度均为 0，最大变化 **0.3 rad/s**。该实验故意注入故障，不是声称引擎正常运行必然抛错。

**修复要求：** 临时状态操作采用可靠的 `try/finally` 或隔离的运动学模型；
检查位置、速度与相关缓存的正常/异常恢复。正常路径的临时 FK 设置本身不等于用瞬移完成任务。

### A08：恢复逻辑的集中与过宽中间容差增加维护和过拟合风险

`expert.py` 已达 **2,223 行**，混合物体选择、路径、抓取、交接、释放恢复、力控制、失败分类和结果判定。
composition `dataset.py` 945 行、`rollout.py` 974 行，数据契约与控制实现存在较多交叉访问。

具体例子：`expert.py:473` 的 fallback 只检查位姿误差，却把日志写作 `contact-limited pose reached`，
没有验证确实由接触导致停止；`:1355` 的中间 escape 允许 **200 mm** 位置残差，dock 还允许 80 mm fallback。
`:1398` 新增的停靠超时恢复以侧向位置及高度接受另一种终态，日志称 collision-free，但该分支没有独立查询当前碰撞。

这些是中间 waypoint 的放行条件，**不是直接把最终成功容差放宽到 200 mm**。
备用 IK、同步限速、实际接触驱动的重抓和脱钩可以是合理控制；问题在于缺少独立参数契约、
清晰的状态机不变量和未见样本上的验证，容易随单个失败案例不断堆叠例外。

**修复要求：** 先修正确性，再按轨迹执行、抓取、释放、任务评测拆分职责；
集中命名配置与预算，日志只描述已检查的事实。保留恢复机制消融和未见场景验证，
避免继续给具体用例追加隐式特权。不要用机械拆文件代替契约修复。

## 容易混淆但不应直接指控为 hacking 的部分

1. **成功演示筛选：** `plans.py:20` 默认最多 16 次 generation attempt；`dataset.py:396` 固定场景、改变 corrective seed，保留 rejected_attempts。
   这可以用于收集成功演示，但会改变扰动的采样分布，不能把留下的全成功数据当作无条件成功率。
   上一轮 258 首试 harness 使用 attempt=0，没有调用这套外层筛选，因此不能据此指称它挑选了成功 seed。
2. **状态回放渲染：** `composition/render.py:41` 的状态写回明确用于离线图像重建；Isaac 的 ReplayRenderer 与 PhysxScene 已分开。
   PhysxScene 当前检查到的关节/物块状态赋值在初始化，执行循环使用 drive target 和 `world.step`。
   状态回放视频不能作动作物理验收，但渲染入口本身不是作弊实现。
3. **oracle teacher：** 演示生成使用真值任务和接触信息可以合理；应标为特权专家。
   不应将它与视觉策略在不同观测、不同控制权限下的成功率当作公平对比。
   loader 的 history 也来自 teacher 标注；后续自主评测需明确 history 如何产生，不能默认免费提供真实分段完成信息。
4. **哈希与失败保存：** 当前生成器的 run_config 包含实现及配置 hash，且失败记录留存；
   不能只看到 checkpoint 缓存就断言存在跨代码版本静默复用。
   一次性 composition 验收 harness 的续跑检查较弱，仅核 episode/status；将来正式验收需绑定源码与配置 hash。
5. **基础 BC：** `baselines/train_bc.py` 按 episode 分训练/验证集，且归一化使用训练数据；
   本轮没有把 composition loader 的隔离缺陷误扩展为所有训练入口都泄漏。

## 代码规范与检查范围

本轮重新运行 Ruff lint、Ruff format；分别通过、201 个文件格式一致。
现有 `mypy alpha_gym` 检查通过（90 个源码文件），结果见同目录日志。配置启用 E/W/F/I/UP 等规则和 `check_untyped_defs`，
不是 strict 类型检查，也未覆盖复杂度、物理不变量、动作语义与实验隔离。
排除生成的 Protobuf 与第三方源码有合理性；format/lint 通过不能补偿本报告的行为反例。
本轮没有新增 ROS、LeRobot、通信恢复等范围外功能，也没有把测试通过数当作公平性证据。

重点覆盖了专家、环境、监督器、IK、composition 生成/校验/加载、通用评测、基础 BC、
Isaac 物理/回放分离及 CI 配置，并对照上轮提交与原始结果。
这是有针对性的源码与行为审计，不是对所有引擎内部或所有潜在缺陷的形式证明；
本轮未重跑 Windows GPU 验收，也未重新训练模型。

## 本轮复现结果

| 检查 | 结果 | 解释 |
|---|---|---|
| 真实物理预算反例 | 1 步预算，616 步，success=True | 确认 A04 |
| 成功谓词合成反例 | 目标正下方 z=-1 m，success=True | 确认 A05；不是历史实际轨迹 |
| IK 异常注入 | 7 关节速度从 0.3 变 0 rad/s | 确认 A07 |
| loader 混合 split 夹具 | train 与 test_semantic 均返回 | 确认 A02；未训练模型 |
| 现有 v7 动作检查 | 830/3174 joint-servo；每指力 1.6–20 N | 支持 A03；不是新全量数据统计 |
| 真实接触统计 | 指尖最深 -1.592 mm，过滤后指标 0 | 支持 A06 的统计范围区别 |
| 258 旧结果预算核对 | 最大 10,738；超过 20,000 的 0 条 | 不夸大 A04 对既有结果的影响 |

探针入口与完整数值在本地：

```bash
.venv/bin/python artifacts/fairness_audit_20261007/probe.py
# 输出：artifacts/fairness_audit_20261007/probe_results.json
```

预算反例的核心可独立运行：

```python
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka.acceptance_video import _direct_instruction
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.simulations.pybullet.config import DualFrankaConfig

scene = make_scene_spec(4)
with CausalDualFrankaEnv(scene=scene, config=DualFrankaConfig(max_control_steps=1)) as env:
    env.reset()
    result = ClosedLoopDualFrankaExpert(env).run(_direct_instruction(scene, 0, 2))
    print(result.success, result.control_steps)  # 本轮输出 True 616
```

## 冻结前的处理顺序

1. 修复动作契约、终止预算、成功谓词、split 隔离和异常恢复；用本报告反例验证修复，保留历史失败证据。
2. 单独定义 oracle 生成协议和 policy 评测协议；锁定观测、控制权限、预算、成功/碰撞条件、失败计数和版本 hash。
3. 现有集合继续用于回归；用冻结之后的新评测集合做一次未参与调优的最终评测，并报告所有失败。
4. 在协议相同的前提下验证 PyBullet/Isaac 的动作执行；SAPIEN 任务适配尚未实现的事实保持显式，不用引擎演示充数。
5. 完成这些后再作研究版本冻结判断。若先保存工程检查点，应明确它是 development snapshot，不声称已完成公平基准验收。
