# 公平性缺陷修复与复测（2026-10-07）

修复基线：`a5bdfe0e7729cb6ea2bf3cd5f9852a5e3340b967`，分支 `fix/freeze-audit-20261007`。
对应原审计：`docs/CODE_FAIRNESS_AUDIT_20261007.md` 的 A01–A08。
本轮目标是关闭错误的控制、数据及判定路径；严格条件下专家仍然失败的运行必须保留。
本报告不将旧的 258/258 恢复为独立研究成绩。

## 结论

公共位置／速度控制器、训练标签、数据隔离、预算、成功与接触判定、IK 状态恢复已完成修改。
回归仍暴露专家策略的物理失败，不能声明“全量任务已通过”，也不能冻结为可直接发布的研究 benchmark。
未降低碰撞／成功阈值、未删除旧失败断言、未为失败用例追加跳过或直接成功分支。

最终测试、冻结物理评测和 wheel 验证结果见后文；旧数据、旧运行证据及本轮中间失败记录原样保留。
新数据格式需要重新生成，现有 Isaac 14D 回放不能冒充支持新的 18D 控制协议。

## A01–A08 处理

| 原问题 | 修改与验证 | 剩余边界 |
|---|---|---|
| A01 测试参与调优、oracle 与感知评测混淆 | 历史 test 明确标为开发回归；新增只给策略图像、proprio 和原始指令的入口；冻结源码、引擎、模型、配置、场景、方向及每例一次尝试；保存全部失败和异常 | 历史污染不可逆；新 seed 只能评价 oracle 物理鲁棒性。本轮没有新的视觉语言模型，也没有声称组合／语言 OOD 验收 |
| A02 split 与统计泄漏 | loader 必选 split，全量须 audit_all；混合 row group 逐行过滤；检查 episode、初始状态和轨迹指纹交集；不同根目录 assert_disjoint；仅 train 拟合归一化 | 输入数据仍须可信且保留来源指纹；不同数据根由训练入口调用交集检查；旧 test 不能再当独立 holdout |
| A03 控制与标签不一致 | 位置和速度使用公共 JointTarget／ActionCommand；真实 POSITION_CONTROL 与 VELOCITY_CONTROL；显式夹爪宽度和力上限；记录实际 18D 电机命令，realized motion 单独保存 | float64 原始命令用于精确回放，float32 训练 chunk 是有损表示；旧标签不能靠重命名修复 |
| A04 预算失效 | 环境执行入口检查预算和安全终止，专家所有恢复与夹爪动作计步；终止后拒绝继续推进；组合任务区分子目标成功与整条程序预算 | 达到预算时允许该最后一步成功且同时 truncated；没有在成功之后赠送回 home 步数 |
| A05 成功判定漏洞 | 在线和离线共享几何高度、支撑接触、释放、线／角速度及 5 个连续控制步稳定判定；地下、悬持、经过目标、重复查询均不能通过 | 参数属于固定任务协议；当前桌面方块谓词不能直接用于堆叠等新任务 |
| A06 深穿透豁免和统计遗漏 | 删除掌部 21 mm 豁免；目标指尖设显式 2 mm 求解器容差，其他机器人接触 10 μm；逐物理子步保留未过滤深度、允许接触、违规与力；实际违规锁存失败 | “无违规”不等于几何绝对零穿透；支撑及基座安装接触分类保留，不可省略原始指标 |
| A07 IK 异常破坏状态 | 临时 IK／FK 修改使用 finally 恢复 q 与 dq；注入异常并检查 0.3 rad/s 速度没有丢失 | 临时运动学预测仍使用同一 Bullet 世界，但必须完整恢复；不能作为执行时瞬移 |
| A08 巨型专家、宽松恢复和误导日志 | 拆出 motion、release、handover、manipulation；共享执行器与预算；接触路点 fallback 统一上限 20 mm，要求当前手部／目标接触和姿态达标；移除 80–200 mm 参数；dock 备用分支显式检查碰撞 | 专家仍是具有先验的脚本策略，路径与阶段参数尚多；拆包不代表已证明泛化，不能把路径恢复当作免费环境能力 |

另补充：抓取 STABLE 计数改为真实物理 tick，重复查询不增长；跨未观测时间段重新计数。
位置目标可明确限幅并记录 `JOINT_LIMIT_CLIPPED`，处理求解器微量超限；速度控制不会因测得超限而强迫超速恢复。
这些均经过针对性测试，不通过修改物体状态来通过。

## 控制和数据边界

新位置／速度契约每臂为 `q[7] 或 dq[7] + width_m + force_limit_n`，双臂 left/right 共 18 维。
夹爪为宽度伺服，力是每指最大作用力，不是期望测得接触力。
公共模式共用限速、关节范围、夹爪速度、安全监督及记录路径。专家改力也必须包含在公开动作中。
Cartesian 输入继续兼容，但被解析后的实际关节命令才是新训练标签；不能再用运动后的位姿差冒充下发指令。

新格式 `causal_pybullet_dual_franka_composition_v2.0_sharded`，recipe `franka_corrective_v8`；proprio 为 16 维。
chunk 不跨子任务／阶段／控制模式。加载位置与速度混合数据必须显式指定 action_contract；默认无专家 history。
归一化只从 train 计算，常量维度 std=0、scale=1 并显式标记，避免用验证数据或伪造标准差。

控制器使用方法、迁移和评测命令见 `docs/CONTROL_AND_EVALUATION_CONTRACT.md`。
新逻辑均在可导入包中；一次性 artifacts 仅保存调试和证据，不承载生产控制器。

## 最终复测

| 检查 | 最终结果 |
|---|---|
| 全部 pytest（真实 Bullet＋协议／数据／替身测试） | **277 通过、6 失败、0 跳过**；283 项，254.73 秒，退出码 1 |
| 分组 | unit 195/195、integration 26/26、remote 45/45、regression 3/3、third_party 1/1；E2E 7/13 |
| Ruff lint / format | 通过；219 个 Python 文件格式符合现有规则 |
| mypy | 通过；100 个主包源文件，按现有配置检查，不声称 strict 全类型覆盖 |
| wheel 构建与独立安装 | 通过；干净 Python 3.11 环境中安装最终 wheel，Franka/Flexiv 两注册任务 reset、step、horizon、restore、RGB 通过 |
| 最终固定协议真实物理评测 | **3/6 成功**；1 TIME_LIMIT、2 SAFETY_REJECT；每例 1 次，无外层重试 |

针对性测试覆盖真实位置／速度伺服及电机标签、同引擎动作回放到 1e-9 精度、独立进程 TCP 一致性、预算 1 步时专家只执行 1 步、恰好预算成功、执行后终止拒绝、IK 故障状态恢复、瞬时子步碰撞锁存、地下／未释放终态、混合分片与跨根目录泄漏、train-only 统计及协议篡改拒绝。
合成反例用于验证判定和故障路径，不作为真实任务成功视频或 Isaac 物理验收。

仍失败的 6 项旧物理回归没有删除、跳过或降低断言：

| 测试 | 实际失败 |
|---|---|
| 空中交接 left_to_right | 221 步 SAFETY_VIOLATION |
| 空中交接 right_to_left | 236 步 SAFETY_VIOLATION |
| 中央源区最大物块 rank=2 | 1,131 步 TRACKING_TIMEOUT；末端位置仍偏离目标 |
| composition test_id_02 | segment 1 SAFETY_REJECT；右指尖／block_5 预测距离 -2.04 mm，超过声明的 2 mm 容差 |
| composition train_pair_04 | segment 2 TRACKING_TIMEOUT；位置到位但姿态误差 1.1454 rad，未据此放行 |
| composition test_semantic_00 | segment 0 TRACKING_TIMEOUT；位置误差 87.5 mm、姿态误差 0.1622 rad |

最终固定协议明细：

| seed | 方向 | 结果 | 控制步 |
|---|---|---|---:|
| 7502101 | left_to_right | 成功 | 1572 |
| 7502101 | right_to_left | TIME_LIMIT | 1600 |
| 7502102 | left_to_right | SAFETY_REJECT | 1333 |
| 7502102 | right_to_left | 成功 | 1502 |
| 7502103 | left_to_right | SAFETY_REJECT | 1594 |
| 7502103 | right_to_left | 成功 | 1577 |

最终主包源码 SHA-256：`bbf34e7620a4a813b10baafa1d504ce224ac0a802cd133f3f9d6d54d2d83bb84`。
协议 SHA-256：`989efb7c1bfe937233a5c832efa6732cee9dde347ec19ffbc4e79900881fbd0b`。


## 物理评测解释

最终评测先冻结源码哈希、Bullet/NumPy 版本、Panda URDF 哈希、全部物理配置和 seed，随后每例执行一次。
每个 seed 同时包含两个搬运方向；没有只发布成功 seed，也没有改阈值后用同一集合宣称未见成绩。

本轮先后有不同源码版本的物理检查，结果全部保留，不能混在同一个分母里：

| 记录 | 结果 | 解释 |
|---|---|---|
| fresh_seed_evaluation.json | 2/6 | 中间版本；3 TIME_LIMIT、1 SAFETY_REJECT |
| fresh_seed_final.json | 3/6 | 中间版本；2 TIME_LIMIT、1 SAFETY_VIOLATION。文件名中的 final 不代表最终交付源码 |
| fresh_seed_release_candidate.json | 0/6 | 限幅修改后的候选版本；3 TIME_LIMIT、3 SAFETY_REJECT；之后收紧了 fallback 接触对象检查 |
| fresh_seed_verified.json | 3/6 | 最终源码，一次完整固定协议运行 |

中间版本运行期间继续进行了独立静态复核，因此仅最后一组用于当前源码验收。所有用过的 seed 后续若用于调参，均应作为开发样本。
这里的一次尝试是一次完整 episode；episode 内允许的反馈恢复照常扣除统一步数预算，失败不会启动新的评测 attempt。

## 兼容性和未完成项

1. 原 258 个组合用例依然是开发回归；本轮没有重跑并宣称 258/258。现有严格 E2E 失败断言保留。
2. 新 v2 全量成功训练数据尚未重新生成，旧 v7 数据没有静默转换或改写。旧数据只可按其原有语义用于审计、状态重建等明确用途。
3. 新位置／速度契约已在 PyBullet 本地和独立进程 TCP 验证。Isaac legacy 动作回放增加明确的 18D 拒绝检查；本轮没有验收 Isaac 新控制契约。旧 Isaac 物理迁移成功率不因本轮修改而自动改善。
4. SAPIEN 任务适配器没有在本次公平性修复中新增。不能宣称三引擎已在新契约下等价。
5. 策略入口只隔离其收到的数据；可信 Python 回调不是安全沙箱。恶意策略仍需进程／权限隔离，当前不作此声明。
6. 缺陷契约修复与专家策略在更严格条件下的成功率是两项验收。本轮保留物理失败，不以放宽判据换取绿色测试。

## 复现和证据

```bash
.venv/bin/ruff check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/ruff format --check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/mypy alpha_gym
.venv/bin/pytest -q tests --junitxml=artifacts/recheck.xml
```

最终记录在 `artifacts/fairness_fixes_20261007/`：`pytest_verified.log/xml`、`frozen_protocol_verified.json`、
`fresh_seed_verified.json/log`、`ruff_verified.log`、`format_verified.log`、`mypy_verified.log`、`build_verified.log`、`wheel_smoke_verified.log`。
失败 pytest 的非零退出码必须原样处理，不能把“跑完”当“通过”。协议已有结果禁止覆盖；重复物理检查请使用新的记录位置，并标为回归而非新 holdout。

当前工作在修复分支保存，不打冻结标签、不推送未经通过的研究发布版本。
