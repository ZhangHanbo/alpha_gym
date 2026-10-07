# 修复与重新验收报告：2026-10-07

本报告对应代码分支 `fix/freeze-audit-20261007`，功能提交 `ce31c0d9c746b5adc714ab43723f35d9e6166b4e`。
基线为 `fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d` 加原审计时未提交的通信/Isaac代码。
本轮已提交格式化、工程修复及物理控制修复；未打版本标签、未推送。
历史审计与失败现场保持不变，修复证据位于 `artifacts/freeze_fixes_20261007/`。

## 1. 本轮结果与冻结判断

PyBullet 组合任务 **258/258**、可视物理场景 **10/10**、完整工程检查 **10/10**、
桌面接力 **200/200**、Flexiv T08 **8/8**。组合任务每个定义仅采用原审计的一个固定 seed，
首试统计，不通过重选 seed、更改碰撞/成功门槛或删去失败轨迹提高通过率。
内部专家允许在同一次物理 episode 内根据接触反馈重试抓取；这与重新生成成功种子不同。
组合定义失败清单：`[]`。本次通过轨迹合计1,303,206控制步、15,638,472动作物理子步。
逐项见[任务状态表](https://sii-czxy.feishu.cn/file/KVfjb1vEgoz5awx8sNNcNmdlnAg)；
逐文件见[保留与归档清单](https://sii-czxy.feishu.cn/file/Z8xebIGBUoQp3fxRSemcgL9MnLg)。

**工程修复不等于三引擎任务等价已经完成。** Isaac 原训练 Cartesian 动作迁移仍为 **1/3** 放置成功；
独立关节参考诊断为 **2/3**。SAPIEN 真实物理/渲染通过，但没有本仓库任务适配器。
因此不能宣布“原审计所有任务问题已解决”或冻结为“三后端全任务成功”的版本。
这两个边界仍明确保留在当前支持矩阵，未用文档改名替代实现或成功率。

## 2. 原审计 F01–F10 的逐项处置

| 编号 | 修复/处置 | 本轮证据与状态 |
|---|---|---|
| F01 干净CI缺SciPy | dev声明SciPy及独立Isaac软件层包；uv.lock更新；真实引擎仍隔离 | Python3.10/3.11 fresh checkout测试通过；已修复 |
| F02 PyBullet物理失败 | 抓取姿态按实际垂直提起评估；检查备用IK分支；空中交接稳定双指接触后释放；空臂先退出共享区；抓取失稳后物理重观测及最多一次停靠重抓；提起关节同步；检测释放卡滞后支撑、对齐并下移张开夹爪脱离上沿 | 258/258、10/10、10/10；保持原门槛；详见逐任务CSV |
| F02 Isaac动作迁移 | 保留原Cartesian输入；额外隔离关节参考模式诊断IK/动力学误差，执行日志明确区分 | 原模式1/3、诊断2/3；跨引擎闭环迁移仍未完成，未宣称修好 |
| F03 后端支持范围误解 | README/SETUP及SIMULATION_SUPPORT准确区分注册任务、独立集成和引擎探针 | 声明已纠正；Isaac/SAPIEN注册任务适配未实现，不支持请求仍明确报错 |
| F04 源码与第三方可复现性 | 通信、集成、协议、测试、launcher纳入提交；锁定PDDLStream/Downward修订；包内幂等验证及应用已登记补丁 | fresh checkout递归submodule测试；独立fresh planner checkout重新编译并通过T08 |
| F05 异常退出泄漏 | backend/driver作用域管理；start/stop抛错也关闭后端；保留原异常，记录次级清理错误 | 新增7项故障路径回归通过 |
| F06 失败报告丢失 | 各章结果原子落盘；失败继续记录后续章；先保存报告再编码；最终非零退出码 | 新增2项失败/编码路径回归通过 |
| F07 功能与录制脚本耦合 | 新建独立alpha-gym-isaac；TabletopScene共享场景/相机，PhysxScene和ReplayRenderer分别实现物理/状态回放；CLI负责参数和调度 | 原生Windows安装包执行；PhysxScene不再继承录制器；真实视频及SDK回归通过 |
| F08 环境bootstrap/打包 | 独立SDK+Isaac wheel；Windows安装入口显式BasePython、隔离venv、constraints、pip check、preflight；模块以python -I运行 | 三种wheel隔离smoke通过；Windows既有引擎环境非editable安装通过；未做全新机器引擎重装验证 |
| F09 格式与质量门槛 | 56个原有Python模块单独格式化且AST不变；CI新增format gate；功能变更单独提交 | Ruff lint/format通过；mypy现有覆盖通过；不宣称严格类型全覆盖 |
| F10 pickle输入边界 | 默认NPZ数值数组+JSON，allow_pickle=False；torch weights_only=True；显式--trust-pickle离线迁移到新目的地 | 数值往返、对象输入拒绝及可信旧格式迁移测试通过；普通加载链不再启用pickle |

新生成记录使用`franka_corrective_v7`区分本轮控制修复，并保存每个控制步的实际关节电机终点目标、夹爪宽度终点目标和每指力限制（12子步从上一测量状态线性插值）；新增记录一致性测试通过。它们是回放/审计字段，不进入策略观测，也不保证跨引擎接触等价。历史v6数组不改写，旧版corrective记录
仍执行覆盖及偏差校验。composition保持原有1微米预测裕量、交接0.5微米；旧注释误写3毫米已纠正，
本轮没有降低这两个数值，也不能把它们当作默认runtime的更大安全裕量。

控制修复全部经当前安全监督器执行。未通过附着约束、写回物块位置、删碰撞体或回放状态伪造抓取。
原始训练数据目录未改写，Isaac源轨迹SHA仍为
`f7aba035341315280454296194a63b2d1e1a5392878d6fa6b03a70fe59b56c50`。

## 3. 测试环境与证据

| 检查 | 结果 | 证据 |
|---|---|---|
| 开发环境完整CPU回归 | 240 passed in 816.08s (0:13:36) | logs/pytest_verified.log |
| fresh checkout / Python3.10 | 235 passed, 5 skipped in 772.85s (0:12:52) | logs/checkout310_verified.log |
| fresh checkout / Python3.11 | 235 passed, 5 skipped in 757.54s (0:12:37) | logs/checkout311_verified.log |
| 独立wheel安装与smoke | 12个安装/检查步骤全部返回0；base、SDK-only、独立Isaac导入隔离通过 | wheel_results.json、logs/wheel_*.log |
| PyBullet full profile | 10/10，含1000次reset、10万物理步soak、状态回放、碰撞拒绝、相机、工作空间、抓取和交接 | pybullet/full_verified/summary.json |
| 桌面接力 | 200/200，seed0–99双向 | pybullet/full_verified/handover_*.json |
| 组合定义 | 258/258，原seed/首试 | composition_verified/summary.json、逐任务JSON |
| T08 | 8/8物理动作、最终谓词通过 | pybullet/t08/e2e_report.json |
| 新v7分片生成/验证 | 1 episode、3174动作、3175状态；全部六层校验通过；三个motor字段均为T；allow-partial非整套数据验收 | logs/v7_data_validation.log、v7_motor_trace_shapes.json |
| Windows Isaac↔WSL | 正式launcher单Franka40步/480子步；双Franka160控制步/1920物理子步；动作、RGB-D、重置seed、空闲时钟及重复请求通过 | isaac/single/probe.json、isaac/dual/probe.json |
| SAPIEN3.0.3 | 原生CPU PhysX+Vulkan，161个不同画面，1920物理步，双方关节运动0.583rad，方块由0.4m落至0.04m | sapien_windows/result.json |

干净环境5项skip对应未安装的可选Torch训练依赖；开发环境有Torch，相关测试通过。
fresh checkout最初未初始化子模块导致一项资产测试失败，递归初始化后完整重跑通过；
CI配置已包含submodules: recursive，初次失败日志也保留。
WSL为Ubuntu20.04/glibc2.31；Isaac/SAPIEN图形执行在Windows原生环境，不声称WSL RTX支持。
Windows Isaac为5.1.0、Python3.11、CPU PhysX 240Hz、控制20Hz、RTX5090 D3D12渲染。

物理范围是本次固定seed和动作，不是所有随机seed的保证；普通CPU测试不代表Isaac/SAPIEN任务通过。
本轮完整组合重跑中间出现过250/258、255/258和256/258，最后释放检查和物理脱钩修复后重新从零跑258项；
中间试验及失败日志均保存，最终结果只取composition_verified。

## 4. Isaac差异诊断

两组都只在初始化写入状态一次，随后通过电机目标和PhysX推进；各3066控制步、36792物理子步、3067视频帧。

| 模式 | 目标来源 | 放置 | 末端平均误差左/右 | 判定 |
|---|---|---|---|---|
| cartesian-delta | 当前测量关节+原训练Cartesian动作 | 1/3 | 131.71 / 93.21mm | 原动作迁移仍失败；36次无效IK采用明确保持 |
| joint-reference | 原训练记录关节作为电机目标，夹爪仍为源动作 | 2/3 | 0.467 / 0.707mm | 关节轨迹跟踪显著接近，但第三次抓取仍掉落；不能代替原动作验收 |

第二组改变了控制输入，仅用于定位问题。改善说明IK/冗余分支和反馈累积是部分误差来源；
第三次掉落表明接触动力学差异也未解决。源轨迹还包含638个joint-servo步骤；其Cartesian标签由
实际前后位姿差构造，未保存原关节电机目标和逐步夹爪增力设置。因此旧Cartesian数组并不完整指定
原专家的执行控制，重新解IK不能保证同一冗余分支和接触过程。后续需要专门的跨引擎闭环控制/抓取适配及物理验收，
不能靠复位物块或重新标注视频把现有结果变成成功。

## 5. 文件结构与实际清理

```text
alpha_gym/
  simulations/          Runtime V2、PyBullet后端、状态/动作/安全控制
  benchmarks/           注册任务、专家、composition、Flexiv T08/规划
  remote/               SDK到Runtime V2映射与PyBullet provider
  baselines/            数据I/O、训练/评测、生成与显式旧格式迁移
  assets/ asset_pipeline/ scenes/  资产、处理和场景契约
packages/
  alpha-gym-remote/     独立5RPC SDK及protobuf
  alpha-gym-isaac/      独立场景、物理执行、录制、provider、探针
integrations/isaac/     兼容CLI与Windows安装/启动入口
examples/ tools/       用户示例和薄CLI
tests/ .github/        回归、物理e2e、隔离wheel、CI
docs/                  当前手册、能力矩阵、带日期历史证据
.legacy/diagnostics/    2个被替代的录制/合成动画脚本
.legacy/docs/          3个根目录历史计划/调研文件
third_party/           PDDLStream/Downward固定修订+登记补丁
surveys/ search_cache/  保留研究来源；已取消版本化可再生缓存
artifacts/             忽略的验收证据、视频、一次性诊断harness
```

本轮清单覆盖功能提交的 **788** 个Git跟踪普通文件（不含第三方checkout与本地.agents）；
逐文件大小、SHA256、类别、理由见FILE_RETENTION_AFTER_FIXES_20261007.csv。
类别：`{'KEEP_REVIEW': 20, 'KEEP': 333, 'ARCHIVED_HISTORY': 6, 'LEGACY_DOC_REVIEW': 25, 'RESEARCH_RETAINED': 404}`。本报告及新CSV属于随后文档提交，不计入该功能快照文件数。

实际归档5个旧文件，内容保持原样；另建.legacy/README索引。删除Git跟踪的25个数据库/WAL、
日志、PID、LaTeX中间件在本地原位保留，路径/哈希见untracked_cache_manifest.json。
未把运行时legacy_schema.py、兼容facade、URDF/mesh/纹理、许可证/provenance、PDDL、
protobuf生成文件或规划补丁移入.legacy；这些都有活跃依赖。
研究源文件和历史证据没有机械批量搬迁，避免破坏引用与数据溯源。
.agents为本地跨项目归档工具，现已忽略；.lark-project-files.json按项目约定继续跟踪。

顶层项目LICENSE仍未指定；本轮未代维护者选择或授予代码许可证，第三方许可证及provenance均保留。
这不妨碍本地修复与复验，但对外稳定发布前需要明确项目许可。

仍有维护压力：Franka expert等业务模块较大、现有mypy覆盖不是strict全覆盖；本轮按已实证缺陷修复，
不以大规模重新抽象冒充正确性提升。没有新增ROS、LeRobot、实时控制或并行环境协议。

## 6. 可复现命令

```bash
git checkout ce31c0d9c746b5adc714ab43723f35d9e6166b4e
git submodule update --init --recursive
uv sync --frozen --extra dev --extra data --extra video
.venv/bin/ruff check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/ruff format --check alpha_gym tests packages integrations tools examples .github/scripts
.venv/bin/mypy alpha_gym
.venv/bin/pytest -q -m 'not gpu'
.venv/bin/python -m tools.validate_dual_franka --profile full
# 本报告的258定义首试矩阵与并发full验收，用证据包内原始编排harness复现：
.venv/bin/python artifacts/freeze_fixes_20261007/harness/composition_verified.py
.venv/bin/python artifacts/freeze_fixes_20261007/harness/full_verified.py
```

harness现有输出目录会保留/续读记录；全新验收须选择新的输出目录，不要把旧结果误算成新运行。
T08需额外安装flexiv-rearrangement依赖并运行包内dependencies补丁/编译入口，参阅SETUP。
Windows安装入口与独立wheel部署命令同见SETUP；本轮没有修改BEHAVIOR环境。

## 7. 视频与交付

- [PyBullet新验收视频](https://sii-czxy.feishu.cn/file/W9mPbpsOOoyx7lxMdlQcTnCmn9b)：10个真实物理场景，1632帧，12fps，136.00秒；间隔取帧的概览，不是全控制步原速视频。
- [Isaac原Cartesian动作复验](https://sii-czxy.feishu.cn/file/Eyo0bHl8ToaVOTxsLvqcxSRnnwf)：真实CPU PhysX+RTX，3067帧，20fps，153.35秒；保留失败结果。
- [SAPIEN引擎复验](https://sii-czxy.feishu.cn/file/S1ZEbL8MEoXj41x0NgAcNvTCntd)：真实CPU PhysX+Vulkan，161帧，20fps，8.05秒；画面标注无任务适配器。

PyBullet视频为最终代码复验；Isaac/SAPIEN代码在后续PyBullet修复中未变更，沿用本轮真实引擎运行证据。三个视频均完成ffprobe帧数和ffmpeg完整解码检查，并经飞书下载SHA256核验后发送群聊。
附带逐任务状态CSV、逐文件保留CSV与证据ZIP（日志、JSON、诊断脚本、源代码快照、视频）。
服务器验收结束后正常关闭；本轮未发布稳定版或推送远端。
