# alpha_gym 三引擎端到端验收报告

日期：2026-10-07。对象：`/home/zhb/projects/alpha_gym` 当前工作区；基准HEAD `fbce8aa7e88413e7c7b27fc7b4a7288794f0b94d`，包版本0.6.0；包含尚未提交的 remote / Isaac 代码。**总体结论：运行链路已验证，但当前不能作为“三后端全任务通过”的冻结版本。**

## 1. 支持范围和实际状态

| simulation | 当前仓库支持的环境/任务 | 本轮状态 |
|---|---|---|
| PyBullet 3.2.7 | 已注册 `object_centric.causal_dual_franka_v1`：双Franka九方块、左右/中区直接抓放、双臂同时操作、桌面接力和实验性空中交接 | Runtime/远程API通过；9项可视验收 **7通过、2失败** |
| PyBullet 3.2.7 | composition任务族：36 atomic、84 seen_pair、30 seen_pair_new_scene、24 heldout_ordered_pair、24 new_paraphrase、24 semantic_macro、24 visual_ood、12 multi_solution，共258定义 | **258/258均执行；246通过、12失败（95.35%）**，每定义一个固定replica/seed、一次尝试 |
| PyBullet 3.2.7 | 已注册 `long_horizon.causal_dual_flexiv_t08_v1`：盘→托盘、碗→箱、杯→抽屉，含开关抽屉 | **T08 8/8动作通过，最终任务谓词通过** |
| Isaac Sim 5.1.0 | `diagnostic.isaac_franka_cube_v1`、`diagnostic.isaac_dual_franka_cube_v1` 独立RPC场景 | 单臂40步、双臂160步真实Windows↔WSL端到端 **PASS** |
| Isaac Sim 5.1.0 | 双Franka九方块的训练动作迁移执行器，当前通过独立集成入口运行 | `train_atomic_00_r00`全3066动作执行/渲染/文件校验通过，**1/3放置成功，任务未全部通过** |
| SAPIEN 3.0.3 | **当前仓库0个已注册任务、无Runtime adapter** | Windows独立双Panda+落地方块引擎探针通过；不能算alpha_gym任务通过 |
| SAPIEN 3.0.3 / WSL | 独立CPU落地方块探针 | 240步CPU物理通过；Vulkan渲染设备创建失败 |

TaskSpec注册总数为2，仅支持PyBullet。对两任务分别选择isaac、sapien、maniskill的6次调用均明确返回 `UnsupportedRuntimeBackendError`，记录于 `unsupported_backends.json`。没有把已经删除的ManiSkill解释器、历史设计文档或本机安装的引擎包计为任务支持；也没有把BEHAVIOR/openpi策略通信计为仿真任务接口。

**“全部环境和任务”的覆盖定义：** 枚举当前注册任务、维护中的composition目录全部258项，以及当前Isaac独立入口；对缺失后端明确标注UNSUPPORTED。覆盖每个任务定义不等于穷举所有seed/物体配置，SAPIEN未实现的任务无法在本轮凭空验收为成功。精确逐项列表见 [SIMULATION_TASK_MATRIX_20261007.csv](https://sii-czxy.feishu.cn/file/TylibBKH9oOxtbxkzhqcQJXZnch)。

## 2. 真实运行环境

- WSL：Ubuntu20.04、glibc2.31、Python3.11.15；PyBullet CPU物理及TinyRenderer；当前开发环境 `pip check` 129包兼容。
- Windows：独立 `C:\Users\admin\alpha-gym-isaac-remote`，Python3.11.16，Isaac5.1.0、Kit107.3；RTX5090，D3D12/RTX渲染，CPU PhysX/TGS。
- Isaac客户端为WSL，服务端为Windows真实进程；本机镜像网络 `127.0.0.1`，不代表WAN时延或跨公网部署验收。
- SAPIEN另建隔离环境 `C:\Users\admin\alpha-gym-sapien-audit-20261007`，3.0.3、NumPy1.26.4；未修改现有Isaac/BEHAVIOR环境。该环境只有引擎诊断用途；现有Windows Isaac环境再次运行pip check，无冲突。
- 独立wheel环境位于 `/tmp/alpha_gym_freeze_20261007_kibkr3td`，分base/server/client三个环境，SDK-only client没有alpha_gym/PyBullet/Torch/Isaac。

WSL渲染与原生Windows能力需要分开判断。本轮结果与[ManiSkill官方平台表](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)及[SAPIEN安装说明](https://sapien-sim.github.io/docs/user_guide/getting_started/installation.html)一致；安装引擎或CUDA可用本身不能证明图形渲染可用。

## 3. PyBullet完整任务执行

### 3.1 Franka可视验收

| 场景 | seed | 结果 |
|---|---|---|
| 左区直接抓放 | 4 | PASS |
| 中区分配抓放 | 4 | **FAIL / TRACKING_TIMEOUT**，right_dock最终位置误差约0.1937m |
| 右区直接抓放 | 4 | PASS |
| 双臂同时操作 | 验收器固定配置 | PASS |
| 左→右桌面接力 | 0 | PASS |
| 右→左桌面接力 | 0 | PASS |
| 左→右空中交接 | 0 | PASS |
| 右→左空中交接 | 0 | **FAIL / DONOR_GRASP_LOST** |
| 碰撞拒绝与恢复 | 验收器固定配置 | PASS |

原验收CLI完成9个视频后因失败退出，未写最终JSON；本轮独立审计harness复现同配置并保存7/9结果，拼接时保留全部失败片段。没有重试更换seed寻找成功画面。证据在 `pybullet/cases/`、`pybullet/dual_franka_visual_acceptance_clips/`；该CLI的“失败前不写报告”已列入代码审计F06。

### 3.2 全部258个组合定义

调用当前 `build_episode_plans(train_replicas=1, eval_replicas=1)`，执行 `generate_program_rollout` 后用 `validate_rollout` 检查T/T+1时序、动作/物理步号、放置谓词、语义序列、非目标物体位移、穿透和无物体附着约束。一次尝试，保留所有失败；正式数据生成器可以进行多次corrective尝试，本轮没有把其重试成功率与首试结果混在一起。

| split | 定义数 | PASS | FAIL |
|---|---:|---:|---:|
| train | 132 | 129 | 3 |
| validation | 6 | 6 | 0 |
| test_id | 24 | 22 | 2 |
| test_composition | 24 | 24 | 0 |
| test_paraphrase | 24 | 22 | 2 |
| test_semantic | 24 | 21 | 3 |
| test_visual | 24 | 22 | 2 |

246个通过样本合计 **1,182,549控制步**（每步12物理子步，即14,190,588子步），失败样本执行到报错处的步数未计入此总数。95.35%是本轮固定配置覆盖结果，不是跨seed泛化成功率。`test_id`、paraphrase和visual部分共享物理场景，因此重复失败不是12个独立根因。

| 失败定义 | scene_seed | 类别 |
|---|---:|---|
| test_id_04 | 205757092 | TRACKING_TIMEOUT |
| test_id_12 | 1280374140 | TRACKING_TIMEOUT |
| test_paraphrase_04 | 205757092 | TRACKING_TIMEOUT |
| test_paraphrase_12 | 1280374140 | TRACKING_TIMEOUT |
| test_semantic_00 | 538299002 | SAFETY_REJECT |
| test_semantic_13 | 25510860 | SAFETY_REJECT |
| test_semantic_23 | 291468407 | SAFETY_REJECT |
| test_visual_04 | 205757092 | TRACKING_TIMEOUT |
| test_visual_12 | 1280374140 | TRACKING_TIMEOUT |
| train_atomic_35 | 643249816 | SAFETY_REJECT |
| train_pair_36 | 1481667450 | TRACKING_TIMEOUT |
| train_pair_68 | 568923201 | SAFETY_REJECT |

每个JSON均保存具体指令、seed、task_kind、错误和traceback，见 `composition/`。失败类别为跟踪超时、IK残差和安全拒绝。安全拒绝表示这次任务未完成，不能通过关闭安全检查把它改记为PASS。

另用当前正式生成/验证工具生成一条分片数据并读取：6层验证通过，3066动作、774训练chunk，loader的0/2worker和分布式采样检查通过。使用 `--allow-partial`，因此没有声称整套6600训练样本或全split统计验证完成；旧训练数据未修改。

### 3.3 Flexiv T08

使用准备好的标准GSO凸分解资产、MPlib/OMPL和PDDLStream/FastDownward，运行真实规划与物理抓取；盘pick/place、碗pick/place、抽屉open、杯pick/place、抽屉close，共8/8通过。验收最终容器谓词、抽屉状态及无物体attachment约束。干净wheel的primitive fallback仅用于API smoke，不替代本项标准资产任务成功结果。

### 3.4 全量工程门槛

执行官方包内 `tools.validate_dual_franka --profile full`，不把pytest替代为这一套物理验收。

| 工程项 | 状态 | 关键结果 |
|---|---|---|
| reset | PASS | {"resets": 1000, "max_pose_error": 9.399524615680971e-17, "max_zero_command_drift_m": 2.1689226876842166e-06} |
| workspace | PASS | {"grid_points": 243, "reachable": {"left": 142, "right": 142}, "shared_reachable": 49, "max_fk_position_error_m": 0.010816850337275143, "max_fk_orientation_error_rad": 0.0024310692445869493} |
| tracking | PASS | {"samples": 4, "max_position_error_m": 0.0041214474727084135, "max_orientation_error_rad": 0.017876890006539654} |
| collision | PASS | {"rejected_at_control_step": 2, "safety_codes": ["ACTION_SCALED", "ARM_ARM_CLEARANCE", "SAFETY_REJECT"], "penetrations": 0} |
| grasp_matrix | FAIL | 7/9 |
| handover | PASS | 200/200；门槛95% |
| air_handover_examples | FAIL | 1/2 |
| cameras | PASS | 3 cameras; finite calibration; wrist portrait/fisheye checks PASS |
| replay | PASS | {"steps": 100, "max_state_difference": 0.0} |
| soak | PASS | {"physics_steps": 100000, "finite_state": true, "peak_rss_growth_kib": 0} |


最终 **8/10项PASS**。抓取矩阵7/9，失败位于中区两种方块尺寸（TRACKING_TIMEOUT、SAFETY_REJECT）；双向桌面接力 **200/200** 通过，空中交接1/2。

完整数值和各handover seed见 `pybullet/full_validation.json`。

## 4. Isaac端到端与原动作迁移

`Describe / Reset / Step / Render / Close` 均经真实gRPC调用；验证seed重置、重复步拒绝、空闲/渲染不推进物理时钟、关节/夹爪运动、自由落体、RGB-D有效性和正常关闭。单Franka40控制步，双Franka160控制步/1920动作物理子步；双臂最大关节位移约0.3161rad，夹爪变化约0.0696m，方块下落约0.2743m。

双Franka本轮Step RPC p50约33.6ms，Step+Render p50约127.3ms；仅为此机本轮观测值，没有做吞吐或跨网段性能承诺。接触明细能力不支持；没有把空contacts算作“无接触”。

随后重跑既有训练轨迹 `train_atomic_00_r00`：

- 仅初始状态写入1次，之后 **0次状态纠偏**；执行3066个控制动作、36,792个CPU PhysX子步，产生3067帧，20fps，共153.35秒。
- 使用现有14维动作和源轨迹joint-servo标记所需控制信息；这是现有数据控制语义迁移，不是仅追踪录制状态的RTX回放。
- 有36次IK动作hold，源joint-servo动作638次；左右末端平均偏差约0.132/0.093m。
- 物理执行、相机姿态校验、文件哈希和完整视频解码通过；放置端点 **1/3通过**，整条任务FAIL。不存在“动作执行完=任务成功”的转换。

本轮重新执行1条完整轨迹。此前10条PhysX结果是2026-10-02的历史证据，未冒充本轮10条重验，也未宣称258个任务在Isaac上全部实现。

## 5. SAPIEN的真实边界

WSL创建仅CPU物理的scene，方块240步从z=0.5m落至约0.03m；请求RenderSystem时失败。为交付真实SAPIEN画面，在独立原生Windows环境运行双Panda URDF、关节drive、落地方块和Vulkan相机，得到1920物理步、161帧、161个不同RGB帧；左右臂最大关节运动约0.5832rad，方块z从0.4m落至约0.04m。完整视频解码通过。

画面持续标注 **ENGINE DIAGNOSTIC / No alpha_gym task adapter**。这不是SAPIEN版本T08、composition或RPC任务验收。没有从历史备份恢复被删后端，也没有改用户版本冻结的功能范围来掩盖缺失项。

## 6. 通用运行、代码和发行检查

| 检查 | 本轮结果 | 限制 |
|---|---|---|
| 开发环境完整pytest | **215 passed，61.36s** | CPU软件/接口回归；非全部物理任务成功 |
| Ruff lint（包、测试、SDK、集成、示例、CI脚本、tools） | PASS，0诊断 | 未审计第三方源码风格 |
| Mypy（主包+SDK） | PASS，92文件 | 未对全部Isaac动态API严格类型验证 |
| Ruff format check | **62待格式化、108已格式化** | 尚未批量改写源码 |
| uv lock / 开发环境pip check / diff whitespace | PASS | 不能取代干净extras验证 |
| 主wheel/SDK wheel构建 | PASS | Isaac integrations仍需源码checkout |
| 隔离base wheel | 两注册任务reset/step/RGB/状态恢复等PASS | 不含完整T08外部planner/标准GSO安装验收 |
| 隔离server wheel + SDK-only client | 5RPC PASS | 同机TCP、单Franka |
| PyBullet真实远程录制 | Franka/Flexiv各80步、共160帧PASS | 通信和动作演示，不评任务成功 |
| 通用 `alpha-gym-eval --tasks all --policy zero` | 两任务均 `status=ok`，执行4000/1600步 | zero policy成功率0是预期负基线，不作为专家失败 |
| 隔离wheel及Python3.10 frozen dev+remote环境分别运行tests/remote | **均收集失败2项，缺SciPy** | 已在本机重放CI依赖/pytest命令；不是GitHub远端job记录 |
| Teleop start/stop故障注入 | 两路径backend.close均未调用 | 已确认资源释放缺口 |

结构与具体修复建议见 [CODE_STRUCTURE_FREEZE_AUDIT_20261007.md](https://sii-czxy.feishu.cn/file/ZTNbbR6lYoruH4xqMKAcu0Jfnqc)。本轮没有为了通过验收改seed、缩小目录任务数或修改成功判据。

## 7. 三条视频与证据

| 视频 | 时长 | 分辨率/帧率 | 帧数 | 校验 |
|---|---:|---|---:|---|
| [pybullet MP4](https://sii-czxy.feishu.cn/file/Tnb5b9MShocEgMxTrdXcsg7vnPf) | 140.450000 s | 1280×720 / 20/1 fps | 2809 | 完整解码通过 |
| [isaac MP4](https://sii-czxy.feishu.cn/file/GObkbvCfAoEyFBxWJdUcU9cJn9d) | 163.350000 s | 1280×720 / 20/1 fps | 3267 | 完整解码通过 |
| [sapien MP4](https://sii-czxy.feishu.cn/file/Jjwib7p1UojBP4xwQOocOiu4nGf) | 8.050000 s | 800×600 / 20/1 fps | 161 | 完整解码通过 |

PyBullet视频包含全部9章Franka及T08，保持现有录制器抽样帧播放节奏，**不声称与物理时间1:1**；失败章有FAIL标记。Isaac包含single/dual RPC和完整原速动作仿真，SAPIEN为引擎探针。全部是本轮真实物理画面，未用图表视频或测试替身替代。

原始输出：`artifacts/freeze_audit_20261007/`。`delivery/videos.json` 保存视频SHA-256、来源片段和完整解码结果。交付ZIP汇总报告、逐任务JSON/CSV、关键轨迹/日志、审计harness和三条视频；不包含虚拟环境、下载缓存或完整原训练数据集。

## 8. 复现入口与冻结判定

在现有已准备依赖/资产的工作区运行；输入数据路径、环境版本和哈希见原始结果。

```bash
.venv/bin/pytest -q tests
.venv/bin/python -m tools.validate_dual_franka --profile full --output artifacts/recheck/full.json
.venv/bin/alpha-gym-franka-acceptance-video --output artifacts/recheck/franka.mp4 --report artifacts/recheck/franka.json
.venv/bin/python -m tools.preflight_dual_franka_composition_population --workers 12 --max-generation-attempts 1 --output artifacts/recheck/composition.json
.venv/bin/alpha-gym-flexiv-t08 --output-dir artifacts/recheck/t08
.venv/bin/python examples/remote_sim/demo.py --steps 80 --output artifacts/recheck/remote
.venv/bin/alpha-gym-eval --tasks all --episodes 1 --seeds 1 --policy zero --out-dir artifacts/recheck/eval
```

Windows运行 `integrations/isaac/launch_windows.ps1 -Dual -Port 50061 -Horizon 600`，WSL运行 `python -m integrations.isaac.probe --endpoint 127.0.0.1:50061 --steps 160 --record-video --output artifacts/recheck/isaac`。单臂去掉 `-Dual`，40步。完整动作运行 `integrations/isaac/physx_dataset_actions.ps1 -Episode 0 -Output artifacts/recheck/actions`；SAPIEN独立审计启动脚本在本轮证据包 `harness/run_sapien.ps1`，不属于已发布的项目入口。

**冻结状态：BLOCKED。** 必须先修正干净依赖测试，处理/准确界定任务失败和缺失后端，完成未提交源码/补丁的可复现提交。不能用“三种引擎都有视频”推导“三种引擎全任务通过”。本轮未commit、tag或push，未移动文件到`.legacy`。
