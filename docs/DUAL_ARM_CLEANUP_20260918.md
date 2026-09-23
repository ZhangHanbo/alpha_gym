# 双臂环境代码清理记录

日期：2026-09-18

## 结果

当前只维护双 Franka Panda 和双 Flexiv R1＋UMI3 的 PyBullet 环境。
保留 TaskSpec、SceneSpec、资产注册、Runtime V2、SimBackend 适配器、控制、安全、数据和评测层之间的架构边界。

| 保留内容 | 入口 | 范围 |
|---|---|---|
| 双 Franka | `object_centric.causal_dual_franka_v1` | 双臂抓放、桌面接力、空中交接；接触式控制、安全检查、三路相机 |
| Franka composition | `alpha_gym.benchmarks.causal_dual_franka_composition` | 组合程序、执行器、轨迹生成、验证与重放；使用同一个双 Franka runtime |
| 双 Flexiv T08 | `long_horizon.causal_dual_flexiv_t08_v1` | 盘／碗／杯整理和抽屉开关；保留 PDDLStream、Fast Downward、MPlib/OMPL 执行链 |

注册表只有两个任务。`franka` embodiment 保留为双臂场景中的单臂组件，没有独立单臂 benchmark。

## 删除与依赖收敛

- 删除 93 个旧实现、配置、示例、工具和测试文件；`alpha_gym` 的 Python 模块由 143 个减少为 84 个。
- 删除单臂 Franka、Allegro、TriFinger、LEAP、Stretch、Fetch、LIBERO、RoboCasa 等旧任务和占位注册。
- 删除 ManiSkill、Isaac Lab 及旧单臂 PyBullet backend、旧 SceneSpec interpreter、旧单臂 planner/expert、旧 sim2real 实现。
- 删除四类外部数据 ingest adapter 和未贯通的硬件 teleop driver；保留数据集读写、脚本采集、BC，以及 teleop protocol / scripted replay 接口。
- 将 LEAP_Hand_Sim、LIBERO、ManiSkill、RoboCasa、stretch_mujoco 五个第三方源码目录移到项目外的备份目录；保留 T08 需要的 `third_party/pddlstream`。
- 基础安装只依赖 NumPy、PyBullet、PyYAML、Pillow。视频、数据、训练、T08 规划和 LOD 构建使用独立 extras；已更新 `uv.lock`。
- 更新 README、安装、场景、评测、任务分类和外部依赖文档。历史报告、计划、数据集和已有视频保留为历史记录。

## 为保留环境打通的入口

1. `benchmarks.make()` 和采集的 `make_backend()` 统一调用已声明的 Runtime V2 factory，移除旧 backend 回退逻辑。
2. 双 Franka 的默认 factory 绑定左到右搬运任务，避免默认 `task=None`。
3. 通用评测和采集每个 episode 按请求 seed 创建 runtime，符合 Franka 不可变场景合同。
4. horizon 传入 runtime 配置，由 runtime 统一维护终止步数；验证了 reset 和 snapshot restore 后的步数行为。
5. 通用采集与 BC 输入按 `runtime.robot_names` 顺序读取两只手臂，共 14 个 arm qpos，避免只取单臂或退化为空状态。
6. 评测重复组 seed 按 episode 数推进；跨出 train/test 种子区间的请求提前拒绝。
7. 资产 URI、控制合同、依赖和运行 provenance 对齐当前 PyBullet 实现。

## 本轮验证

| 验证 | 结果 |
|---|---|
| 全部 pytest | **177 passed**，25.39 秒 |
| Ruff | 通过，包含新增 wheel 验收脚本 |
| Mypy | 84 个源码文件通过 |
| `uv lock --check`、sdist / wheel 构建 | 通过 |
| 独立 wheel 基础依赖安装 | 隔离 Python 从 site-packages 导入；无 ManiSkill、SAPIEN、Gymnasium、Torch、imageio；两环境均可 reset / step / render |
| 空缓存 wheel 验收 | 两环境均通过双臂状态、3 步 horizon、snapshot restore、非空 RGB 检查；T08 使用 primitive fallback，不作为标准物体成功验收 |
| 双臂采集 | 两环境分别跑 seed 7、8，验证两 episode 数据、14 维双臂 qpos、各自 action 维度和 PyBullet provenance |
| 双 Franka 空中交接 | 闭环端到端测试通过 |
| Franka composition | `train_pair_00`：6 个 segment 成功，5908 个控制帧 |
| 双 Flexiv 标准 T08 | 本机标准物体资产与求解器配置下独立重跑，**8/8 动作通过，29,790 个物理步**，全部终态 predicate 为真 |

CI 已加入实际 wheel 环境创建、步进、horizon、快照步数恢复和图像渲染检查，避免只在源码目录里导入成功。
验证原始日志和中间结果位于 `/tmp/alpha_cleanup_validation_20260918` 及 `/tmp/alpha_cleanup_*.log`，这些不是长期数据集。

## 能力边界

本轮完成代码范围收敛及保留入口的迁移，不代表历史审阅中的全部语义问题已解决。
T08 仍是固定场景任务；标准成功验收需要已检查的物体碰撞资产和外部求解器。
空缓存时的 primitive fallback 仅证明环境接口可运行。
连续规划 stream 的完备性、物理失败反馈重规划，以及 composition 历史数据的 split / 源码兼容性策略仍需后续专项处理。
通用 `--policy zero` 只检查接口；任务成功示例应使用专用专家执行链。

## 备份与回退

清理前工作区已有大量未提交修改和未跟踪的双臂代码，因此没有使用 Git reset 或基于 HEAD 覆盖工作区。
本轮没有 commit、push，也没有改写历史数据。

备份目录：`/home/zhb/.cache/alpha_gym_cleanup/20260918T041324Z`

- `working_tree_before.tar.gz`：清理前 415 个文件，逐文件 SHA-256 已核对。
- `sha256.json`：清理前文件校验清单。
- `working_tree.patch`、`status.txt`、`git_head.txt`：原 Git 状态与差异。
- `removed_files.json`：删除文件清单。
- `third_party/`：移出的五个完整第三方源码目录；各自 Git 状态单独保存。

需要回退时应先将压缩包解到新的临时目录，再选择性恢复所需路径，以保留清理后继续产生的工作区修改。

## 删除文件清单


- `alpha_gym/baselines/data_gen/adapters/__init__.py`
- `alpha_gym/baselines/data_gen/adapters/dexgraspnet_npz.py`
- `alpha_gym/baselines/data_gen/adapters/libero_hdf5.py`
- `alpha_gym/baselines/data_gen/adapters/rlds_tfrecord.py`
- `alpha_gym/baselines/data_gen/adapters/robocasa_hdf5.py`
- `alpha_gym/baselines/teleop/aloha_leader.py`
- `alpha_gym/baselines/teleop/gello.py`
- `alpha_gym/baselines/teleop/keyboard.py`
- `alpha_gym/baselines/teleop/kinematic_twin.py`
- `alpha_gym/baselines/teleop/quest3.py`
- `alpha_gym/baselines/teleop/spacemouse.py`
- `alpha_gym/benchmarks/articulated/__init__.py`
- `alpha_gym/benchmarks/articulated/door_open.py`
- `alpha_gym/benchmarks/articulated/drawer_open.py`
- `alpha_gym/benchmarks/articulated/faucet_turn.py`
- `alpha_gym/benchmarks/dexterous/__init__.py`
- `alpha_gym/benchmarks/dexterous/allegro_inhand_cube.py`
- `alpha_gym/benchmarks/dexterous/cabinet_open.py`
- `alpha_gym/benchmarks/dexterous/dexgraspnet_static.py`
- `alpha_gym/benchmarks/dexterous/leap_inhand_cube.py`
- `alpha_gym/benchmarks/dexterous/trifinger_rotate_cube.py`
- `alpha_gym/benchmarks/long_horizon/__init__.py`
- `alpha_gym/benchmarks/long_horizon/libero_100.py`
- `alpha_gym/benchmarks/long_horizon/robocasa_kitchen_full.py`
- `alpha_gym/benchmarks/mobile/__init__.py`
- `alpha_gym/benchmarks/mobile/robocasa_pickplace.py`
- `alpha_gym/benchmarks/mobile/stretch_navigate_pick.py`
- `alpha_gym/benchmarks/object_centric/__init__.py`
- `alpha_gym/benchmarks/object_centric/franka_tabletop.py`
- `alpha_gym/benchmarks/object_centric/peg_in_hole.py`
- `alpha_gym/benchmarks/object_centric/stack_blocks.py`
- `alpha_gym/envs/__init__.py`
- `alpha_gym/envs/base.py`
- `alpha_gym/envs/maniskill_env.py`
- `alpha_gym/envs/table_env.py`
- `alpha_gym/envs/uplook_env.py`
- `alpha_gym/envs/uplook_scenes/demo_scene.json`
- `alpha_gym/planning/__init__.py`
- `alpha_gym/planning/executors.py`
- `alpha_gym/planning/experts/__init__.py`
- `alpha_gym/planning/experts/pick_cube.py`
- `alpha_gym/planning/planner.py`
- `alpha_gym/scenes/interpreters/__init__.py`
- `alpha_gym/scenes/interpreters/isaaclab.py`
- `alpha_gym/scenes/interpreters/maniskill.py`
- `alpha_gym/scenes/interpreters/pybullet.py`
- `alpha_gym/scenes/library/allegro_cube.yaml`
- `alpha_gym/scenes/library/cabinet_door.yaml`
- `alpha_gym/scenes/library/cabinet_drawer.yaml`
- `alpha_gym/scenes/library/faucet.yaml`
- `alpha_gym/scenes/library/peg_insertion.yaml`
- `alpha_gym/scenes/library/pick_cube.yaml`
- `alpha_gym/scenes/library/stack_cubes.yaml`
- `alpha_gym/scenes/library/trifinger_cube.yaml`
- `alpha_gym/scenes/library/uplook_clutter.yaml`
- `alpha_gym/simulations/domain_randomization/maniskill.py`
- `alpha_gym/simulations/embodiments/allegro.py`
- `alpha_gym/simulations/embodiments/fetch.py`
- `alpha_gym/simulations/embodiments/leap.py`
- `alpha_gym/simulations/embodiments/stretch.py`
- `alpha_gym/simulations/embodiments/trifinger.py`
- `alpha_gym/simulations/headless.py`
- `alpha_gym/simulations/isaaclab_backend.py`
- `alpha_gym/simulations/maniskill_backend.py`
- `alpha_gym/simulations/pybullet_backend.py`
- `alpha_gym/simulations/sim2real/__init__.py`
- `alpha_gym/simulations/sim2real/action_remap.py`
- `alpha_gym/simulations/sim2real/calibration.py`
- `alpha_gym/simulations/sim2real/deploy.py`
- `examples/dual_view_render.py`
- `examples/offline_render.py`
- `examples/offline_render_tabletop.py`
- `examples/offline_render_uplook.py`
- `examples/teleop.py`
- `tests/e2e/test_expert_pipeline.py`
- `tests/integration/test_cross_sim_parity.py`
- `tests/integration/test_expert_maniskill.py`
- `tests/integration/test_libero_adapter.py`
- `tests/integration/test_maniskill_live.py`
- `tests/integration/test_reset_spec_pipeline.py`
- `tests/integration/test_robocasa_adapter.py`
- `tests/integration/test_scene_live.py`
- `tests/unit/test_action_remap.py`
- `tests/unit/test_dr_handlers_unit.py`
- `tests/unit/test_isaac_translation.py`
- `tests/unit/test_kinematic_twin.py`
- `tests/unit/test_motion_planner.py`
- `tests/unit/test_multi_robot_fail_closed.py`
- `tests/unit/test_success_falsy_zero.py`
- `tools/data_gen/teleop.py`
- `tools/render_partnet_mobility_contact_sheet.py`
- `tools/validate_dual_franka_composition_cached.py`
- `tools/validate_partnet_mobility_pybullet.py`
