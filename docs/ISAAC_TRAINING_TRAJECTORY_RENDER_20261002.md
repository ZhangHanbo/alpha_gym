# 原 PyBullet 双 Franka 训练轨迹的 Isaac RTX 渲染记录

日期：2026-10-02。状态：10 条完整轨迹已渲染、逐文件解码和帧数校验通过。

## 交付内容与语义

输出 10 个独立 MP4，合计 **27,390 帧，20 fps，总时长 22 分 49.5 秒**。每个视频同时显示原俯视相机和左右腕部相机；画面标记原 episode、帧序号、原始时间。完整视频逐帧保留、没有跳帧、没有截取片段代替完整轨迹。另有 10 倍速总览，仅用于快速浏览。

渲染在 **Windows 原生 Isaac Sim 5.1.0 / NVIDIA RTX 5090 / D3D12** 中完成，使用真实导入的 Panda 网格和 RTX 相机。输入来自已生成的 PyBullet 训练数据，逐帧恢复关节、夹爪与九个方块的状态；没有测试替身、图表动画或重新生成的规划轨迹。

**本次是既有数据的状态回放渲染，不是将原动作在 PhysX 中重新执行。** 全程暂停物理时间；不据此声明 Isaac 闭环任务成功率、接触动力学或控制器等价。现有 5 个同步 RPC 保持不变；离线回放使用独立脚本，不向最小通信协议添加任意状态注入接口。

## 数据来源和选择

数据集：`causal_pybullet_dual_franka_composition_v1`。

本地只读来源：`/home/zhb/datasets/alpha_gym/causal_pybullet_dual_franka_composition_v1`。原数据集包含 12,900 条轨迹；本次从 train split 按 episode_index 升序，取前 10 个不同 program_id 的首条轨迹。没有修改原数据。

已校验 COMPLETE 的 PASS 状态、规范化 protocol SHA-256、分片 episode 元数据 SHA-256、本次 10 条原始 NPZ SHA-256、SceneSpec SHA-256、原 Panda URDF SHA-256。完整路径、哈希、场景配置和任务记录见 ZIP 中的 `selection.json`。

| 序号 | 轨迹 | 原任务指令 | 帧数 | 完整视频时长 |
|---|---|---|---:|---:|
| 1 | `train_atomic_00_r00` | move every green block to the left target zone. | 3,067 | 153.35 s |
| 2 | `train_atomic_01_r00` | move every green block to the center target zone. | 2,696 | 134.80 s |
| 3 | `train_atomic_02_r00` | move every green block to the right target zone. | 3,243 | 162.15 s |
| 4 | `train_atomic_03_r00` | move every red block to the left target zone. | 2,506 | 125.30 s |
| 5 | `train_atomic_04_r00` | move every red block to the center target zone. | 3,222 | 161.10 s |
| 6 | `train_atomic_05_r00` | move every red block to the right target zone. | 2,570 | 128.50 s |
| 7 | `train_atomic_06_r00` | move every blue block to the left target zone. | 2,379 | 118.95 s |
| 8 | `train_atomic_07_r00` | move every blue block to the center target zone. | 3,126 | 156.30 s |
| 9 | `train_atomic_08_r00` | move every blue block to the right target zone. | 2,580 | 129.00 s |
| 10 | `train_atomic_09_r00` | move the three blocks initially in the left region to the left target zone. | 2,001 | 100.05 s |

前 9 条覆盖三种颜色 × 三个目标区域，第 10 条按初始区域选择物体。均为正式训练集已有轨迹。

## 场景与相机复刻

| 项目 | 本次使用的原实验设置 |
|---|---|
| 机器人 | 原冻结 Panda URDF；双臂底座 x=−0.67/+0.67 m，右臂绕 Z 旋转 180° |
| 桌面 | 1.34 × 1.16 m，厚 0.036 m，桌面 z=0 |
| 场景 | 原九个不同尺寸/颜色方块、六个源/目标区域、双底座、地面和背景 |
| 轨迹 | 原 arm_qpos、gripper_width_m、object_pose_wxyz；四元数 wxyz，长度单位 m |
| 俯视相机 | 384×288，垂直 FOV 50°，eye=(0,−0.02,2.05)，target=(0,−0.02,0)，up=+Y |
| 左右腕相机 | panda_hand 沿局部 +Z 偏移 0.0584 m，沿 +Z 看、up=+Y；输出 288×384，FOV 145° |
| 鱼眼投影 | 384×384 透视输入，再沿用原代码的等距径向映射和圆形遮罩，半径 0.48×288 |
| 视频 | 1088×464 三视角拼接，H.264 / yuv420p / 20 fps |

夹爪左右手指各恢复为记录总宽的一半，与原数据图像重渲染实现一致。速度和接触力不参与离线帧恢复。

保留几何尺寸、安装位置、关节状态、物体位姿和相机参数。RGB 调色、光照和表面着色由 RTX 处理，因此不能与 PyBullet TinyRenderer 做像素相等声明。为避免 RTX 薄透明表面遮挡方块，区域标记改用相同原色的不透明材质；原 RGB 色板转换到线性颜色。关闭阴影和运动模糊，使用 FXAA，以便辨认任务颜色与状态。这些是明确的外观差异，不改变记录的运动。

原 URDF SHA-256：`9c27cf846302e26a1d3a44ccfd4dd2dbba89cccc9f17b96b6bd1f8bceedd1ff0`。

## 验证结果

- 10/10 视频全量解码通过；ffprobe 实读帧数与原数据逐条相等，帧率均 20/1。
- 27,390 条帧记录全部按顺序对应原 control_step，原时间为 frame/20；没有丢失首尾状态。
- URDF 正运动学与原记录的末端位姿比较：最大位置误差 **1.13956968e-07 m**，最大旋转误差 **3.89991163e-07 rad**。
- 独立 PyBullet 参考测试：对双底座、两组关节/夹爪状态，验证所有 URDF 连杆世界坐标，1 项测试通过。
- Isaac 回读 USD 世界变换：共抽检 **297 帧**（每 100 帧及中点/末帧），每帧核对全部双臂连杆矩阵和九个物体位置；本次最大误差 **0**。每次渲染检查物理时间不变，最终均为 0。
- 首条轨迹的起始/中点/末帧另用原 PyBullet 渲染器生成对照图，检查俯视布局和腕部视角。
- 全部视频 SHA-256、解码结果、帧数、耗时、USD 抽检数见 `validation.json`；逐帧来源和未压缩俯视 RGB 哈希见 `records/*/frames.jsonl`。

Isaac 导入器对 `panda_link8` / `panda_grasptarget` 的空 visual 引用发出警告；这些原始 URDF 连杆没有 visual 几何，其坐标参与并通过上述运动学检查。初始相机预热可能出现默认 DLSS 小分辨率警告；正式捕获前重新配置并回读 aa_op=2（FXAA）。验收依据结果和逐帧检查，不仅是进程退出码。

## 文件与复现

本地交付目录：`artifacts/isaac_dataset_replay_20261002/delivery/`。

- `isaac_train_atomic_00_r00.mp4` 至 `isaac_train_atomic_09_r00.mp4`：10 条完整视频。
- `isaac_10_trajectories_overview_10x.mp4`：10 倍速浏览。
- `isaac_10_full_trajectories.zip`：完整视频、验证清单、逐帧记录、复现脚本和本报告。
- `isaac_10_trajectories_contact_sheet.png`：10 条轨迹中点图。

准备数据（WSL，在仓库根目录）：

```bash
.venv/bin/python -m integrations.isaac.replay_data \
  --dataset /home/zhb/datasets/alpha_gym/causal_pybullet_dual_franka_composition_v1 \
  --output artifacts/isaac_dataset_replay_20261002/inputs --count 10
```

执行真实 RTX 渲染（Windows PowerShell，在仓库根目录；当前独立 Isaac 环境已安装）：

```powershell
.\integrations\isaac\render_dataset_replay.ps1
```

预览单条的前 60 帧：

```powershell
.\integrations\isaac\render_dataset_replay.ps1 -Episode 0 -MaxFrames 60 -Output artifacts/replay_preview
```

验证连杆换算：

```bash
.venv/bin/pytest tests/remote/test_isaac_replay.py -q
```

新增源码：`integrations/isaac/replay_data.py`、`render_dataset_replay.py`、`render_dataset_replay.ps1`。渲染运行日志：`artifacts/isaac_dataset_replay_20261002/batch_render.log`。

接口依据：[Isaac 5.1 URDF 导入器](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/importer_exporter/import_urdf.html)、[Isaac 5.1 相机](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html)、[Replicator API](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/1.12.16/source/extensions/omni.replicator.core/docs/API.html)。

## 飞书交付索引

完整视频均可单独在线预览或下载：

| 轨迹 | 完整原速 MP4 |
|---|---|
| train_atomic_00_r00 | [打开视频](https://sii-czxy.feishu.cn/file/ESkmbLfVmoL1ihxDIk2cXuqvnnh) |
| train_atomic_01_r00 | [打开视频](https://sii-czxy.feishu.cn/file/U9WObYHEEo6mUzxyhWNcv5DTncf) |
| train_atomic_02_r00 | [打开视频](https://sii-czxy.feishu.cn/file/KmShbuFhaoX5iBxsiK2cubTynIf) |
| train_atomic_03_r00 | [打开视频](https://sii-czxy.feishu.cn/file/DGm1b8AyhocvfQx5y0IcOzYwnTd) |
| train_atomic_04_r00 | [打开视频](https://sii-czxy.feishu.cn/file/GMKobZGxtop4dTxReejcbk6enUc) |
| train_atomic_05_r00 | [打开视频](https://sii-czxy.feishu.cn/file/Bmjtb8e1wo38D1xFS7ccUqpBnPh) |
| train_atomic_06_r00 | [打开视频](https://sii-czxy.feishu.cn/file/SJZXblu5doQ6I4xSDhJcNQxznUe) |
| train_atomic_07_r00 | [打开视频](https://sii-czxy.feishu.cn/file/HZp4bHRZRo2kQzxxCqmchlCVn8g) |
| train_atomic_08_r00 | [打开视频](https://sii-czxy.feishu.cn/file/Zgl7bKDcSoZ4BnxcxAecc5znnah) |
| train_atomic_09_r00 | [打开视频](https://sii-czxy.feishu.cn/file/ElSbbZGyUoSPOgxKUZQc7581nBg) |

[10 倍速总览](https://sii-czxy.feishu.cn/file/DTfkb5wtPoD52zxBJU1cF48pnyf) · [10 条轨迹总览图](https://sii-czxy.feishu.cn/file/ZzV0bSgD4oJS7KxH5Afc7avqnfe) · [PyBullet / Isaac 对照图](https://sii-czxy.feishu.cn/file/RA1VbreM6oCLlHxoxnBcVirNnbh)
