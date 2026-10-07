# Isaac 在 WSL 的安装检查与双 Franka 录制尝试

日期：2026-09-26。目标：真实 Isaac CPU PhysX 双 Franka 场景，RTX 相机渲染，输出 MP4。

**本次未完成视频。Isaac 尚未启动，真实物理步数与相机帧数均为 0。没有把测试替身、PyBullet 或图表动画计为 Isaac 仿真。**

## 1. 当前 WSL 的实测结果

| 检查 | 结果 | 含义 |
|---|---|---|
| 系统 | Ubuntu 20.04.6、WSL2、glibc 2.31 | 低于 Isaac 5.1 Linux wheel 的 glibc 2.35 门槛 |
| CUDA/显卡枚举 | RTX 5090，驱动 610.62，32607 MiB | 能看到 CUDA 显卡不表示 Vulkan/RTX 可用 |
| Vulkan 实际设备 | 只有 `llvmpipe (LLVM 12.0.0, 256 bits)`，`PHYSICAL_DEVICE_TYPE_CPU` | 没有枚举出 NVIDIA GPU；当前没有 Isaac 需要的 RTX 渲染路径 |
| NVIDIA Vulkan ICD | 当前系统 ICD 目录只有 Intel、Radeon、Lavapipe | 与实际 Vulkan 枚举一致 |
| 安装解析 | 退出码 1：`No solution found` / 没有匹配平台的 wheel | 没有向项目虚拟环境安装或强塞不兼容二进制 |

安装解析命令（dry-run，不修改现有项目环境）：

```bash
uv pip install --dry-run --python .venv/bin/python \
  'isaacsim==5.1.0' --extra-index-url https://pypi.nvidia.com
/home/zhb/anaconda3/envs/vulkan-probe/bin/vulkaninfo --summary
```

安装器报告可用平台为 `manylinux_2_35_x86_64`、`manylinux_2_35_aarch64`、`win_amd64`，本机是 glibc 2.31。升级 WSL 发行版可以解决包的 glibc 门槛，但不能据此认为 RTX 渲染也已解决；后者需要重新验证硬件 Vulkan 设备和 Isaac 启动。

官方依据：

- [Isaac 5.1 Python 安装要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)：Python 3.11，Linux glibc ≥2.35。
- [NVIDIA 对 WSL2 的说明](https://forums.developer.nvidia.com/t/is-it-possible-to-run-isaac-sim-in-wsl2/349609/2)：CUDA 支持不等于 Isaac 所需高级图形/RTX 支持；WSL2 容器不受支持。
- [物理与渲染说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html)：GPU dynamics 可关闭，图形渲染仍有 RTX 要求。

结论仅针对当前系统、当前驱动和锁定的 Isaac 5.1；没有声称所有未来 WSL 版本都无法安装任何 Isaac 版本。

## 2. Windows 原生备用路径

为了推进视频交付，在 `C:\Users\admin\isaac-alpha-render` 新建独立 Python 3.11 虚拟环境，没有修改共享 `behavior` 环境。

先尝试官方 `isaacsim[all,extscache]==5.1.0` 安装。下载器选择了在线的大型 cache wheel，因此停止本次自有安装进程，改用本机已下载的官方命名 wheel，避免重复下载约 4 GB 的组件。安装尚未进入 Isaac 启动阶段。

原生 pip 在安装 `omniverse-kit` 时失败：

```text
ERROR: [Errno 13] Permission denied:
C:\Users\admin\isaac-alpha-render\Lib\site-packages\omni\ucrtbase.dll
```

切换到 Windows 本地工作目录后重试，仍在同一文件失败。父目录 ACL 显示当前 Windows 用户具有 FullControl，失败后该 DLL 不存在。**尚不能确定是安全软件、系统文件操作限制还是其他因素，不应仅凭此错误认定“以管理员运行即可解决”。** 本次没有修改 ACL、关闭安全软件、替换系统 DLL 或修改显卡驱动。

## 3. 已准备的真实双臂录制代码

文件：`integrations/isaac/record_dual_franka.py`。代码依据官方 [Franka 教程](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/core_api_tutorials/tutorial_core_adding_manipulator.html) 和 [相机教程](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_camera.html) 编写。

- 创建两台 Franka、桌面、动态方块和 1280×720 相机。
- 使用 CPU PhysX，显式关闭 GPU dynamics，固定 240 Hz 物理步进。
- 使用 articulation 控制器发送关节目标，读取实际关节状态；记录两臂实际位移。
- 通过 Isaac 相机取得 RGB 图像，输出 20 秒、30 fps 的 H.264 MP4；画面标注实际操作系统和 CPU/RTX 分工。
- 检查空帧、物理步号、两臂实际运动量；保留逐帧轨迹和视频 SHA-256。
- 这是关节运动演示，不宣称抓取任务成功，也不宣称通过远程 RPC 验收。

**代码只通过 Ruff 和 Python 语法检查，尚未通过 Isaac 实机执行；不能当作已验收实现。** 安装问题解决后，在已安装 Isaac 5.1 的 Python 中从项目根目录执行：

```powershell
python -m integrations.isaac.record_dual_franka --output artifacts/isaac_dual_franka_real
```

脚本需要该 Python 环境安装 `imageio`、`imageio-ffmpeg`、`Pillow`。运行前须按 NVIDIA 官方流程完成许可确认。

## 4. 留存证据与完成条件

本地记录：`artifacts/isaac_wsl_render_20260926/`，包含 Vulkan 输出、显卡检查、WSL preflight、安装解析、Windows 安装日志和 `attempt.json`（包含源文件与日志哈希）。`windows_local_cwd_retry.log` 是工具输出的整理记录，其余安装日志为重定向原始输出。

完成本次视频仍需：可正常启动的 Isaac 5.1 原生环境 → 实跑双臂录制 → 检查两臂画面和运动 → ffprobe/完整解码检查 → 上传真实 MP4。当前第一步未满足，未生成 MP4。
