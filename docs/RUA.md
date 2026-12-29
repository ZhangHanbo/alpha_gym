# 采集、检查与读取 RUA 训练轨迹

RUA 是这个项目的可验证训练数据格式。原有环境入口、Playground 和正式 Benchmark 仍由 Alpha Gym 提供。原 `alpha-gym-data` 与 [Data Engine](DATA_ENGINE.md) 保持原有用途。`alpha-gym-rua` 专门处理采集、筛查、公开训练导出与复核。[实测案例](experiments/observed-v1/README.md)附上独立复算程序。

## 只看已有数据

推荐在 Linux 上使用 CPython 3.11。若已安装交付的 Gym wheel 和 `engine` 依赖，可直接使用该 Python。源码安装在仓库根目录执行以下命令。

```bash
uv sync --locked --extra engine
source .venv/bin/activate
python -m alpha_gym.data_engine.rua catalog --task libero_classic/libero_goal/8
python -m tools.rua.reproduce_observed
```

将 `DATA` 设为已解压工程案例中的 `training` 目录绝对路径，或 `run` 返回的 `training.path`。选择一个尚不存在的 HTML 文件。所有这些命令都可以断网执行。

```bash
python -m alpha_gym.data_engine.rua verify "$DATA"
python -m alpha_gym.data_engine.rua inspect "$DATA" --episode 0 --decision 0
python -m alpha_gym.data_engine.observed.inspector "$DATA" --frames 12 --output ./episode-0.html
python -m tools.rua.verify_consumers "$DATA"
```

单轨迹案例返回 108 个动作、109 个观测、9 个决策和 7 段控制。`published=false` 表示可供本次工程复核。要求正式发布状态的程序请用 `verify --require-published`。浏览页自含预览帧与工具记录，打开时无需模型。预览图为压缩图，读取原始输入请使用数据包。由源码提供的 `tools.rua` 需要在仓库根目录执行。

## 用 Python 读出训练样本

```python
import os
from pathlib import Path
from alpha_gym.data_engine.rua import Dataset

data = Dataset(Path(os.environ["DATA"]))
print(data.verify())
with data.open(0) as episode:
    print(episode.profile, episode.robot, len(episode))
    item = next(episode.decisions(history_limit=3))
    print(item["decision_id"], item["target"]["calls"])
    print(list(episode.controller_segments(item["decision_id"])))
for batch in data.samples("actions", window=16):
    print(batch["step"], batch["target"].shape)
    break
```

- 每个决策的 `input` 只含当前观测、可用工具和已完成的历史。`target` 才是待预测的调用和有依据的结构化说明。标签和诊断信息不能拼入策略输入。
- `tool_calls` 展示根调用及嵌套调用。`include_results=True`、`outcomes`、`ending` 和 `controller_segments` 包含执行之后才知道的信息，仅供复核。
- 控制段采用左闭右开区间。纯观察工具可以没有控制步。T 个动作对应 T+1 个观测。`action_windows` 不跨控制段。多进程读取按 `rank` 与 `workers` 划分整条轨迹。
- 查询 API 在 `alpha_gym.data_engine.rua`。采集、专家执行与发布实现位于 `alpha_gym.collection`。这两个入口都无需安装研究控制端或蜂群服务。

## 从零生成一对真实轨迹

先准备官方 LIBERO Classic 资产、MuJoCo 2.3.7、独立 Python 环境和可用的无头渲染。安装脚本需要网络。选择本地私有目录，避免使用公共可写路径。首次运行包含独立筛查，因此一条正式生产样例也需要多次复位和执行。

```bash
umask 077
BASE=$(mktemp -d)
RUNTIME="$BASE/classic"
bash tools/libero_classic/install.sh "$RUNTIME"
uv pip install --python "$RUNTIME/.venv/bin/python" -e '.[engine]'
PY="$RUNTIME/alpha-gym-libero-classic-python"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
"$PY" -B -m alpha_gym.data_engine.rua run libero_classic/libero_goal/8 \
    --root "$BASE/short" --profile robot_rgbd --start 0 --count 1 --workers 1 --branches 1 \
    > "$BASE/result.json"
export DATA
DATA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["training"]["path"])' "$BASE/result.json")
"$PY" -B -m alpha_gym.data_engine.rua verify "$DATA"
"$PY" -B -m alpha_gym.data_engine.observed.inspector "$DATA" --output "$BASE/first.html"
```

无头 CPU 环境需要系统提供 OSMesa。可提前为 `$RUNTIME/.venv` 安装与源码要求匹配的 CPU 版 PyTorch。使用自备环境时，`ALPHA_GYM_LIBERO_CLASSIC_ROOT` 指向固定提交 `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c` 的源树。`ALPHA_GYM_LIBERO_CLASSIC_CONFIG_ROOT` 与 `LIBERO_CONFIG_PATH` 指向包含 `config.yaml` 的独立配置目录。脚本已经设置这三个变量。Classic、Pro 和 RoboCasa 分别使用独立运行环境。示例中的安装脚本只负责 Classic。

完整对照将 `--start 1 --count 4` 分别应用于 `libero_classic/libero_goal/8` 与 `libero_classic/libero_goal/8@service`。再用 `--profile benchmark_rgb` 重做两组。每个配置使用不同的 `--root`。按同一观测规格把短任务报告和长任务报告依次传给 `python -m alpha_gym.data_engine.rua scale SHORT_REPORT LONG_REPORT`。报告需要保留其关联的原始运行目录。重启使用同一源版本、配置、根目录与槽位范围。程序会核实已有记录，协议改变时请另建运行。

`--root` 内有专家真值、搜索轨迹、资格校验与失败记录。学习器只能挂载审核后的 `training.path`。独立训练分区与正式评测分区分开使用。`@service` 与 `@restock` 是训练扩展，不替换上游任务或评分。RoboCasa 必须安装其固定版本的环境和资产，使用 12 维动作。BEHAVIOR 需要预先批准的独立托管模拟器。

## 检查一个工具决策

```bash
"$PY" -B -m alpha_gym.data_engine.observed.collect "$BASE/probes" --profile robot_rgbd
"$PY" -B -m alpha_gym.data_engine.observed.study "$BASE/probes" \
    --profile robot_rgbd --output "$BASE/checks"
```

`collect` 在三个 pilot 初态上分别运行正常与拿走固定相机的条件。`study` 生成 `measurements.jsonl` 和 `physical.jsonl`。再以不同目录执行纯 RGB，合并两份测量后才能调用 `observed.scorecard.score`。缺行、重复或未知条件会被拒绝。

```python
from pathlib import Path
from alpha_gym.data_engine.observed.training import decisions
from alpha_gym.data_engine.observed.buckets import batches
from alpha_gym.data_engine.observed.collate import pack

# Run from the diagnostic collection root containing directories 1, 2 and 3.
slot = Path("1").resolve()
samples = decisions(slot / "clear", slot / "clear.jsonl")
for group in batches(samples, batch_size=4, max_cells=1024):
    data = pack(group)
    print(data["actions"].shape, data["mask"].sum())
```

此诊断读取器适用于本次七轴 LIBERO 小试验，`mask=True` 表示有效动作。读取 `withheld` 时传 `withhold_fixed_camera=True`。训练快照应使用从独立登记表取得的 `expected_trace` 与 `expected_episode`。批处理工具对无动作调用返回空标签。生产数据应使用前文的 `Dataset`。

## 接入 Rigo 和研究工作区

Rigo 继续拥有策略、训练与评测编排。Gym 保留原有 `make_env`、复位、步进、观测和原生终止判定。标准安装不依赖 Rigo。需要导出时，把兼容版本的 `alpha_agent.rigo.learn.dataset` 放在独立读取环境中，安装 CPU PyTorch 后执行下面的对照。要求文件系统支持跨目录硬链接以及同一父目录下的原子改名。

```bash
python -m tools.rua.verify_consumers "$DATA" --rigo "$BASE/rigo-example" --torch-batches
```

Rigo 接收每轮一个根调用。多根调用保留在 RUA 中，不能拆成虚假的独立观察。深度在额外 PNG 的 R、G 通道按毫米存储，B 为有效标志。读取记录按案例身份匹配。PyTorch 的 `action_is_pad=True` 表示填充，和诊断读取器的有效掩码含义相反。

用 `python -m alpha_gym.data_engine.engineering EPISODE --source SHA256 --suite SHA256 --baseline SHA256` 从经过审计的生产槽位导出脱敏问题。`EPISODE` 指向 `slots/000000000/rollout-0` 一类原始目录。三个小写 SHA-256 分别来自实际候选、独立验收套件和基线证据。该导出仅开放上述两个 LIBERO 任务和训练分区。向外传递问题 JSON 时不附原图、真值、密钥或路径。研究系统独立校验训练和评测登记表，生成受限工程委派。执行端只能提出候选和证据，不能改变正式研究结论。

## 回退

新运行使用新目录。保留源提交、依赖锁、完整原始报告和只读训练快照。需要回退时停止新增采集，切回之前的独立 Python 环境和匹配的快照。受试验影响的 RGB-D 双臂复合技能在可任选物体时会比较可达逆解的关节代价。原 RGB 单选策略、正式评测接口和原生评分均保留。重新生成的轨迹不能沿用旧数据上的独立签名。
