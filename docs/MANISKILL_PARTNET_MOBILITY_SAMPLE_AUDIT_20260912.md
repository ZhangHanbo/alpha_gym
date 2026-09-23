# ManiSkill / PartNet-Mobility 资产补充与 100 模型审计

日期：2026-09-12

## 结论

- ManiSkill 当前官方索引包含 172 个唯一 PartNet-Mobility 训练模型 ID。
- 本机既有 `~/.maniskill` 缓存中有 117 个完整解压模型：57 个柜门/抽屉柜体和 60 个水龙头。
- 117 个模型全部通过 URDF XML、相对网格路径、边界框、预览图、无符号链接和文件树完整性检查。
- 确定性采样 100 个：57 个柜体全部保留，水龙头按种子 `20260912` 采样 43 个。
- 100/100 个样本均能在 PyBullet DIRECT 中加载，且具有有限 AABB、视觉形状、碰撞形状和可动关节。
- 100/100 个 `mobility.urdf` 均缺少 `<inertial>` 块，只能作为几何、视觉和运动学候选，不能直接作为 canonical 动力学资产。

## 无代理下载边界

所有本轮网络请求均显式移除 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 及其小写变量，并使用 `NO_PROXY=*` 与 `curl --noproxy '*'`。

- GitHub 上的 ManiSkill 当前资产注册表、下载器源码和五类训练索引下载成功。
- Hugging Face 上的 PartNet-Mobility 官方 Dataset Card 下载成功。
- UCSD `storage1.ucsd.edu` 的逐模型 ZIP 端点在本机无代理直连时 TCP 超时。
- 本机 Hugging Face 凭据访问 gated 模型 ZIP 返回 HTTP 403，说明账号尚未获得该数据集权限。
- 未启用代理、未绕过 gated access，也未使用许可来源不明的第三方镜像。

因此，本轮新增缓存的是当前官方索引、下载器快照、Dataset Card、审计结果和渲染产物；100 个模型本体来自本机已经合法解压的 ManiSkill 缓存，而不是本轮通过不可达端点重新下载。

## 样本构成

| 类型 | 数量 |
|---|---:|
| cabinet door | 32 |
| cabinet drawer | 15 |
| cabinet door + drawer | 10 |
| faucet | 43 |
| 合计 | 100 |

57 个柜体可用于抽屉、柜门和容器 affordance 原型。43 个水龙头主要用于确认资产管线的关节与几何多样性，不应直接混入桌面物品整理的 ID 任务人口。获得完整 PartNet-Mobility 权限后，应优先补入 `Box`、`Bucket`、`StorageFurniture`、`TrashCan`、`Safe`、`Microwave` 和 `Dishwasher`，并相应降低水龙头比例。

## 可视化方法

每个选中模型均通过 PyBullet 从 `mobility.urdf` 实际加载；可动关节被置于约 25% 行程，以展示 articulation。渲染读取资产中的 OBJ、MTL 和纹理，而不是使用统一红色的上游语义预览。

## 交付

- 10×10 可视化：`artifacts/maniskill_partnet_mobility_sample_v1/partnet_mobility_100_10x10.png`
- 静态审计：`artifacts/maniskill_partnet_mobility_sample_v1/manifest.json`
- PyBullet 加载审计：`artifacts/maniskill_partnet_mobility_sample_v1/pybullet_validation.json`
- 官方索引快照：`~/.alpha_gym/cache/maniskill_partnet_mobility_sample_v1/source_manifests`
- 模型缓存：`~/.maniskill/data/partnet_mobility/dataset`

## 版本与哈希

- ManiSkill `main`：`62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`
- 10×10 PNG SHA-256：以 `manifest.json` 的 `visualization.sha256` 字段为准。
