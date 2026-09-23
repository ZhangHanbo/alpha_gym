# Dual Flexiv 简化早餐餐具归位：开源资产 Survey 与下载审计

日期：2026-09-10

## 1. 本轮范围

本轮不继续扩展此前的 28 类桌面整理任务，也不引入抽屉、按钮盒、门或锁扣。先冻结一个容易观察、容易实现、容易审计的最小任务：

> 将散落在桌面的盘子叠到盘子基座上，将碗叠到碗基座上，并将杯子直立放到杯垫上。

一个 episode 只包含 2--3 个待整理物体和三个清楚可见的目标位置。最小 Goal Graph 为三个互相独立的分支：

```text
PICK(plate) -> PLACE_ON(plate, plate_base)
PICK(bowl)  -> PLACE_ON(bowl, bowl_base)
PICK(mug)   -> PLACE_UPRIGHT(mug, coaster)
```

初版只需要三个可数的高层原子技能：`PICK`、`PLACE_ON`、`PLACE_UPRIGHT`。双臂可以并行执行独立分支，但不伪造必须双臂协作的物理约束。

## 2. 资产准入原则

资产必须同时满足：

1. 来源和逐资产许可证明确；
2. 可通过稳定的匿名直链下载，或通过有记录的官方 API 下载；
3. 尺寸、坐标、网格和文件哈希可审计；
4. 视觉网格与碰撞网格分离；
5. 能在 PyBullet 中加载；
6. 原始质量、惯量或碰撞数据不可信时，必须显式覆盖，不能把默认值当作 ground truth；
7. 资产实例及其派生版本不能跨数据 split 泄漏。

## 3. Survey 结论

| 来源 | 许可证 | 本轮用途 | 结论 |
|---|---|---|---|
| [YCB Object and Model Set](https://ycb-benchmarks.s3.amazonaws.com/index.html) | 数据集 CC BY 4.0 | ID 主物体：`024_bowl`、`025_mug`、`029_plate` | 采用；官方 16k 扫描模型、尺寸合理、可匿名下载 |
| [Google Scanned Objects / Kubric GSO manifest](https://storage.googleapis.com/kubric-public/assets/GSO/GSO.json) | manifest 中逐资产标记 CC BY-SA 4.0 | Visual/Geometry OOD 的白色碗、花边盘和白色杯 | 有条件采用；几何可用，但原始质量/惯量不可用 |
| [Poly Haven](https://polyhaven.com/license) | CC0 | 桌子视觉层 | 采用 `painted_wooden_table`；碰撞层仍用可审计的参数化 box |
| [Bullet3 dinnerware](https://github.com/bulletphysics/bullet3/tree/master/data/dinnerware) | plate 文件只写 `CC-SA`，未给版本 | 调试对照 | 不进入正式资产人口；许可表达不够精确 |
| [PartNet-Mobility](https://huggingface.co/datasets/sapien-sim/PartNetMobility) | 需申请，仅限非商业研究/教育，并继承 ShapeNet 条款 | 铰接容器候选 | 本轮排除；不属于可直接匿名下载、可自由再分发的主资产 |
| [Objaverse-XL](https://github.com/allenai/objaverse-xl) | 数据集 ODC-By；逐物体许可证各异 | 大规模视觉候选 | 本轮排除；逐物体许可与质量筛查成本不适合最小任务 |

## 4. 已下载资产

缓存根目录：

```text
/home/zhb/.alpha_gym/cache/dual_flexiv_breakfast_tidy/v1
```

### 4.1 YCB：ID 主物体

| 资产 | 下载包大小 | SHA-256 | 解压后视觉尺寸（m） |
|---|---:|---|---|
| `024_bowl_google_16k.tgz` | 7,253,020 B | `ac73b566d4f17c3cd5956684875c3a20dd4c8777821df62f5fee81f6b7751868` | 0.1615 x 0.1612 x 0.0550 |
| `025_mug_google_16k.tgz` | 7,658,239 B | `4b640afc1baaa940b66948d1e59426d8da2c5a16558c7c7a118bbe28d0737de5` | 0.1170 x 0.0931 x 0.0813 |
| `029_plate_google_16k.tgz` | 10,003,217 B | `1604d51aa6b7950a1491e7ffab0f8336a625d0a109e4cfb33b7debc94d670255` | 0.2602 x 0.2611 x 0.0267 |

每个包均包含 `textured.obj`、`textured.mtl`、`texture_map.png`、PLY、STL 和 DAE。三个视觉 OBJ 都能解析，顶点有限，均为 16,384 个三角面。扫描视觉网格不是 watertight，因此不能直接据此计算真实体积、质量和惯量；正式仿真应另外生成和审计碰撞体。

### 4.2 GSO：视觉/几何 OOD

| 资产 | 下载包大小 | SHA-256 | 视觉尺寸（m） | 原始 URDF 质量 |
|---|---:|---|---|---:|
| `Threshold_Bead_Cereal_Bowl_White` | 4,083,581 B | `a1c5d94c668f415db9eb4f39857ecb190af9338e4ded64c0774d96d67694f47a` | 0.1698 x 0.1663 x 0.0707 | 0.000223 kg |
| `Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring` | 4,475,851 B | `286a6e079ec90178d4e55ba8c6b569286613231ffca6f98575e3275a2b95e293` | 0.2745 x 0.2740 x 0.0333 | 0.000309 kg |
| `Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White` | 2,900,888 B | `978acb4dc7380804f9edb7c27fe3ea7273e4e9bb75d691c0a047cf5186240552` | 0.1307 x 0.0965 x 0.1146 | 0.000180 kg |

三个包均含 `object.urdf`、`visual_geometry.obj`、`collision_geometry.obj` 和纹理。碰撞 OBJ 分别含 59、40 和 55 个凸分块；三个 URDF 均能在 PyBullet DIRECT 模式加载、自由落体并稳定接触平面。

但是其质量值与 manifest 中的网格体积数值相同，等效密度约为 1 kg/m^3。这个数量级显然不符合陶瓷餐具，因此只能接受几何和视觉，必须拒绝原始动力学标签。后续应按实物称重值或明确的类别质量先验重写质量、质心和惯量。

### 4.3 Poly Haven：桌子视觉层

下载了两个 1k glTF 候选：

- `WoodenTable_01`：1.800 x 0.657 m 台面、0.549 m 高，更像低矮咖啡桌，保留在缓存中但不作为主场景。
- `painted_wooden_table`：原始尺寸约 2.406 x 1.137 m、0.959 m 高；统一缩放 0.8 后约为 1.924 x 0.910 m、0.767 m 高，适合双 Flexiv 桌面工作区，因此选为视觉层。

`painted_wooden_table` 的 glTF、BIN 和三张 1k 纹理已通过 Poly Haven 官方 API 的 MD5 校验。正式物理碰撞不能直接使用其三角网格，而应使用与桌面尺寸一致的 box 台面和简化桌腿。

## 5. 验证结果

已完成：

- 6 个餐具下载包的 HTTP、文件大小和 SHA-256 校验；
- 所有 tar/tgz 的绝对路径和 `..` 路径穿越检查；
- OBJ/glTF 解析、顶点/面数、有限值与尺度检查；
- 三个 GSO URDF 的 PyBullet DIRECT 加载；
- 6 秒、240 Hz 自由落体稳定性测试；三个 GSO 物体均落地、存在接触且最终线速度小于 1e-3 m/s；
- YCB 纹理显式绑定和 TinyRenderer 可视化；
- Poly Haven glTF 依赖文件和官方 MD5 校验。

可视化联系表：

```text
/home/zhb/projects/alpha_gym/artifacts/dual_flexiv_breakfast_assets_v1/contact_sheet.png
SHA-256: acef91cf8a22516fff5a118fd6921b1b1aed9d01a18c7f116669980865d53aff
```

完整资产目录图与最小任务组合预览：

```text
/home/zhb/projects/alpha_gym/artifacts/dual_flexiv_breakfast_assets_v1/all_cached_asset_models.png
SHA-256: d2f2ab3e53f17d2f5b71aff1f15c00d04887b17c2e88b5821e018f0d9296b5c2

/home/zhb/projects/alpha_gym/artifacts/dual_flexiv_breakfast_assets_v1/simple_breakfast_tidy_scene_preview.png
SHA-256: b45c7daaa0033c6882a76e40dbf624e58b9043578abdae3d5ad37666f3485ab5
```

## 6. 下一步集成边界

下一步只实现一个小场景，不生成大规模数据：

1. 参数化桌面碰撞体 + `painted_wooden_table` 视觉层；
2. 三个清楚标识的 home：盘子基座、碗基座、杯垫；
3. 每条轨迹只整理 2--3 个物体；
4. YCB 三件作为 ID，GSO 三件只作为资产级 OOD；
5. 为六件物体分别生成凸分解碰撞体，并检查内部空腔、把手和边缘是否被错误封死；
6. 用真实双指接触、闭合宽度和举升稳定性验证抓取，禁止 fixed constraint；
7. 质量/惯量覆盖后才允许生成带物理接触的 canonical 轨迹；
8. 先生成 5 条可视化 pilot，由人工确认“无字幕也能看懂盘、碗、杯在归位”，再扩充数据。

## 7. 当前结论

本轮已得到一个足够小、许可清楚且实际可加载的资产集合：3 个 YCB ID 物体、3 个 GSO OOD 物体和 1 个 Poly Haven 桌子视觉资产。下载与几何检查通过；GSO 动力学明确不通过，YCB 原始扫描网格也不能直接作为正式碰撞体。现在可以安全进入“小场景 + 碰撞体 + 真实抓放”的下一阶段，但还不能把这些原始文件直接称为 canonical 物理资产。
