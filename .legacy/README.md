# 历史材料

这里的文件用于追溯，默认不参与安装、测试和 lint，不是当前仿真验收入口。

| 历史文件 | 当前入口 / 保留原因 |
|---|---|
| `diagnostics/cpu_test_video.py` | 只把测试替身结果做成动画；不能证明 Isaac 物理或 RTX 成功。真实视频使用 `alpha_gym_isaac.probe`。 |
| `diagnostics/record_dual_franka.py` | 早期独立录制器；双臂服务由 `alpha_gym_isaac.serve --dual` 和 `probe --record-video` 验收。 |

当前任务仍使用 `causal_dual_franka_composition/legacy_schema.py`，因此该文件保留在运行包中。
资产、许可证、PDDLStream 补丁和数据谱系不属于可随意删除的历史缓存。

2026-09-15 的根目录 `fix_plan.md`、`fix_completion_report.md` 和
`simulation_benchmark_review_20260915.md` 已迁入 `docs/` 子目录，内容保持原样。
它们记录历史状态，不能替代当前的 `../docs/SETUP.md` 和支持矩阵。

研究源文件与引用仍在 `surveys/` 和 `search_cache/`；数据库、WAL、日志、PID
及 LaTeX 中间文件仅取消 Git 跟踪，本地文件原位保留，并未删除研究数据。
