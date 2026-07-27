# DEPRECATED CSV 文件索引（2026-07-26）

以下 CSV 全部基于 `cond_ic_v1_full.csv`（同期 IC），已被 v2 前瞻 1 日 IC 口径废弃。
请勿在研究/策略中引用；如需历史价值请参考 `COND_IC_COMPREHENSIVE_ANALYSIS.md` 的 DEPRECATED 注释。

| 文件 | 来源 | 问题 |
|------|------|------|
| `cond_ic_v1_full.csv` | v1 explorer | 同期 IC 伪影（max\|IC\|=0.881） |
| `cond_ic_v1_smoke.csv` | v1 explorer smoke | 同上 |
| `cond_ic_v1_full.log` | v1 explorer | 日志残留 |
| `patterns_short_top50.csv` | v1 导出 | IC/IR 量级虚高（IR=144） |
| `patterns_long_top50.csv` | v1 导出 | IC/IR 量级虚高（IR=4.34） |
| `patterns_stable.csv` | v1 导出 | Class 划分失效 |
| `patterns_factor_heatmap.csv` | v1 导出 | slicer 列含 v1 独有维度 |
| `actionable_groups.csv` | v1 导出 | IC/IR 及 n_dates=5 尖刺均为伪影 |
| `validators_v1.csv` | v1 导出 | v1 同期 IC |
| `validators_v1.log` | v1 导出 | 日志残留 |
| `validators_v2.csv` | v2 smoke | 少量行，未完整，可能有伪影 |
| `validators_v2.log` | v2 smoke | 日志残留 |
| `robust_score_smoke_v2.csv` | v2 smoke | smoke 不完全结果 |
| `robust_score_v2_fast.csv` | v2 fast | 含 37 行 n_windows=0 全 NaN artifact |
| `robust_score_v2_fast.log` | v2 fast | 日志残留 |
| `robust_score_v2_fast_resume.log` | v2 fast | 日志残留 |
| `robust_score_v1.csv` | v1 robust | v1 同期 IC（-0.885 prod_ret_vol_combo） |
| `robust_score_v1.log` | v1 robust | 日志残留 |
| `smoke_new.csv` | smoke | 未验证 |

