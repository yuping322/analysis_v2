# cond_ic_run 数据盘点报告

生成日期: 2026-07-25
目标: 独立盘点 `scripts/cond_ic` 项目的因子数据健康和覆盖率

---

## 1. 执行历史回顾

| 扫描 | 脚本 | 状态 | 输出 | 结果 |
|------|------|------|------|------|
| v1 Smoke | `explorer.py --factors 10` | ✅ 完成 | `cond_ic_v1_smoke.csv` | 10 因子抽样验证 |
| v1 Full | `explorer.py --factors auto` | ✅ 完成 | `cond_ic_v1_full.csv` (1.5MB) | **108 因子全量** |
| v2 Smoke | `explorer_v2.py` (短窗口) | ✅ 完成 | `cond_ic_v2_smoke.csv` | 4 维精简 |
| v2 Full | `explorer_v2.py` (全量) | ✅ 完成 | `cond_ic_v2_4dim.csv` (502KB) | **87/108 因子有数据** |
| v2 修正 | `explorer_v2.py` (前瞻IC修复) | ✅ 完成 | `cond_ic_v2_4dim.csv` (1696行) | 前瞻日IC口径 |

## 2. 数据健康度总览

### 2.1 所有 108 个 v1 因子的可用性

```
可用性表现          因子数   占比
─────────────────────────────────────
✅ 良好 (cov≥0.15)    39     36.1%
⚠️ 偏少 (cov<0.15)    67     62.0%
❌ 空 (cov=0.00)      2      1.9%  (pd_vwap_deviation_decay, roi_12)
```

### 2.2 覆盖最好的因子 (cov ≥ 0.8)

| 因子 | 覆盖度 | NaN率 | 可用天数 |
|------|--------|-------|---------|
| raw_daily_volume_lag0 | 92.1% | 18.1% | 1577/1712 |
| raw_daily_amount_lag0 | 92.1% | 18.1% | 1577/1712 |
| raw_money_flow_net_inflow_lag9 | 36.0% | 3.5% | 616/1712 |
| bbic | 28.9% | 4.6% | 495/1712 |
| prod_vwap_deviation_decay | 27.0% | 0.0% | 463/1712 |

### 2.3 v2 中 out_rows=0 的 8 因子根因分析

| 因子 | cov | NaN率 | 可用天数 | 根因 |
|------|-----|-------|---------|------|
| bbic | 28.9% | 4.6% | 495 | 🟡 coverage好但只存在于consolidated_v3, 索引为1-level宽表格式 |
| bear_power | 9.3% | 52.3% | 160 | 🔴 存在于consolidated_v3 (factor_technical), 早期覆盖稀疏 |
| cci_15 | 9.3% | 52.3% | 160 | 🔴 同上 |
| cr_20 | 9.3% | 52.3% | 160 | 🔴 同上 |
| mass | 9.4% | 52.0% | 161 | 🔴 同上 |
| aroon_down_25 | 9.4% | 56.3% | 161 | 🔴 同上 |
| aroon_up_25 | 9.4% | 56.3% | 161 | 🔴 同上 |
| price_3m | 11.3% | 42.0% | 194 | 🔴 同上 |

**根因总结**: 这些因子只存在于 `factors_technical.parquet` 文件中的 2024年下半年以后的批量
（2024-07~12 那一组文件），2024年前的数据需要 Pipeline 重算。

### 2.4 短期测试验证 (2026-04~2026-07, 76天)

```
因子                      IC     IR    天数
──────────────────────────────────────────
dt_net_amount           +0.099  9.23   76  ← 最强，全窗口可用
prod_vwap_deviation_decay +0.028  1.99  66  ← 稳定信号
defense_quality_raw     +0.008  0.52   66  ← 弱但稳定
bbic                    -0.011  -0.32  22  ← 覆盖一般
price_3m                +0.018  0.43   21  ← 覆盖一般
emac_26                 +0.010  0.16   11  ← **覆盖异常差（只在~15%日期有数据）**
aroon_down_25           +0.229  2.49    8  ← 强信号但覆盖极差
aroon_up_25             -0.244  -2.83   8  ← 强信号但覆盖极差
cr_20                   -0.105  -2.51   8  ← 强信号但覆盖极差
factor_momentum         -0.197  -2.37   8  ← 强信号但覆盖极差
cci_15                  -0.058  -2.32   8  ← 强信号但覆盖极差
bear_power              -0.018  -0.43   8  ← 覆盖极差
mass                    +0.025  0.39    8  ← 覆盖极差
```

**结论**: 8个之前 out_rows=0 的因子现在全部可以加载和计算IC，但数据覆盖率低。
Pipeline 重算后可大幅改善。

## 3. slicer 数据质量

| slicer | 状态 | 问题 |
|--------|------|------|
| pb_q5 (pb_ratio) | 🟡 部分覆盖 | 2020-2022约290只票, 2023全年0 (Bug 23遗留) |
| market_cap_q5 | 🟡 部分覆盖 | 同上 |
| vol_60d_q5 (vol_60d) | 🔴 缺失 | vol_60d 因子在 cache 中返回空(不在parquet) |
| turn_30d_q5 (turn_30d) | 🔴 缺失 | turn_30d 因子在 cache 中返回空 |

**vol_60d 和 turn_30d 是 slicer 的依赖**，如果它们没有数据，整个波动率和换手率切片
机制在 v2 中实际使用了什么？explorer_v2.py 中这些 slicer 通过 `build_volatility_slicer()`
和 `build_turnover_slicer()` 构建，需要追踪代码确认 fallback 路径。

## 4. 待办问题优先级

| 优先级 | 问题 | 影响范围 | 工作量 |
|--------|------|---------|--------|
| **P0** | 8个consolidated_v3因子覆盖不足 | 21/108因子不可用 | 需Pipeline重算factors_technical |
| **P1** | vol_60d / turn_30d slicer 无数据 | 4个维度中2个可能无效 | 需确认explorer_v2 fallback |
| **P2** | pb/market_cap slicer 早期覆盖差 | 历史切片IC偏向2024+ | `data sync bulk` 重拉 |
| **P3** | `_ohlcv_fallback` 未实现 | dt_net_amount等计算型因子回退 | 1-2天 |
| **P4** | 20个 cov=0 因子在108列表外 | 不影响cond_ic, 但需要清理 | 清理因子列表 |

## 5. 复跑建议

```bash
# 短期验证 (3个月, ~60s)
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv run python3 scripts/cond_ic/explorer_v2.py

# 条件IC全量扫描预计时限:
# - 修复后: ~15-20分钟 (之前39分钟)
# - consolidated_v3 fallback已修复, 21因子自动包含
```

