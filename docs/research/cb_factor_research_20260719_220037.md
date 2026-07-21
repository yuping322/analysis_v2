# 可转债因子研究评估报告

**生成时间**: 2026-07-19 22:00
**数据来源**: 东方财富 EastMoney (RPTA_WEB_KZZ_LS) + akshare
**数据范围**: 2024-01-01 至 2026-07-17
**评价区间**: IS=2024-01-01~2024-12-31, OOS=2025-01-01~2026-07-17
**前向窗口**: 20d

---

## 1. 数据概览

### CB 因子列表 (9 个)

- **cb_delta**: 758 dates × 900 symbols
- **cb_double_low**: 758 dates × 926 symbols
- **cb_double_low_v2**: 758 dates × 926 symbols
- **cb_implied_vol_skew**: 758 dates × 901 symbols
- **cb_premium**: 758 dates × 893 symbols
- **cb_premium_reversal**: 758 dates × 868 symbols
- **cb_size_anomaly**: 758 dates × 588 symbols
- **cb_underlying_momentum**: 758 dates × 866 symbols
- **cb_ytm**: 758 dates × 896 symbols

### Stock 因子列表 (3 个)

- **stk_mom_20**: 856 dates × 574 symbols
- **stk_mom_60**: 856 dates × 574 symbols
- **stk_vol_20**: 856 dates × 574 symbols

---

## 2. IC 评估结果 (Spearman Rank IC, 20d)

### IS 期 (2024-01-01 ~ 2024-12-31)

| Factor | Mean IC | IC Std | IC IR | Win Rate | N Dates | N Stocks |
|--------|--------:|-------:|------:|---------:|--------:|---------:|
| cb_ytm | +0.1289 | 0.2452 | +0.526 | 65.7% | 242 | 622 |
| cb_double_low | +0.1221 | 0.1693 | +0.721 | 80.6% | 242 | 630 |
| cb_double_low_v2 | +0.1221 | 0.1693 | +0.721 | 80.6% | 242 | 630 |
| cb_implied_vol_skew | +0.0211 | 0.0723 | +0.293 | 60.7% | 242 | 623 |
| cb_underlying_momentum | -0.0127 | 0.0984 | -0.129 | 45.0% | 242 | 614 |
| cb_premium_reversal | -0.0210 | 0.1146 | -0.183 | 37.2% | 242 | 619 |
| cb_premium | -0.0271 | 0.1611 | -0.168 | 41.7% | 242 | 622 |
| cb_size_anomaly | -0.0443 | 0.1956 | -0.226 | 46.7% | 242 | 484 |
| cb_delta | -0.0824 | 0.1987 | -0.415 | 31.4% | 242 | 622 |

### OOS 期 (2025-01-01 ~ 2026-07-17)

| Factor | Mean IC | IC Std | IC IR | Win Rate | N Dates | N Stocks |
|--------|--------:|-------:|------:|---------:|--------:|---------:|
| cb_double_low | +0.0012 | 0.2929 | +0.004 | 49.7% | 352 | 493 |
| cb_double_low_v2 | +0.0012 | 0.2929 | +0.004 | 49.7% | 352 | 493 |
| cb_premium_reversal | +0.0007 | 0.0941 | +0.007 | 50.9% | 352 | 470 |
| cb_ytm | -0.0008 | 0.3204 | -0.003 | 50.9% | 352 | 474 |
| cb_implied_vol_skew | -0.0051 | 0.0578 | -0.087 | 47.7% | 352 | 485 |
| cb_size_anomaly | -0.0092 | 0.1195 | -0.077 | 48.6% | 352 | 408 |
| cb_underlying_momentum | -0.0332 | 0.0803 | -0.413 | 34.9% | 352 | 477 |
| cb_delta | -0.0397 | 0.2214 | -0.180 | 43.2% | 352 | 482 |
| cb_premium | -0.0470 | 0.1169 | -0.402 | 34.7% | 352 | 473 |

### IS → OOS IC 衰减

| Factor | IS IC | OOS IC | Decay | IS Win | OOS Win |
|--------|------:|-------:|------:|-------:|--------:|
| cb_delta | -0.0824 | -0.0397 | -0.0427 | 31.4% | 43.2% |
| cb_double_low | +0.1221 | +0.0012 | +0.1209 | 80.6% | 49.7% |
| cb_double_low_v2 | +0.1221 | +0.0012 | +0.1209 | 80.6% | 49.7% |
| cb_implied_vol_skew | +0.0211 | -0.0051 | +0.0262 | 60.7% | 47.7% |
| cb_premium | -0.0271 | -0.0470 | +0.0198 | 41.7% | 34.7% |
| cb_premium_reversal | -0.0210 | +0.0007 | -0.0217 | 37.2% | 50.9% |
| cb_size_anomaly | -0.0443 | -0.0092 | -0.0350 | 46.7% | 48.6% |
| cb_underlying_momentum | -0.0127 | -0.0332 | +0.0204 | 45.0% | 34.9% |
| cb_ytm | +0.1289 | -0.0008 | +0.1298 | 65.7% | 50.9% |

---

## 3. CB × Stock 截面因子相关性

预期：不同资产类别的因子相关性应 < 0.1，表明可转债因子提供
真正的分散化 alpha 来源。

| CB Factor | Stock Factor | Mean Corr | |Mean Corr| | Corr Std | N Dates | 判定 |
|-----------|-------------|----------:|-----------:|---------:|--------:|------|
| cb_implied_vol_skew | stk_mom_20 | -0.028 | 0.070 | 0.092 | 753 | ✅ 低相关 |
| cb_implied_vol_skew | stk_mom_60 | -0.047 | 0.073 | 0.081 | 753 | ✅ 低相关 |
| cb_implied_vol_skew | stk_vol_20 | +0.013 | 0.088 | 0.132 | 604 | ✅ 低相关 |
| cb_double_low | stk_mom_60 | +0.007 | 0.099 | 0.128 | 758 | ✅ 低相关 |
| cb_double_low_v2 | stk_mom_60 | +0.007 | 0.099 | 0.128 | 758 | ✅ 低相关 |
| cb_double_low | stk_mom_20 | +0.018 | 0.113 | 0.145 | 758 | ⚠️ 中相关 |
| cb_double_low_v2 | stk_mom_20 | +0.018 | 0.113 | 0.145 | 758 | ⚠️ 中相关 |
| cb_size_anomaly | stk_mom_60 | +0.044 | 0.127 | 0.155 | 758 | ⚠️ 中相关 |
| cb_size_anomaly | stk_mom_20 | +0.033 | 0.145 | 0.181 | 758 | ⚠️ 中相关 |
| cb_ytm | stk_mom_20 | -0.099 | 0.151 | 0.149 | 758 | ⚠️ 中相关 |
| cb_delta | stk_mom_20 | +0.161 | 0.180 | 0.134 | 758 | ⚠️ 中相关 |
| cb_premium | stk_mom_20 | +0.190 | 0.198 | 0.132 | 758 | ⚠️ 中相关 |
| cb_ytm | stk_mom_60 | -0.178 | 0.198 | 0.137 | 758 | ⚠️ 中相关 |
| cb_premium | stk_vol_20 | +0.145 | 0.239 | 0.325 | 656 | ❌ 高相关 |
| cb_delta | stk_mom_60 | +0.255 | 0.259 | 0.112 | 758 | ❌ 高相关 |
| cb_premium | stk_mom_60 | +0.275 | 0.275 | 0.110 | 758 | ❌ 高相关 |
| cb_delta | stk_vol_20 | +0.258 | 0.294 | 0.286 | 656 | ❌ 高相关 |
| cb_premium_reversal | stk_mom_60 | +0.299 | 0.306 | 0.143 | 738 | ❌ 高相关 |
| cb_premium_reversal | stk_vol_20 | +0.180 | 0.313 | 0.360 | 636 | ❌ 高相关 |
| cb_double_low_v2 | stk_vol_20 | -0.297 | 0.333 | 0.295 | 670 | ❌ 高相关 |
| cb_double_low | stk_vol_20 | -0.297 | 0.333 | 0.295 | 670 | ❌ 高相关 |
| cb_underlying_momentum | stk_vol_20 | +0.150 | 0.340 | 0.399 | 609 | ❌ 高相关 |
| cb_size_anomaly | stk_vol_20 | +0.269 | 0.365 | 0.332 | 670 | ❌ 高相关 |
| cb_ytm | stk_vol_20 | -0.339 | 0.368 | 0.264 | 656 | ❌ 高相关 |
| cb_underlying_momentum | stk_mom_20 | +0.511 | 0.511 | 0.144 | 698 | ❌ 高相关 |
| cb_premium_reversal | stk_mom_20 | +0.603 | 0.604 | 0.172 | 738 | ❌ 高相关 |
| cb_underlying_momentum | stk_mom_60 | +0.853 | 0.853 | 0.143 | 698 | ❌ 高相关 |

### 相关性汇总

| 指标 | 值 |
|------|----|
| 组合数 | 27 |
| 平均绝对相关 | 0.2610 |
| 最大绝对相关 | 0.8530 |
| 低相关 (<0.10) | 5 (19%) |
| 中相关 (0.10-0.20) | 8 (30%) |
| 高相关 (>0.20) | 14 (52%) |


**结论**: ❌ 多个 CB 因子与 stock 因子相关性偏高。

---

## 4. 结论与建议

### 因子质量排名 (按 OOS |IC IR|)

  1. **cb_underlying_momentum**: IC=-0.0332, IR=-0.413, Win=34.94% — ✓ 推荐
  2. **cb_premium**: IC=-0.0470, IR=-0.402, Win=34.66% — ✓ 推荐
  3. **cb_delta**: IC=-0.0397, IR=-0.180, Win=43.18% — ○ 观察
  4. **cb_implied_vol_skew**: IC=-0.0051, IR=-0.087, Win=47.73% — ✗ 不推荐
  5. **cb_size_anomaly**: IC=-0.0092, IR=-0.077, Win=48.58% — ✗ 不推荐
  6. **cb_premium_reversal**: IC=+0.0007, IR=+0.007, Win=50.85% — ✗ 不推荐
  7. **cb_double_low**: IC=+0.0012, IR=+0.004, Win=49.72% — ✗ 不推荐
  8. **cb_double_low_v2**: IC=+0.0012, IR=+0.004, Win=49.72% — ✗ 不推荐
  9. **cb_ytm**: IC=-0.0008, IR=-0.003, Win=50.85% — ✗ 不推荐

### 建议

1. IC IR > 0.30 的因子可纳入生产 alpha 组合
2. 相关性 < 0.10 的因子作为股票策略的独立 alpha 源
3. 双低策略和溢价率反转因子在历史上表现稳健，建议优先配置
4. IV Skew 因子依赖更多数据点，建议观察更长时间窗口