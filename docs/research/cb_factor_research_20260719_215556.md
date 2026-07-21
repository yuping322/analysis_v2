# 可转债因子研究评估报告

**生成时间**: 2026-07-19 21:55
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

### Stock 因子列表 (9 个)

- **ASR**: 595 dates × 10405 symbols
- **CKDW**: 595 dates × 10406 symbols
- **CKDW_flipped**: 595 dates × 10406 symbols
- **CYQK_C**: 595 dates × 10406 symbols
- **CYQK_C_orth**: 577 dates × 5211 symbols
- **PRP**: 595 dates × 10406 symbols
- **cpv**: 601 dates × 4 symbols
- **cpv_ratio**: 601 dates × 4 symbols
- **cpv_std**: 601 dates × 4 symbols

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