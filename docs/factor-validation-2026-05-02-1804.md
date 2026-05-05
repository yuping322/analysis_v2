# 因子随机抽样验证报告

- **执行时间**: 2026-05-02 18:04
- **随机种子**: 42
- **日期范围**: 2025-01-01 ~ 2026-04-25
- **抽样交易日**: 2025-01-20, 2025-04-01, 2025-08-01
- **抽样因子数**: 60 个不同因子
- **总验证次数**: 60

---

## 一、抽样统计

| 指标 | 值 |
|------|----|
| 总验证次数 | 60 |
| 通过 | 60 (100.0%) |
| 失败 | 0 (0.0%) |
| P0 (崩溃) | 0 |
| P1 (数值错误) | 0 |
| P2 (边界未处理) | 0 |
| 疑似系统性 bug | 0 |

### 1.1 各类别通过率

| 类别 | 通过 | 失败 | 通过率 |
|------|------|------|--------|
| alpha101 | 3 | 0 | 100.0% |
| alpha191 | 3 | 0 | 100.0% |
| analyst | 2 | 0 | 100.0% |
| barra | 3 | 0 | 100.0% |
| candlestick | 3 | 0 | 100.0% |
| custom | 3 | 0 | 100.0% |
| financial | 3 | 0 | 100.0% |
| growth | 3 | 0 | 100.0% |
| gs_quant | 3 | 0 | 100.0% |
| intraday | 3 | 0 | 100.0% |
| momentum | 3 | 0 | 100.0% |
| money_flow | 3 | 0 | 100.0% |
| multi_factor | 1 | 0 | 100.0% |
| northbound | 3 | 0 | 100.0% |
| price_position | 3 | 0 | 100.0% |
| qlib | 3 | 0 | 100.0% |
| quality | 3 | 0 | 100.0% |
| return_derived | 3 | 0 | 100.0% |
| risk_factors | 3 | 0 | 100.0% |
| sentiment | 3 | 0 | 100.0% |
| technical | 2 | 0 | 100.0% |
| trend_efficiency | 1 | 0 | 100.0% |

### 1.2 错误类型分布

| 错误类型 | 次数 |
|----------|------|

### 1.3 抽样清单

**2025-01-20** (20 factors)

  1. `alpha101_032` (alpha101)
  2. `alpha191_058` (alpha191)
  3. `analyst_eps_growth` (analyst)
  4. `growth` (barra)
  5. `body_ratio` (candlestick)
  6. `score` (custom)
  7. `roa_ttm` (financial)
  8. `np_parent_growth` (growth)
  9. `gs_kurtosis` (gs_quant)
  10. `abs_return_autocorr` (intraday)
  11. `aroon_up_25` (momentum)
  12. `cmf_20` (money_flow)
  13. `combined_factor` (multi_factor)
  14. `north_flow_ratio` (northbound)
  15. `percentile_60` (price_position)
  16. `qlib_alpha360_IMXD20` (qlib)
  17. `DSRI` (quality)
  18. `reversal_10` (return_derived)
  19. `variance_20` (risk_factors)
  20. `vdiff` (sentiment)

**2025-04-01** (20 factors)

  1. `alpha101_085` (alpha101)
  2. `alpha191_181` (alpha191)
  3. `analyst_consensus_strength` (analyst)
  4. `cumulative_range` (barra)
  5. `high_low_ratio` (candlestick)
  6. `zscore_slope` (custom)
  7. `accounts_payable_turnover_days` (financial)
  8. `revenue_growth` (growth)
  9. `gs_rolling_returns` (gs_quant)
  10. `volatility_clustering` (intraday)
  11. `bear_power` (momentum)
  12. `vwma_20` (money_flow)
  13. `north_net_inflow` (northbound)
  14. `distance_to_high_20` (price_position)
  15. `qlib_alpha158_VSUMN10` (qlib)
  16. `adjusted_profit_to_total_profit` (quality)
  17. `log_return_1` (return_derived)
  18. `skewness_60` (risk_factors)
  19. `arbr` (sentiment)
  20. `vwap` (technical)

**2025-08-01** (20 factors)

  1. `alpha101_046` (alpha101)
  2. `alpha191_156` (alpha191)
  3. `liquidity_barra` (barra)
  4. `upper_shadow_ratio` (candlestick)
  5. `zscore` (custom)
  6. `roe` (financial)
  7. `earnings_growth` (growth)
  8. `gs_rolling_sortino` (gs_quant)
  9. `realized_variance` (intraday)
  10. `plrc_24` (momentum)
  11. `price_vwma_ratio` (money_flow)
  12. `north_stock_flow` (northbound)
  13. `distance_to_low_20` (price_position)
  14. `qlib_alpha158_STD5` (qlib)
  15. `MLEV` (quality)
  16. `price_change_1` (return_derived)
  17. `variance_120` (risk_factors)
  18. `average_turnover_120d` (sentiment)
  19. `aroon_down` (technical)
  20. `efficiency_ratio_20` (trend_efficiency)

---

## 二、失败因子详情 (0 次失败)

所有因子验证通过，未发现失败案例。

---

## 三、共性问题

未发现共性问题。

---

## 四、修复建议

所有因子验证通过，无需修复。建议保持当前测试覆盖度。

---

*报告由自动验证脚本生成，随机种子: 42*