# 因子随机抽样验证报告

- **执行时间**: 2026-05-04 22:29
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
| signal | 2 | 0 | 100.0% |
| technical | 1 | 0 | 100.0% |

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
  20. `vmacd` (sentiment)

**2025-04-01** (20 factors)

  1. `alpha101_029` (alpha101)
  2. `alpha191_116` (alpha191)
  3. `analyst_consensus_strength` (analyst)
  4. `beta` (barra)
  5. `lower_shadow_ratio` (candlestick)
  6. `zscore_slope` (custom)
  7. `net_operate_cashflow_growth_rate` (financial)
  8. `earnings_growth` (growth)
  9. `gs_omega_ratio` (gs_quant)
  10. `quantile_volatility` (intraday)
  11. `trix_10` (momentum)
  12. `vwma_20` (money_flow)
  13. `north_net_inflow` (northbound)
  14. `percentile_20` (price_position)
  15. `qlib_alpha360_CLOSE0` (qlib)
  16. `accounts_payable_turnover_rate` (quality)
  17. `price_change_1` (return_derived)
  18. `skewness_20` (risk_factors)
  19. `wvad` (sentiment)
  20. `signal_bias_extreme` (signal)

**2025-08-01** (20 factors)

  1. `alpha101_009` (alpha101)
  2. `alpha191_189` (alpha191)
  3. `size` (barra)
  4. `upper_shadow_ratio` (candlestick)
  5. `zscore` (custom)
  6. `cash_and_equivalents_per_share` (financial)
  7. `revenue_growth` (growth)
  8. `gs_cumulative_returns` (gs_quant)
  9. `midday_return` (intraday)
  10. `bull_power` (momentum)
  11. `force_index_ma` (money_flow)
  12. `north_momentum` (northbound)
  13. `distance_to_high_20` (price_position)
  14. `qlib_alpha158_CNTP10` (qlib)
  15. `long_debt_to_asset_ratio` (quality)
  16. `log_return_1` (return_derived)
  17. `variance_60` (risk_factors)
  18. `news_sentiment_raw` (sentiment)
  19. `signal_rsi_ob_os` (signal)
  20. `roc_6` (technical)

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