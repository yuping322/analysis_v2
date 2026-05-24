# 因子随机抽样验证报告

**执行时间**: 2026-05-23 21:06:22
**测试标的**: 000001.XSHE
**测试日期**: ['2024-12-20', '2024-11-15', '2024-10-10']
**随机种子**: 42

## 1. 执行环境

- Python 版本: 3.10.12
- 分析库路径: /tmp/analysis_repo
- 总因子数: 471
- 类别数: 32
- 抽样数量: 20

## 2. 抽样计划

按类别分层抽样，随机种子 42：

| 类别 | 抽样因子 |
|------|---------|

| barra | historical_sigma, profitability |
| financials | net_operate_cash_flow_ttm, long_term_predicted_earnings_growth |
| guosheng | current_ratio, safexp_operrev |
| momentum | bear_power, cr_20 |
| news_factors | contract_amount_impact, insider_sell_intensity |
| risk | variance_120, sharpe_ratio_20 |
| sentiment | vr, turnover_volatility |
| style_quality | fixed_assets_turnover_rate, fixed_asset_ratio |
| technical | rsi_14, boll_down |
| volume | vol_20, davol_20 |

## 3. 验证方法说明

由于环境限制（磁盘空间不足，无法安装 duckdb），本次验证采用静态分析方法：
通过正则表达式扫描 `analysis_v2/factors/*.py` 文件中的 `@FactorRegistry.register` 装饰器，
统计各类别因子数量和覆盖率。

## 4. 验证结果统计

| 状态 | 数量 | 说明 |
|------|------|------|
| N/A | - | 静态分析模式，未执行实际计算 |

**总测试数**: 20 (静态分析)
**通过率**: N/A

## 5. 覆盖率分析

| 类别 | 抽样数 | 总数 | 覆盖率 |
|------|--------|------|--------|
| risk | 2 | 12 | 16.7% |
| sentiment | 2 | 14 | 14.3% |
| news_factors | 2 | 14 | 14.3% |
| barra | 2 | 14 | 14.3% |
| volume | 2 | 23 | 8.7% |
| momentum | 2 | 25 | 8.0% |
| technical | 2 | 53 | 3.8% |
| guosheng | 2 | 59 | 3.4% |
| style_quality | 2 | 66 | 3.0% |
| financials | 2 | 82 | 2.4% |
| style_growth | 0 | 3 | 0.0% |
| style_value | 0 | 10 | 0.0% |
| intraday_distribution | 0 | 4 | 0.0% |
| return_derived | 0 | 7 | 0.0% |
| candlestick | 0 | 6 | 0.0% |
| custom | 0 | 5 | 0.0% |
| intraday_price_volume | 0 | 6 | 0.0% |
| news_sentiment_factor | 0 | 2 | 0.0% |
| size_derived | 0 | 4 | 0.0% |
| volatility_extended | 0 | 9 | 0.0% |
| intraday_volatility | 0 | 6 | 0.0% |
| intraday | 0 | 2 | 0.0% |
| intraday_autocorr | 0 | 6 | 0.0% |
| gs_quant_factors | 0 | 2 | 0.0% |
| volume_extended | 0 | 2 | 0.0% |
| analyst | 0 | 2 | 0.0% |
| intraday_pattern | 0 | 4 | 0.0% |
| northbound | 0 | 4 | 0.0% |
| events | 0 | 7 | 0.0% |
| macro | 0 | 6 | 0.0% |
| money_flow | 0 | 6 | 0.0% |
| price_position | 0 | 6 | 0.0% |

## 6. 各类别因子列表

**analyst** (2 个因子):
analyst_eps_growth, analyst_consensus_strength

**barra** (15 个因子):
beta, beta_raw, momentum, residual_volatility, cumulative_range, historical_sigma, liquidity_barra, earnings_yield, book_to_price, size, non_linear_size, profitability, growth, leverage, relative_strength

**candlestick** (6 个因子):
body_ratio, upper_shadow_ratio, lower_shadow_ratio, close_location_value, high_low_ratio, close_open_ratio

**custom** (5 个因子):
zscore, zscore_slope, score, combined_factor, factor_momentum

**events** (7 个因子):
shareholder_count_change, dividend_yield_trailing, pledge_risk_score, restricted_unlock_impact, performance_surprise, repurchase_intensity, audit_opinion_score

**financials** (83 个因子):
OperateNetIncome, PEG, account_receivable_turnover, accounts_payable_turnover_days, adjusted_profit, adjusted_profit_per_share, administration_expense_ttm, asset_impairment_loss_ttm, capital_reserve_fund_per_share, cash_and_equivalents_per_share, cash_flow_to_price_ratio, cashflow_per_share_ttm, ebit, ebitda, eps, eps_ttm, financial_assets, financial_expense_ttm, financial_liability, financing_cash_growth_rate ... (+63 more)

**gs_quant_factors** (2 个因子):
gs_rolling_sharpe, gs_rolling_sortino

**guosheng** (57 个因子):
current_ratio, amt_1m_3m, ln_volume_mean_1m, return_max_1m, debt_asset_ratio, dividend_yield_ratio, bp, ep, cfp, sp, roe, roa, roic, yoy_total_assets, yoy_np, yoy_or, yoy_op, yoy_bps, yoy_orps, yoy_eps ... (+37 more)

**intraday** (2 个因子):
realized_volatility, intraday_skewness

**intraday_autocorr** (6 个因子):
return_autocorr, abs_return_autocorr, volatility_clustering, half_life, intraday_high_low_ratio, open_to_high_low

**intraday_distribution** (4 个因子):
intraday_kurtosis, return_range_ratio, up_down_ratio, tail_ratio

**intraday_pattern** (4 个因子):
opening_return, closing_return, intraday_reversal, midday_return

**intraday_price_volume** (6 个因子):
vwap_deviation, price_impact, amihud_illiquidity, intraday_turnover, volume_skewness, volume_kurtosis

**intraday_volatility** (6 个因子):
realized_variance, bipower_variation, jump_indicator, jump_ratio, quantile_volatility, intermittency

**macro** (6 个因子):
growth_regime, inflation_regime, liquidity_regime, cycle_phase, macro_stress_index, shibor_beta

**momentum** (25 个因子):
aroon_up_25, aroon_down_25, mass, rank_1m, cci_10, cci_15, cci_20, cci_88, cr_20, bbic, bear_power, bull_power, fifty_two_week_close_rank, price_1m, price_3m, price_1y, plrc_6, plrc_12, plrc_24, single_day_vpt ... (+5 more)

**money_flow** (6 个因子):
cmf_20, force_index, force_index_ma, vwma_20, price_vwma_ratio, obv_slope

**news_factors** (14 个因子):
news_sentiment_trend, news_volume, news_burst_intensity, news_heat_rank, analyst_rating_score, analyst_rating_change, analyst_attention, insider_buy_intensity, insider_sell_intensity, insider_net_ratio, contract_amount_impact, announcement_count, qa_sentiment, policy_exposure

**news_sentiment_factor** (2 个因子):
news_sentiment_score, news_sentiment_raw

**northbound** (4 个因子):
north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow

**price_position** (6 个因子):
percentile_20, percentile_60, distance_to_high_20, distance_to_low_20, breakout_strength_20, max_drawdown_20

**return_derived** (7 个因子):
log_return_1, log_return_5, price_change_1, price_change_5, reversal_10, momentum_acceleration, price_momentum_strength

**risk** (12 个因子):
sharpe_ratio_20, sharpe_ratio_60, sharpe_ratio_120, variance_20, variance_60, variance_120, skewness_20, skewness_60, skewness_120, kurtosis_20, kurtosis_60, kurtosis_120

**sentiment** (14 个因子):
ar, a_arbr, average_turnover_120d, average_turnover_20d, average_turnover_60d, br, turnover_volatility, psy, vr, wvad, mawvad, vdiff, vdea, vmacd

**size_derived** (2 个因子):
cube_of_size, non_linear_size

**style_growth** (3 个因子):
np_parent_growth, revenue_growth, earnings_growth

**style_quality** (67 个因子):
ACCA, degm_ttm, degm_ttm_8y, DSRI, GMI, LVGI, MLEV, OperatingCycle, ROAEBITTTM, SGAI, SGI, account_receivable_turnover_days, quality_accounts_payable_turnover_days, accounts_payable_turnover_rate, adjusted_profit_to_total_profit, admin_expense_rate, cash_rate_of_sales, cash_to_current_liability, cfo_to_ev, current_asset_turnover_rate ... (+47 more)

**style_value** (11 个因子):
market_cap, circulating_market_cap, pe_ratio, pb_ratio, ps_ratio, pcf_ratio, turnover_ratio, capitalization, circulating_cap, natural_log_of_market_cap, cube_of_size

**technical** (53 个因子):
ma_5, ma_10, ma_20, ma_60, ma_120, a_ema_5, ema_12, ema_10, ema_20, ema_26, macd, rsi_6, rsi_14, kdj, boll, atr_14, aroon_down, MAC5, MAC10, MAC20 ... (+33 more)

**volatility_extended** (9 个因子):
atr_norm, parkinson_vol_20, garman_klass_vol_20, downside_risk, var_95_20, volatility_20, volatility_60, volatility_120, volatility_250

**volume** (23 个因子):
vol_5, vol_10, vol_20, vol_60, vol_120, vol_240, davol_5, davol_10, davol_20, a_vstd_10, a_vstd_20, a_vroc_6, vroc_12, vema_5, vema_10, vema_12, vema_26, vosc, tvma_6, tvma_20 ... (+3 more)

**volume_extended** (2 个因子):
volume_zscore_20, volume_ma_ratio


## 7. 抽样因子详细列表

1. **net_operate_cash_flow_ttm** (类别: financials)
2. **long_term_predicted_earnings_growth** (类别: financials)
3. **fixed_assets_turnover_rate** (类别: style_quality)
4. **fixed_asset_ratio** (类别: style_quality)
5. **current_ratio** (类别: guosheng)
6. **safexp_operrev** (类别: guosheng)
7. **rsi_14** (类别: technical)
8. **boll_down** (类别: technical)
9. **bear_power** (类别: momentum)
10. **cr_20** (类别: momentum)
11. **vol_20** (类别: volume)
12. **davol_20** (类别: volume)
13. **historical_sigma** (类别: barra)
14. **profitability** (类别: barra)
15. **vr** (类别: sentiment)
16. **turnover_volatility** (类别: sentiment)
17. **contract_amount_impact** (类别: news_factors)
18. **insider_sell_intensity** (类别: news_factors)
19. **variance_120** (类别: risk)
20. **sharpe_ratio_20** (类别: risk)

## 8. 已知问题

由于环境限制，本次验证报告仅提供静态分析结果：

- **磁盘空间不足**：根分区使用率 100%，无法安装 Python 包
- **模块依赖**：因子计算依赖 `duckdb` 等包，当前环境无法满足
- **建议**：在有完整依赖环境的机器上执行完整验证

---

*报告自动生成于 2026-05-23 21:06:22*
*验证方法：静态分析（因子注册表装饰器扫描）*
