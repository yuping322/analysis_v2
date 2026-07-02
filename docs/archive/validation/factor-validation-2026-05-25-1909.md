# 因子随机抽样验证报告

**执行时间:** 2026-05-25 19:09:25

**随机种子:** 42

**执行环境:** 轻量级验证（代码分析）

> 注意：由于环境限制（磁盘空间不足），本次验证采用代码分析方式，未执行实际因子计算。

## 执行摘要

- **因子模块数量:** 49
- **含因子的模块:** 32
- **总因子数量:** 601
- **抽样因子数:** 20
- **测试标的:** 000001.XSHE
- **测试日期:** 3个随机交易日（2025-01-01 ~ 2026-04-25范围）

## 按分类统计

| 分类 | 因子数量 | 模块 |
|------|----------|------|
| qlib_alpha | 292 | 1 |
| technical | 52 | 1 |
| financials | 38 | 1 |
| guosheng | 25 | 1 |
| momentum | 24 | 1 |
| volume | 23 | 1 |
| news_factors | 14 | 1 |
| risk | 12 | 1 |
| barra | 11 | 1 |
| sentiment | 11 | 1 |
| volatility_extended | 9 | 1 |
| style_value | 8 | 1 |
| return_derived | 7 | 1 |
| intraday_volatility | 6 | 1 |
| macro | 6 | 1 |
| money_flow | 6 | 1 |
| price_position | 6 | 1 |
| candlestick | 5 | 1 |
| custom | 5 | 1 |
| events | 5 | 1 |
| intraday_price_volume | 5 | 1 |
| intraday_autocorr | 4 | 1 |
| intraday_distribution | 4 | 1 |
| intraday_pattern | 4 | 1 |
| northbound | 4 | 1 |
| style_quality | 3 | 1 |
| trend_efficiency | 3 | 1 |
| gs_quant_factors | 2 | 1 |
| macro_beta | 2 | 1 |
| news_sentiment_factor | 2 | 1 |
| volume_extended | 2 | 1 |
| intraday | 1 | 1 |
| ai_gen_factors | 0 | 1 |
| analyst | 0 | 1 |
| batch_compute | 0 | 1 |
| champion_factors | 0 | 1 |
| commercial_bridge | 0 | 1 |
| compound | 0 | 1 |
| cross_sectional | 0 | 1 |
| factor_doc_tool | 0 | 1 |
| industry | 0 | 1 |
| intraday_utils | 0 | 1 |
| macro_base | 0 | 1 |
| qlib_factors | 0 | 1 |
| signal_factors | 0 | 1 |
| size_derived | 0 | 1 |
| stat_factors | 0 | 1 |
| style_growth | 0 | 1 |
| technical_talib | 0 | 1 |

## 代码质量检查

### 发现的问题类型

| 问题类型 | 出现次数 | 说明 |
|----------|----------|------|
| uses_numba | 2 | 依赖 Numba（可能未安装） |
| has_not_implemented | 1 | 包含 NotImplementedError |

## 抽样因子列表

| # | 因子名称 | 分类 | 状态 |
|---|----------|------|------|
| 1 | non_linear_size | barra | 待验证 |
| 2 | upper_shadow_ratio | candlestick | 待验证 |
| 3 | combined_factor | custom | 待验证 |
| 4 | pledge_risk_score | events | 待验证 |
| 5 | sale_expense_ttm | financials | 待验证 |
| 6 | gs_rolling_sortino | gs_quant_factors | 待验证 |
| 7 | fcffp | guosheng | 待验证 |
| 8 | intraday_skewness | intraday | 待验证 |
| 9 | volatility_clustering | intraday_autocorr | 待验证 |
| 10 | tail_ratio | intraday_distribution | 待验证 |
| 11 | closing_return | intraday_pattern | 待验证 |
| 12 | volume_skewness | intraday_price_volume | 待验证 |
| 13 | jump_indicator | intraday_volatility | 待验证 |
| 14 | growth_regime | macro | 待验证 |
| 15 | oil_beta | macro_beta | 待验证 |
| 16 | cr_20 | momentum | 待验证 |
| 17 | price_vwma_ratio | money_flow | 待验证 |
| 18 | news_heat_rank | news_factors | 待验证 |
| 19 | news_sentiment_raw | news_sentiment_factor | 待验证 |
| 20 | north_momentum | northbound | 待验证 |

## 覆盖率分析

| 分类 | 覆盖率 | 说明 |
|------|--------|------|
| ai_gen_factors | - | 无因子 |
| analyst | - | 无因子 |
| barra | 已覆盖 | 11 个因子 |
| batch_compute | - | 无因子 |
| candlestick | 已覆盖 | 5 个因子 |
| champion_factors | - | 无因子 |
| commercial_bridge | - | 无因子 |
| compound | - | 无因子 |
| cross_sectional | - | 无因子 |
| custom | 已覆盖 | 5 个因子 |
| events | 已覆盖 | 5 个因子 |
| factor_doc_tool | - | 无因子 |
| financials | 已覆盖 | 38 个因子 |
| gs_quant_factors | 已覆盖 | 2 个因子 |
| guosheng | 已覆盖 | 25 个因子 |
| industry | - | 无因子 |
| intraday | 已覆盖 | 1 个因子 |
| intraday_autocorr | 已覆盖 | 4 个因子 |
| intraday_distribution | 已覆盖 | 4 个因子 |
| intraday_pattern | 已覆盖 | 4 个因子 |
| intraday_price_volume | 已覆盖 | 5 个因子 |
| intraday_utils | - | 无因子 |
| intraday_volatility | 已覆盖 | 6 个因子 |
| macro | 已覆盖 | 6 个因子 |
| macro_base | - | 无因子 |
| macro_beta | 已覆盖 | 2 个因子 |
| momentum | 已覆盖 | 24 个因子 |
| money_flow | 已覆盖 | 6 个因子 |
| news_factors | 已覆盖 | 14 个因子 |
| news_sentiment_factor | 已覆盖 | 2 个因子 |
| northbound | 已覆盖 | 4 个因子 |
| price_position | 未覆盖 | 6 个因子 |
| qlib_alpha | 未覆盖 | 292 个因子 |
| qlib_factors | - | 无因子 |
| return_derived | 未覆盖 | 7 个因子 |
| risk | 未覆盖 | 12 个因子 |
| sentiment | 未覆盖 | 11 个因子 |
| signal_factors | - | 无因子 |
| size_derived | - | 无因子 |
| stat_factors | - | 无因子 |
| style_growth | - | 无因子 |
| style_quality | 未覆盖 | 3 个因子 |
| style_value | 未覆盖 | 8 个因子 |
| technical | 未覆盖 | 52 个因子 |
| technical_talib | - | 无因子 |
| trend_efficiency | 未覆盖 | 3 个因子 |
| volatility_extended | 未覆盖 | 9 个因子 |
| volume | 未覆盖 | 23 个因子 |
| volume_extended | 未覆盖 | 2 个因子 |

## 模块详情

### qlib_alpha.py

- **分类:** qlib_alpha
- **因子数量:** 292
- **代码行数:** 12739
- **因子示例:** alpha101_001, alpha101_002, alpha101_003, alpha101_004, alpha101_006 (和其他 287 个)

### technical.py

- **分类:** technical
- **因子数量:** 52
- **代码行数:** 2019
- **因子示例:** ma_5, ma_10, ma_20, ma_60, ma_120 (和其他 47 个)

### financials.py

- **分类:** financials
- **因子数量:** 38
- **代码行数:** 7287
- **因子示例:** OperateNetIncome, PEG, adjusted_profit, capital_reserve_fund_per_share, cash_flow_to_price_ratio (和其他 33 个)

### guosheng.py

- **分类:** guosheng
- **因子数量:** 25
- **代码行数:** 2066
- **因子示例:** yoy_bps, yoy_orps, yoy_eps, yoy_orps_q, yoy_eps_q (和其他 20 个)

### momentum.py

- **分类:** momentum
- **因子数量:** 24
- **代码行数:** 1021
- **问题:** has_not_implemented
- **因子示例:** aroon_up_25, aroon_down_25, mass, rank_1m, cci_10 (和其他 19 个)

### volume.py

- **分类:** volume
- **因子数量:** 23
- **代码行数:** 746
- **因子示例:** vol_5, vol_10, vol_20, vol_60, vol_120 (和其他 18 个)

### news_factors.py

- **分类:** news_factors
- **因子数量:** 14
- **代码行数:** 865
- **因子示例:** news_sentiment_trend, news_volume, news_burst_intensity, news_heat_rank, analyst_rating_score (和其他 9 个)

### risk.py

- **分类:** risk
- **因子数量:** 12
- **代码行数:** 1528
- **因子示例:** sharpe_ratio_20, sharpe_ratio_60, sharpe_ratio_120, variance_20, variance_60 (和其他 7 个)

### barra.py

- **分类:** barra
- **因子数量:** 11
- **代码行数:** 1533
- **因子示例:** beta, beta_raw, momentum, cumulative_range, historical_sigma (和其他 6 个)

### sentiment.py

- **分类:** sentiment
- **因子数量:** 11
- **代码行数:** 810
- **因子示例:** ar, a_arbr, br, turnover_volatility, psy (和其他 6 个)

### volatility_extended.py

- **分类:** volatility_extended
- **因子数量:** 9
- **代码行数:** 391
- **因子示例:** atr_norm, parkinson_vol_20, garman_klass_vol_20, downside_risk, var_95_20 (和其他 4 个)

### style_value.py

- **分类:** style_value
- **因子数量:** 8
- **代码行数:** 848
- **因子示例:** market_cap, pe_ratio, pb_ratio, ps_ratio, pcf_ratio (和其他 3 个)

### return_derived.py

- **分类:** return_derived
- **因子数量:** 7
- **代码行数:** 250
- **因子示例:** log_return_1, log_return_5, price_change_1, price_change_5, reversal_10 (和其他 2 个)

### intraday_volatility.py

- **分类:** intraday_volatility
- **因子数量:** 6
- **代码行数:** 342
- **因子示例:** realized_variance, bipower_variation, jump_indicator, jump_ratio, quantile_volatility (和其他 1 个)

### macro.py

- **分类:** macro
- **因子数量:** 6
- **代码行数:** 753
- **因子示例:** growth_regime, inflation_regime, liquidity_regime, cycle_phase, macro_stress_index (和其他 1 个)

### money_flow.py

- **分类:** money_flow
- **因子数量:** 6
- **代码行数:** 205
- **因子示例:** cmf_20, force_index, force_index_ma, vwma_20, price_vwma_ratio (和其他 1 个)

### price_position.py

- **分类:** price_position
- **因子数量:** 6
- **代码行数:** 223
- **因子示例:** percentile_20, percentile_60, distance_to_high_20, distance_to_low_20, breakout_strength_20 (和其他 1 个)

### candlestick.py

- **分类:** candlestick
- **因子数量:** 5
- **代码行数:** 214
- **因子示例:** body_ratio, upper_shadow_ratio, lower_shadow_ratio, high_low_ratio, close_open_ratio

### custom.py

- **分类:** custom
- **因子数量:** 5
- **代码行数:** 629
- **因子示例:** zscore, zscore_slope, score, combined_factor, factor_momentum

### events.py

- **分类:** events
- **因子数量:** 5
- **代码行数:** 512
- **因子示例:** pledge_risk_score, restricted_unlock_impact, performance_surprise, repurchase_intensity, audit_opinion_score

### intraday_price_volume.py

- **分类:** intraday_price_volume
- **因子数量:** 5
- **代码行数:** 315
- **因子示例:** vwap_deviation, price_impact, intraday_turnover, volume_skewness, volume_kurtosis

### intraday_autocorr.py

- **分类:** intraday_autocorr
- **因子数量:** 4
- **代码行数:** 356
- **因子示例:** return_autocorr, volatility_clustering, half_life, open_to_high_low

### intraday_distribution.py

- **分类:** intraday_distribution
- **因子数量:** 4
- **代码行数:** 244
- **因子示例:** intraday_kurtosis, return_range_ratio, up_down_ratio, tail_ratio

### intraday_pattern.py

- **分类:** intraday_pattern
- **因子数量:** 4
- **代码行数:** 253
- **因子示例:** opening_return, closing_return, intraday_reversal, midday_return

### northbound.py

- **分类:** northbound
- **因子数量:** 4
- **代码行数:** 294
- **因子示例:** north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow

### style_quality.py

- **分类:** style_quality
- **因子数量:** 3
- **代码行数:** 5804
- **因子示例:** OperatingCycle, ROAEBITTTM, liquidity

### trend_efficiency.py

- **分类:** trend_efficiency
- **因子数量:** 3
- **代码行数:** 228
- **问题:** uses_numba
- **因子示例:** efficiency_ratio_20, kama_ratio_20, ma_multi_align

### gs_quant_factors.py

- **分类:** gs_quant_factors
- **因子数量:** 2
- **代码行数:** 816
- **因子示例:** gs_rolling_sharpe, gs_rolling_sortino

### macro_beta.py

- **分类:** macro_beta
- **因子数量:** 2
- **代码行数:** 332
- **因子示例:** oil_beta, fx_beta

### news_sentiment_factor.py

- **分类:** news_sentiment_factor
- **因子数量:** 2
- **代码行数:** 177
- **因子示例:** news_sentiment_score, news_sentiment_raw

### volume_extended.py

- **分类:** volume_extended
- **因子数量:** 2
- **代码行数:** 79
- **因子示例:** volume_zscore_20, volume_ma_ratio

### intraday.py

- **分类:** intraday
- **因子数量:** 1
- **代码行数:** 115
- **因子示例:** intraday_skewness

### ai_gen_factors.py

- **分类:** ai_gen_factors
- **因子数量:** 0
- **代码行数:** 377

### analyst.py

- **分类:** analyst
- **因子数量:** 0
- **代码行数:** 219

### batch_compute.py

- **分类:** batch_compute
- **因子数量:** 0
- **代码行数:** 1280
- **问题:** uses_numba

### champion_factors.py

- **分类:** champion_factors
- **因子数量:** 0
- **代码行数:** 141

### commercial_bridge.py

- **分类:** commercial_bridge
- **因子数量:** 0
- **代码行数:** 870

### compound.py

- **分类:** compound
- **因子数量:** 0
- **代码行数:** 547

### cross_sectional.py

- **分类:** cross_sectional
- **因子数量:** 0
- **代码行数:** 47

### factor_doc_tool.py

- **分类:** factor_doc_tool
- **因子数量:** 0
- **代码行数:** 302

### industry.py

- **分类:** industry
- **因子数量:** 0
- **代码行数:** 444

### intraday_utils.py

- **分类:** intraday_utils
- **因子数量:** 0
- **代码行数:** 15

### macro_base.py

- **分类:** macro_base
- **因子数量:** 0
- **代码行数:** 187

### qlib_factors.py

- **分类:** qlib_factors
- **因子数量:** 0
- **代码行数:** 507

### signal_factors.py

- **分类:** signal_factors
- **因子数量:** 0
- **代码行数:** 253

### size_derived.py

- **分类:** size_derived
- **因子数量:** 0
- **代码行数:** 132

### stat_factors.py

- **分类:** stat_factors
- **因子数量:** 0
- **代码行数:** 193

### style_growth.py

- **分类:** style_growth
- **因子数量:** 0
- **代码行数:** 256

### technical_talib.py

- **分类:** technical_talib
- **因子数量:** 0
- **代码行数:** 1365

---

*报告自动生成 - 因子随机抽样验证*
