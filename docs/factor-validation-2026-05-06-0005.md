# 因子随机抽样验证报告

- **执行时间:** 2026-05-06 00:05:40
- **随机种子:** 42
- **因子模块数量:** 38
- **估计总因子数:** 953
- **抽样因子数:** 20

## 按类别统计

| 类别 | 估计因子数量 |
|------|--------------|
| analyst | 2 |
| barra | 5 |
| candlestick | 6 |
| custom | 5 |
| events | 2 |
| financials | 64 |
| gs_quant_factors | 25 |
| intraday | 2 |
| intraday_autocorr | 6 |
| intraday_distribution | 4 |
| intraday_pattern | 4 |
| intraday_price_volume | 6 |
| intraday_volatility | 6 |
| macro | 1 |
| momentum | 24 |
| money_flow | 6 |
| news_sentiment_factor | 2 |
| northbound | 4 |
| price_position | 6 |
| qlib_alpha | 584 |
| return_derived | 7 |
| risk | 12 |
| sentiment | 16 |
| style_quality | 3 |
| style_value | 11 |
| technical | 50 |
| technical_talib | 53 |
| trend_efficiency | 3 |
| volatility_extended | 9 |
| volume | 23 |
| volume_extended | 2 |

## 抽样因子列表

| 因子名称 | 分类 | 状态 |
|----------|------|------|
| alpha191_184 | qlib_alpha | ✓ 已注册 |
| amihud_illiquidity | intraday_price_volume | ✓ 已注册 |
| aroon_up_25 | momentum | ✓ 已注册 |
| beta | barra | ✓ 已注册 |
| bipower_variation | intraday_volatility | ✓ 已注册 |
| body_ratio | candlestick | ✓ 已注册 |
| breakout_strength_20 | price_position | ✓ 已注册 |
| closing_return | intraday_pattern | ✓ 已注册 |
| cmf_20 | money_flow | ✓ 已注册 |
| gs_es_historical | gs_quant_factors | ✓ 已注册 |
| inc_total_revenue_yoy | financials | ✓ 已注册 |
| intraday_kurtosis | intraday_distribution | ✓ 已注册 |
| kama_ratio_20 | trend_efficiency | ✓ 已注册 |
| news_sentiment_raw | news_sentiment_factor | ✓ 已注册 |
| shibor_beta | macro | ✓ 已注册 |
| talib_AD | technical_talib | ✓ 已注册 |
| turnover_ratio | style_value | ✓ 已注册 |
| var_95_20 | volatility_extended | ✓ 已注册 |
| volume_zscore_20 | volume_extended | ✓ 已注册 |
| wvad | sentiment | ✓ 已注册 |

## 模块详情

### ai_gen_factors.py

- **分类:** ai_gen_factors
- **估计因子数量:** 0
- **代码行数:** 258

### analyst.py

- **分类:** analyst
- **估计因子数量:** 2
- **代码行数:** 84
- **因子列表:** analyst_eps_growth, analyst_consensus_strength

### barra.py

- **分类:** barra
- **估计因子数量:** 5
- **代码行数:** 783
- **因子列表:** beta, momentum, size, growth, leverage

### batch_compute.py

- **分类:** batch_compute
- **估计因子数量:** 0
- **代码行数:** 581

### candlestick.py

- **分类:** candlestick
- **估计因子数量:** 6
- **代码行数:** 121
- **因子列表:** body_ratio, upper_shadow_ratio, lower_shadow_ratio, close_location_value, high_low_ratio, close_open_ratio

### custom.py

- **分类:** custom
- **估计因子数量:** 5
- **代码行数:** 412
- **因子列表:** zscore, zscore_slope, score, combined_factor, factor_momentum

### events.py

- **分类:** events
- **估计因子数量:** 2
- **代码行数:** 86
- **因子列表:** shareholder_count_change, dividend_yield_trailing

### financials.py

- **分类:** financials
- **估计因子数量:** 64
- **代码行数:** 3383
- **因子列表:** OperateNetIncome, PEG, adjusted_profit, adjusted_profit_per_share, capital_reserve_fund_per_share, cash_and_equivalents_per_share, cash_flow_to_price_ratio, cashflow_per_share_ttm
  (和其他 56 个因子)

### gs_quant_factors.py

- **分类:** gs_quant_factors
- **估计因子数量:** 25
- **代码行数:** 194
- **因子列表:** gs_sharpe_ratio, gs_sortino_ratio, gs_calmar_ratio, gs_mar_ratio, gs_omega_ratio, gs_max_drawdown, gs_cagr, gs_var_historical
  (和其他 17 个因子)

### industry.py

- **分类:** industry
- **估计因子数量:** 0
- **代码行数:** 376

### intraday.py

- **分类:** intraday
- **估计因子数量:** 2
- **代码行数:** 76
- **因子列表:** realized_volatility, intraday_skewness

### intraday_autocorr.py

- **分类:** intraday_autocorr
- **估计因子数量:** 6
- **代码行数:** 224
- **因子列表:** return_autocorr, abs_return_autocorr, volatility_clustering, half_life, intraday_high_low_ratio, open_to_high_low

### intraday_distribution.py

- **分类:** intraday_distribution
- **估计因子数量:** 4
- **代码行数:** 165
- **因子列表:** intraday_kurtosis, return_range_ratio, up_down_ratio, tail_ratio

### intraday_pattern.py

- **分类:** intraday_pattern
- **估计因子数量:** 4
- **代码行数:** 180
- **因子列表:** opening_return, closing_return, intraday_reversal, midday_return

### intraday_price_volume.py

- **分类:** intraday_price_volume
- **估计因子数量:** 6
- **代码行数:** 229
- **因子列表:** vwap_deviation, price_impact, amihud_illiquidity, intraday_turnover, volume_skewness, volume_kurtosis

### intraday_utils.py

- **分类:** intraday_utils
- **估计因子数量:** 0
- **代码行数:** 17

### intraday_volatility.py

- **分类:** intraday_volatility
- **估计因子数量:** 6
- **代码行数:** 224
- **因子列表:** realized_variance, bipower_variation, jump_indicator, jump_ratio, quantile_volatility, intermittency

### macro.py

- **分类:** macro
- **估计因子数量:** 1
- **代码行数:** 56
- **因子列表:** shibor_beta

### momentum.py

- **分类:** momentum
- **估计因子数量:** 24
- **代码行数:** 713
- **因子列表:** aroon_up_25, aroon_down_25, mass, rank_1m, cci_10, cci_15, cci_20, cci_88
  (和其他 16 个因子)

### money_flow.py

- **分类:** money_flow
- **估计因子数量:** 6
- **代码行数:** 126
- **因子列表:** cmf_20, force_index, force_index_ma, vwma_20, price_vwma_ratio, obv_slope

### news_sentiment_factor.py

- **分类:** news_sentiment_factor
- **估计因子数量:** 2
- **代码行数:** 140
- **因子列表:** news_sentiment_score, news_sentiment_raw

### northbound.py

- **分类:** northbound
- **估计因子数量:** 4
- **代码行数:** 134
- **因子列表:** north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow

### price_position.py

- **分类:** price_position
- **估计因子数量:** 6
- **代码行数:** 137
- **因子列表:** percentile_20, percentile_60, distance_to_high_20, distance_to_low_20, breakout_strength_20, max_drawdown_20

### qlib_alpha.py

- **分类:** qlib_alpha
- **估计因子数量:** 584
- **代码行数:** 9252
- **因子列表:** alpha101_001, alpha101_002, alpha101_003, alpha101_004, alpha101_006, alpha101_009, alpha101_010, alpha101_005
  (和其他 576 个因子)

### qlib_factors.py

- **分类:** qlib_factors
- **估计因子数量:** 0
- **代码行数:** 320

### return_derived.py

- **分类:** return_derived
- **估计因子数量:** 7
- **代码行数:** 140
- **因子列表:** log_return_1, log_return_5, price_change_1, price_change_5, reversal_10, momentum_acceleration, price_momentum_strength

### risk.py

- **分类:** risk
- **估计因子数量:** 12
- **代码行数:** 1150
- **因子列表:** sharpe_ratio_20, sharpe_ratio_60, sharpe_ratio_120, variance_20, variance_60, variance_120, skewness_20, skewness_60
  (和其他 4 个因子)

### sentiment.py

- **分类:** sentiment
- **估计因子数量:** 16
- **代码行数:** 327
- **因子列表:** ar, arbr, average_turnover_120d, average_turnover_20d, average_turnover_60d, br, share_turnover_20d, share_turnover_60d
  (和其他 8 个因子)

### signal_factors.py

- **分类:** signal_factors
- **估计因子数量:** 0
- **代码行数:** 220

### style_growth.py

- **分类:** style_growth
- **估计因子数量:** 0
- **代码行数:** 136

### style_quality.py

- **分类:** style_quality
- **估计因子数量:** 3
- **代码行数:** 2598
- **因子列表:** OperatingCycle, ROAEBITTTM, liquidity

### style_value.py

- **分类:** style_value
- **估计因子数量:** 11
- **代码行数:** 462
- **因子列表:** market_cap, circulating_market_cap, pe_ratio, pb_ratio, ps_ratio, pcf_ratio, turnover_ratio, capitalization
  (和其他 3 个因子)

### technical.py

- **分类:** technical
- **估计因子数量:** 50
- **代码行数:** 923
- **因子列表:** ma_5, ma_10, ma_20, ma_60, ma_120, ema_5, ema_12, ema_26
  (和其他 42 个因子)

### technical_talib.py

- **分类:** technical_talib
- **估计因子数量:** 53
- **代码行数:** 327
- **因子列表:** talib_SMA_5, talib_SMA_10, talib_SMA_20, talib_SMA_60, talib_EMA_12, talib_EMA_26, talib_MACD, talib_RSI_6
  (和其他 45 个因子)

### trend_efficiency.py

- **分类:** trend_efficiency
- **估计因子数量:** 3
- **代码行数:** 150
- **因子列表:** efficiency_ratio_20, kama_ratio_20, ma_multi_align

### volatility_extended.py

- **分类:** volatility_extended
- **估计因子数量:** 9
- **代码行数:** 260
- **因子列表:** atr_norm, parkinson_vol_20, garman_klass_vol_20, downside_risk, var_95_20, volatility_20, volatility_60, volatility_120
  (和其他 1 个因子)

### volume.py

- **分类:** volume
- **估计因子数量:** 23
- **代码行数:** 404
- **因子列表:** vol_5, vol_10, vol_20, vol_60, vol_120, vol_240, davol_5, davol_10
  (和其他 15 个因子)

### volume_extended.py

- **分类:** volume_extended
- **估计因子数量:** 2
- **代码行数:** 48
- **因子列表:** volume_zscore_20, volume_ma_ratio

---

*报告自动生成 - 此为轻量级验证，仅分析代码结构，未执行实际因子计算*
