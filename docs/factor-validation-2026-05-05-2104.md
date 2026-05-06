# 因子随机抽样验证报告

- **执行时间:** 2026-05-05 21:04:39
- **随机种子:** 42
- **因子模块数量:** 42
- **总因子数量:** 953

## 按分类统计

| 分类 | 因子数量 |
|------|----------|
| qlib_alpha | 584 |
| financials | 64 |
| technical_talib | 53 |
| technical | 50 |
| gs_quant_factors | 25 |
| momentum | 24 |
| volume | 23 |
| sentiment | 16 |
| risk | 12 |
| style_value | 11 |
| volatility_extended | 9 |
| return_derived | 7 |
| candlestick | 6 |
| intraday_autocorr | 6 |
| intraday_price_volume | 6 |
| intraday_volatility | 6 |
| money_flow | 6 |
| price_position | 6 |
| barra | 5 |
| custom | 5 |
| intraday_distribution | 4 |
| intraday_pattern | 4 |
| northbound | 4 |
| style_quality | 3 |
| trend_efficiency | 3 |
| analyst | 2 |
| events | 2 |
| intraday | 2 |
| news_sentiment_factor | 2 |
| volume_extended | 2 |
| macro | 1 |
| ai_gen_factors | 0 |
| batch_compute | 0 |
| constants | 0 |
| industry | 0 |
| intraday_utils | 0 |
| pipeline | 0 |
| preprocess | 0 |
| processors | 0 |
| qlib_factors | 0 |
| signal_factors | 0 |
| style_growth | 0 |

## 抽样因子列表

| 因子名称 | 分类 |
|----------|------|
| alpha101_049 | qlib_alpha |
| alpha101_071 | qlib_alpha |
| alpha191_001 | qlib_alpha |
| alpha191_152 | qlib_alpha |
| cash_and_equivalents_per_share | financials |
| cci_10 | momentum |
| financial_assets | financials |
| financing_cash_growth_rate | financials |
| gs_autocorrelation | gs_quant_factors |
| gs_max_drawdown | gs_quant_factors |
| gs_rolling_sharpe | gs_quant_factors |
| half_life | intraday_autocorr |
| qlib_alpha_Alpha101_087 | qlib_alpha |
| qlib_alpha_Alpha191_032 | qlib_alpha |
| qlib_alpha_Alpha191_082 | qlib_alpha |
| qlib_alpha_Alpha191_120 | qlib_alpha |
| qlib_alpha_Alpha191_182 | qlib_alpha |
| qlib_alpha_Alpha191_186 | qlib_alpha |
| qlib_alpha_Alpha191_187 | qlib_alpha |
| talib_LINEARREG_ANGLE_14 | technical_talib |

## 模块详情

### qlib_alpha.py

- **分类:** qlib_alpha
- **因子数量:** 584
- **代码行数:** 9253
- **因子示例:** alpha101_001, alpha101_002, alpha101_003, alpha101_004, alpha101_006
  (和其他 579 个因子)

### financials.py

- **分类:** financials
- **因子数量:** 64
- **代码行数:** 3384
- **因子示例:** OperateNetIncome, PEG, adjusted_profit, adjusted_profit_per_share, capital_reserve_fund_per_share
  (和其他 59 个因子)

### technical_talib.py

- **分类:** technical_talib
- **因子数量:** 53
- **代码行数:** 328
- **因子示例:** talib_SMA_5, talib_SMA_10, talib_SMA_20, talib_SMA_60, talib_EMA_12
  (和其他 48 个因子)

### technical.py

- **分类:** technical
- **因子数量:** 50
- **代码行数:** 924
- **因子示例:** ma_5, ma_10, ma_20, ma_60, ma_120
  (和其他 45 个因子)

### gs_quant_factors.py

- **分类:** gs_quant_factors
- **因子数量:** 25
- **代码行数:** 195
- **因子示例:** gs_sharpe_ratio, gs_sortino_ratio, gs_calmar_ratio, gs_mar_ratio, gs_omega_ratio
  (和其他 20 个因子)

### momentum.py

- **分类:** momentum
- **因子数量:** 24
- **代码行数:** 714
- **因子示例:** aroon_up_25, aroon_down_25, mass, rank_1m, cci_10
  (和其他 19 个因子)

### volume.py

- **分类:** volume
- **因子数量:** 23
- **代码行数:** 405
- **因子示例:** vol_5, vol_10, vol_20, vol_60, vol_120
  (和其他 18 个因子)

### sentiment.py

- **分类:** sentiment
- **因子数量:** 16
- **代码行数:** 328
- **因子示例:** ar, arbr, average_turnover_120d, average_turnover_20d, average_turnover_60d
  (和其他 11 个因子)

### risk.py

- **分类:** risk
- **因子数量:** 12
- **代码行数:** 1151
- **因子示例:** sharpe_ratio_20, sharpe_ratio_60, sharpe_ratio_120, variance_20, variance_60
  (和其他 7 个因子)

### style_value.py

- **分类:** style_value
- **因子数量:** 11
- **代码行数:** 463
- **因子示例:** market_cap, circulating_market_cap, pe_ratio, pb_ratio, ps_ratio
  (和其他 6 个因子)

### volatility_extended.py

- **分类:** volatility_extended
- **因子数量:** 9
- **代码行数:** 261
- **因子示例:** atr_norm, parkinson_vol_20, garman_klass_vol_20, downside_risk, var_95_20
  (和其他 4 个因子)

### return_derived.py

- **分类:** return_derived
- **因子数量:** 7
- **代码行数:** 141
- **因子示例:** log_return_1, log_return_5, price_change_1, price_change_5, reversal_10
  (和其他 2 个因子)

### candlestick.py

- **分类:** candlestick
- **因子数量:** 6
- **代码行数:** 122
- **因子示例:** body_ratio, upper_shadow_ratio, lower_shadow_ratio, close_location_value, high_low_ratio
  (和其他 1 个因子)

### intraday_autocorr.py

- **分类:** intraday_autocorr
- **因子数量:** 6
- **代码行数:** 225
- **因子示例:** return_autocorr, abs_return_autocorr, volatility_clustering, half_life, intraday_high_low_ratio
  (和其他 1 个因子)

### intraday_price_volume.py

- **分类:** intraday_price_volume
- **因子数量:** 6
- **代码行数:** 230
- **因子示例:** vwap_deviation, price_impact, amihud_illiquidity, intraday_turnover, volume_skewness
  (和其他 1 个因子)

### intraday_volatility.py

- **分类:** intraday_volatility
- **因子数量:** 6
- **代码行数:** 225
- **因子示例:** realized_variance, bipower_variation, jump_indicator, jump_ratio, quantile_volatility
  (和其他 1 个因子)

### money_flow.py

- **分类:** money_flow
- **因子数量:** 6
- **代码行数:** 127
- **因子示例:** cmf_20, force_index, force_index_ma, vwma_20, price_vwma_ratio
  (和其他 1 个因子)

### price_position.py

- **分类:** price_position
- **因子数量:** 6
- **代码行数:** 138
- **因子示例:** percentile_20, percentile_60, distance_to_high_20, distance_to_low_20, breakout_strength_20
  (和其他 1 个因子)

### barra.py

- **分类:** barra
- **因子数量:** 5
- **代码行数:** 784
- **因子示例:** beta, momentum, size, growth, leverage

### custom.py

- **分类:** custom
- **因子数量:** 5
- **代码行数:** 413
- **因子示例:** zscore, zscore_slope, score, combined_factor, factor_momentum

### intraday_distribution.py

- **分类:** intraday_distribution
- **因子数量:** 4
- **代码行数:** 166
- **因子示例:** intraday_kurtosis, return_range_ratio, up_down_ratio, tail_ratio

### intraday_pattern.py

- **分类:** intraday_pattern
- **因子数量:** 4
- **代码行数:** 181
- **因子示例:** opening_return, closing_return, intraday_reversal, midday_return

### northbound.py

- **分类:** northbound
- **因子数量:** 4
- **代码行数:** 135
- **因子示例:** north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow

### style_quality.py

- **分类:** style_quality
- **因子数量:** 3
- **代码行数:** 2599
- **因子示例:** OperatingCycle, ROAEBITTTM, liquidity

### trend_efficiency.py

- **分类:** trend_efficiency
- **因子数量:** 3
- **代码行数:** 151
- **因子示例:** efficiency_ratio_20, kama_ratio_20, ma_multi_align

### analyst.py

- **分类:** analyst
- **因子数量:** 2
- **代码行数:** 85
- **因子示例:** analyst_eps_growth, analyst_consensus_strength

### events.py

- **分类:** events
- **因子数量:** 2
- **代码行数:** 87
- **因子示例:** shareholder_count_change, dividend_yield_trailing

### intraday.py

- **分类:** intraday
- **因子数量:** 2
- **代码行数:** 77
- **因子示例:** realized_volatility, intraday_skewness

### news_sentiment_factor.py

- **分类:** news_sentiment_factor
- **因子数量:** 2
- **代码行数:** 141
- **因子示例:** news_sentiment_score, news_sentiment_raw

### volume_extended.py

- **分类:** volume_extended
- **因子数量:** 2
- **代码行数:** 49
- **因子示例:** volume_zscore_20, volume_ma_ratio

### macro.py

- **分类:** macro
- **因子数量:** 1
- **代码行数:** 57
- **因子示例:** shibor_beta

### ai_gen_factors.py

- **分类:** ai_gen_factors
- **因子数量:** 0
- **代码行数:** 259

### batch_compute.py

- **分类:** batch_compute
- **因子数量:** 0
- **代码行数:** 582

### constants.py

- **分类:** constants
- **因子数量:** 0
- **代码行数:** 37

### industry.py

- **分类:** industry
- **因子数量:** 0
- **代码行数:** 377

### intraday_utils.py

- **分类:** intraday_utils
- **因子数量:** 0
- **代码行数:** 18

### pipeline.py

- **分类:** pipeline
- **因子数量:** 0
- **代码行数:** 306

### preprocess.py

- **分类:** preprocess
- **因子数量:** 0
- **代码行数:** 429

### processors.py

- **分类:** processors
- **因子数量:** 0
- **代码行数:** 76

### qlib_factors.py

- **分类:** qlib_factors
- **因子数量:** 0
- **代码行数:** 321

### signal_factors.py

- **分类:** signal_factors
- **因子数量:** 0
- **代码行数:** 221

### style_growth.py

- **分类:** style_growth
- **因子数量:** 0
- **代码行数:** 137

---

*报告自动生成 - 此为轻量级验证，未执行实际因子计算*
