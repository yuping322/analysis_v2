# 因子随机抽样验证报告

**生成时间:** 2026-05-26 06:07:12

**随机种子:** 42

**执行环境:** 轻量级验证（代码分析）

> 注意：由于环境限制（磁盘空间不足），本次验证采用代码分析方式，未执行实际因子计算。

## 1. 抽样计划与执行环境

| 项目 | 值 |
|------|-----|
| 随机种子 | 42 |
| 抽样因子数 | 20 |
| 测试标的 | 000001.XSHE |
| 计算窗口 | 60 交易日 |

## 2. 验证结果统计

| 状态 | 数量 | 说明 |
|------|------|------|
| 扫描完成 | 601 | 总因子数 |
| 代码分析 | 49 | 因子模块数 |
| 含问题代码 | 3 | 需要检查 |

### 抽样因子列表

| 序号 | 因子名称 | 类别 | 状态 |
|------|----------|------|------|
| 1 | `non_linear_size` | barra | 待验证 |
| 2 | `upper_shadow_ratio` | candlestick | 待验证 |
| 3 | `combined_factor` | custom | 待验证 |
| 4 | `pledge_risk_score` | events | 待验证 |
| 5 | `sale_expense_ttm` | financials | 待验证 |
| 6 | `gs_rolling_sortino` | gs_quant_factors | 待验证 |
| 7 | `fcffp` | guosheng | 待验证 |
| 8 | `intraday_skewness` | intraday | 待验证 |
| 9 | `volatility_clustering` | intraday_autocorr | 待验证 |
| 10 | `tail_ratio` | intraday_distribution | 待验证 |
| 11 | `closing_return` | intraday_pattern | 待验证 |
| 12 | `volume_skewness` | intraday_price_volume | 待验证 |
| 13 | `jump_indicator` | intraday_volatility | 待验证 |
| 14 | `growth_regime` | macro | 待验证 |
| 15 | `oil_beta` | macro_beta | 待验证 |
| 16 | `cr_20` | momentum | 待验证 |
| 17 | `price_vwma_ratio` | money_flow | 待验证 |
| 18 | `news_heat_rank` | news_factors | 待验证 |
| 19 | `news_sentiment_raw` | news_sentiment_factor | 待验证 |
| 20 | `north_momentum` | northbound | 待验证 |

## 3. 代码质量检查

| 问题类型 | 出现次数 | 说明 |
|----------|----------|------|
| uses_numba | 2 | 依赖 Numba（可能未安装） |
| has_not_implemented | 1 | 包含 NotImplementedError |

## 4. 覆盖率分析

| 类别 | 因子数量 | 覆盖率 |
|------|---------|--------|
| qlib_alpha | 292 | 未覆盖 |
| technical | 52 | 未覆盖 |
| financials | 38 | 已覆盖 |
| guosheng | 25 | 已覆盖 |
| momentum | 24 | 已覆盖 |
| volume | 23 | 未覆盖 |
| news_factors | 14 | 已覆盖 |
| risk | 12 | 未覆盖 |
| barra | 11 | 已覆盖 |
| sentiment | 11 | 未覆盖 |
| volatility_extended | 9 | 未覆盖 |
| style_value | 8 | 未覆盖 |
| return_derived | 7 | 未覆盖 |
| intraday_volatility | 6 | 已覆盖 |
| macro | 6 | 已覆盖 |
| money_flow | 6 | 已覆盖 |
| price_position | 6 | 未覆盖 |
| candlestick | 5 | 已覆盖 |
| custom | 5 | 已覆盖 |
| events | 5 | 已覆盖 |
| intraday_price_volume | 5 | 已覆盖 |
| intraday_autocorr | 4 | 已覆盖 |
| intraday_distribution | 4 | 已覆盖 |
| intraday_pattern | 4 | 已覆盖 |
| northbound | 4 | 已覆盖 |
| style_quality | 3 | 未覆盖 |
| trend_efficiency | 3 | 未覆盖 |
| gs_quant_factors | 2 | 已覆盖 |
| macro_beta | 2 | 已覆盖 |
| news_sentiment_factor | 2 | 已覆盖 |
| volume_extended | 2 | 未覆盖 |
| intraday | 1 | 已覆盖 |

## 5. 模块详情

### qlib_alpha.py

- **分类:** qlib_alpha
- **因子数量:** 292
- **代码行数:** 12739
- **因子示例:** `alpha101_001`, `alpha101_002`, `alpha101_003`, `alpha101_004`, `alpha101_006` (和其他 287 个)

### technical.py

- **分类:** technical
- **因子数量:** 52
- **代码行数:** 2019
- **因子示例:** `ma_5`, `ma_10`, `ma_20`, `ma_60`, `ma_120` (和其他 47 个)

### financials.py

- **分类:** financials
- **因子数量:** 38
- **代码行数:** 7287
- **因子示例:** `OperateNetIncome`, `PEG`, `adjusted_profit`, `capital_reserve_fund_per_share`, `cash_flow_to_price_ratio` (和其他 33 个)

### guosheng.py

- **分类:** guosheng
- **因子数量:** 25
- **代码行数:** 2079
- **因子示例:** `yoy_bps`, `yoy_orps`, `yoy_eps`, `yoy_orps_q`, `yoy_eps_q` (和其他 20 个)

### momentum.py

- **分类:** momentum
- **因子数量:** 24
- **代码行数:** 1518
- **问题:** has_not_implemented
- **因子示例:** `aroon_up_25`, `aroon_down_25`, `mass`, `rank_1m`, `cci_10` (和其他 19 个)

### volume.py

- **分类:** volume
- **因子数量:** 23
- **代码行数:** 746
- **因子示例:** `vol_5`, `vol_10`, `vol_20`, `vol_60`, `vol_120` (和其他 18 个)

### news_factors.py

- **分类:** news_factors
- **因子数量:** 14
- **代码行数:** 865
- **因子示例:** `news_sentiment_trend`, `news_volume`, `news_burst_intensity`, `news_heat_rank`, `analyst_rating_score` (和其他 9 个)

### risk.py

- **分类:** risk
- **因子数量:** 12
- **代码行数:** 1528
- **因子示例:** `sharpe_ratio_20`, `sharpe_ratio_60`, `sharpe_ratio_120`, `variance_20`, `variance_60` (和其他 7 个)

### barra.py

- **分类:** barra
- **因子数量:** 11
- **代码行数:** 1552
- **因子示例:** `beta`, `beta_raw`, `momentum`, `cumulative_range`, `historical_sigma` (和其他 6 个)

### sentiment.py

- **分类:** sentiment
- **因子数量:** 11
- **代码行数:** 810
- **因子示例:** `ar`, `a_arbr`, `br`, `turnover_volatility`, `psy` (和其他 6 个)

### volatility_extended.py

- **分类:** volatility_extended
- **因子数量:** 9
- **代码行数:** 391
- **因子示例:** `atr_norm`, `parkinson_vol_20`, `garman_klass_vol_20`, `downside_risk`, `var_95_20` (和其他 4 个)

### style_value.py

- **分类:** style_value
- **因子数量:** 8
- **代码行数:** 848
- **因子示例:** `market_cap`, `pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio` (和其他 3 个)

### return_derived.py

- **分类:** return_derived
- **因子数量:** 7
- **代码行数:** 250
- **因子示例:** `log_return_1`, `log_return_5`, `price_change_1`, `price_change_5`, `reversal_10` (和其他 2 个)

### intraday_volatility.py

- **分类:** intraday_volatility
- **因子数量:** 6
- **代码行数:** 342
- **因子示例:** `realized_variance`, `bipower_variation`, `jump_indicator`, `jump_ratio`, `quantile_volatility` (和其他 1 个)

### macro.py

- **分类:** macro
- **因子数量:** 6
- **代码行数:** 753
- **因子示例:** `growth_regime`, `inflation_regime`, `liquidity_regime`, `cycle_phase`, `macro_stress_index` (和其他 1 个)

### money_flow.py

- **分类:** money_flow
- **因子数量:** 6
- **代码行数:** 205
- **因子示例:** `cmf_20`, `force_index`, `force_index_ma`, `vwma_20`, `price_vwma_ratio` (和其他 1 个)

### price_position.py

- **分类:** price_position
- **因子数量:** 6
- **代码行数:** 223
- **因子示例:** `percentile_20`, `percentile_60`, `distance_to_high_20`, `distance_to_low_20`, `breakout_strength_20` (和其他 1 个)

### candlestick.py

- **分类:** candlestick
- **因子数量:** 5
- **代码行数:** 214
- **因子示例:** `body_ratio`, `upper_shadow_ratio`, `lower_shadow_ratio`, `high_low_ratio`, `close_open_ratio`

### custom.py

- **分类:** custom
- **因子数量:** 5
- **代码行数:** 629
- **因子示例:** `zscore`, `zscore_slope`, `score`, `combined_factor`, `factor_momentum`

### events.py

- **分类:** events
- **因子数量:** 5
- **代码行数:** 512
- **因子示例:** `pledge_risk_score`, `restricted_unlock_impact`, `performance_surprise`, `repurchase_intensity`, `audit_opinion_score`

### intraday_price_volume.py

- **分类:** intraday_price_volume
- **因子数量:** 5
- **代码行数:** 315
- **因子示例:** `vwap_deviation`, `price_impact`, `intraday_turnover`, `volume_skewness`, `volume_kurtosis`

### intraday_autocorr.py

- **分类:** intraday_autocorr
- **因子数量:** 4
- **代码行数:** 356
- **因子示例:** `return_autocorr`, `volatility_clustering`, `half_life`, `open_to_high_low`

### intraday_distribution.py

- **分类:** intraday_distribution
- **因子数量:** 4
- **代码行数:** 244
- **因子示例:** `intraday_kurtosis`, `return_range_ratio`, `up_down_ratio`, `tail_ratio`

### intraday_pattern.py

- **分类:** intraday_pattern
- **因子数量:** 4
- **代码行数:** 253
- **因子示例:** `opening_return`, `closing_return`, `intraday_reversal`, `midday_return`

### northbound.py

- **分类:** northbound
- **因子数量:** 4
- **代码行数:** 294
- **因子示例:** `north_net_inflow`, `north_flow_ratio`, `north_momentum`, `north_stock_flow`

### style_quality.py

- **分类:** style_quality
- **因子数量:** 3
- **代码行数:** 5859
- **因子示例:** `OperatingCycle`, `ROAEBITTTM`, `liquidity`

### trend_efficiency.py

- **分类:** trend_efficiency
- **因子数量:** 3
- **代码行数:** 229
- **问题:** uses_numba
- **因子示例:** `efficiency_ratio_20`, `kama_ratio_20`, `ma_multi_align`

### gs_quant_factors.py

- **分类:** gs_quant_factors
- **因子数量:** 2
- **代码行数:** 816
- **因子示例:** `gs_rolling_sharpe`, `gs_rolling_sortino`

### macro_beta.py

- **分类:** macro_beta
- **因子数量:** 2
- **代码行数:** 332
- **因子示例:** `oil_beta`, `fx_beta`

### news_sentiment_factor.py

- **分类:** news_sentiment_factor
- **因子数量:** 2
- **代码行数:** 177
- **因子示例:** `news_sentiment_score`, `news_sentiment_raw`

---

*报告自动生成 - 因子随机抽样验证*
