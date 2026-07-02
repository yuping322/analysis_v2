# 4 维度 × 数据源 × 因子矩阵
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 版本: v4.0 — 2026-07-01
> 范围: 防御底仓 / 进攻Alpha / 小盘暴露 / 短线题材 共 120+ 因子
> 配套: [data_acquisition_plan_v4.md](data_acquisition_plan_v4.md) | [v3 总结](four_dimensions_v3_eval_summary.md) | [v4 总结](four_dimensions_v4_eval_summary.md)

---

## 1. 数据源缩写

| 缩写 | 全名 | 路径前缀 | 用途 |
|------|------|----------|------|
| `sd` | stock_daily | `data_cache/market_data/daily/stock_daily/` | OHLCV/amount/volume |
| `sv` | stock_valuation | `data_cache/market_data/daily/stock_valuation/` | PE/PB/PS/PCF/PEG/DV |
| `idx` | index_daily | `data_cache/market_data/daily/index_daily/` | 基准收益 |
| `ind` | industry mapping | `data_cache/market_data/meta/industry/` | 行业映射 |
| `ind_d` | industry_daily | `data_cache/market_data/daily/industry_daily/` | 90 行业 K 线 |
| `div` | dividend 事件 | `data_cache/market_data/meta/dividend/` | 分红事件 |
| `bt` | block_trade | `data_cache/market_data/daily/block_trade/` | 大宗交易 |
| `dt` | dragon_tiger | `data_cache/market_data/daily/dragon_tiger/` | 龙虎榜 |
| `nm` | north_money | `data_cache/market_data/daily/north_money/` | 北向资金（聚合）|
| `nh` | north_holdings | `data_cache/market_data/daily/north_holdings/` | 北向持仓（个股）|
| `mf` | money_flow | `data_cache/market_data/daily/money_flow/` | 资金流（散单）|
| `lu` / `ld` | limit_up_pool / limit_down_pool | `data_cache/market_data/daily/limit_*_pool/` | 涨停池 |
| `mt` | margin_trading | `data_cache/market_data/daily/margin_trading/` | 融资融券 |
| `fi` | **finance_indicators** (19 列, AKShare) | `data_cache/market_data/quarterly/finance_indicators/` | **v4 已就绪** (1996-2026) |
| `fs` | **financial_income/balance/cashflow** | `data_cache/market_data/quarterly/financial_*/` | **v4 已就绪** (income 36, balance 49, cashflow 22 列) |
| `cnf` | concept_list / member | **需下载** | AKShare 概念板块 |
| `cnfd` | concept_daily | **需下载** | AKShare 概念日线 |
| `dp` | dividend_payable | **需下载** | cninfo 分红派现 |

---

## 2. 防御底仓 (Defense) — 57+ 因子

### 2.1 Quality (好公司) — 11 已实现 / 28 待激活

| 因子 | 数据 | 状态 | v4 IR5d | 实现位置 |
|------|------|:----:|--------:|----------|
| `profitability` | sd | ✅ | -0.24 | [v4:303](../scripts/comprehensive_factor_eval_v4.py) |
| `quality_raw` | sd | ✅ | -0.17 | [v4:304](../scripts/comprehensive_factor_eval_v4.py) |
| `quality_profitability` | sd | ✅ | -0.07 | [v4:305](../scripts/comprehensive_factor_eval_v4.py) |
| `roa_proxy` | sd | ✅ | -0.25 | [v4:306](../scripts/comprehensive_factor_eval_v4.py) |
| `roe_proxy` | sd | ✅ | — | [v4:307](../scripts/comprehensive_factor_eval_v4.py) |
| `accrual_proxy` | sd | ✅ | — | [v4:308](../scripts/comprehensive_factor_eval_v4.py) |
| `earnings_stability` | sd | ✅ | — | [v4:309](../scripts/comprehensive_factor_eval_v4.py) |
| `return_on_risk_20/60` | sd | ✅ | — | [v4:310-311](../scripts/comprehensive_factor_eval_v4.py) |
| `gain_loss_asym` | sd | ✅ | — | [v4:312](../scripts/comprehensive_factor_eval_v4.py) |
| `profit_ratio_20` | sd | ✅ | — | [v4:313](../scripts/comprehensive_factor_eval_v4.py) |
| `downside_protection` | sd | ✅ | — | [v4:314](../scripts/comprehensive_factor_eval_v4.py) |
| `ROAEBITTTM` | fi | ✅ 待激活 | — | data 已就绪, 需接入 |
| `ACCA` | fs+fi | ✅ 待激活 | — | data 已就绪, 需接入 |
| `DSRI` / `GMI` / `SGAI` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `LVI` / `MLEV` / `SGI` / `DEGM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `AccRecTurnDays` / `AccPayTurnDays` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `OperatingCycleFactor` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `AdjProfitToTotalProfit` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `AdminExpenseRate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `CashRateOfSales` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `CashToCurrentLiability` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `CFOToEV` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `CurrentAssetTurnoverRate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `CurrentRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `DebtToAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `DebtToEquityRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `DebtToTangibleEquityRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `EquityToAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `EquityToFixedAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `EquityTurnoverRate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `FinancialExpenseRate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `FinancialLiability` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `FixedAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `FixedAssetsTurnoverRate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `GoodsServiceCashToOperatingRevenueTTM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `GrossIncomeRatioTTM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `IntangibleAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `InventoryTurnoverDays/Rate` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `InvestIncomeAssociatesToTotalProfit` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `Leverage` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `Liquidity` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `LongDebtToAssetRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `LongTermDebtRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `NetNonOperatingIncomeToTotalProfit` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `NetProfitRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `OperatingProfitRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `OperatingProfitToOperatingRevenue` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `OperatingProfitToTotalProfit` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `ProfitMarginTTM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `ROATTM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `ROICTTM` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |
| `TotalProfitToCostRatio` | fs | ✅ 待激活 | — | data 已就绪, 需接入 |

> **修复路径**: Tushare `pro.fina_indicator` + `pro.income/balance/cashflow` (top500 优先)

### 2.2 Value (便宜) — 5 已实现

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `value_pe_inv` | sv | ✅ | -0.25 |
| `value_pb_inv` | sv | ✅ | **-0.36** ★ |
| `value_ps_inv` | sv | ✅ | -0.33 |
| `value_pcf_inv` | sv | ✅ | -0.29 |
| `value_peg_inv` | sv | ✅ | — |
| `value_composite` | sv | ✅ | — |

### 2.3 LowVol (稳定) — 24 已实现

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `volatility_5/10/20/60/120` | sd | ✅ | 0.32 (10d) |
| `volatility_*_inv` | sd | ✅ | **+0.32 (10d)** |
| `max_dd_20/60` | sd | ✅ | — |
| `downside_risk_20/60` | sd | ✅ | — |
| `var_95_20/60` | sd | ✅ | — |
| `cvar_95_20/60` | sd | ✅ | — |
| `sharpe_20/60/120` | sd | ✅ | — |
| `calmar_20/60/120` | sd | ✅ | — |
| `beta_60` / `beta_sq` | sd | ✅ | — |
| `specific_risk` | sd | ✅ | — |
| `tail_ratio_60/120` | sd | ✅ | — |
| `skew_60/120` | sd | ✅ | — |
| `kurtosis_60/120` | sd | ✅ | — |
| `pain_index_60/120` | sd | ✅ | — |

### 2.4 Dividend (分红) — 3 已实现 / 4 待激活

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `dividend_yield` | sv.dv_ttm | ✅ | -0.30 |
| `dividend_yield_rank` | sv.dv_ttm | ✅ | -0.30 |
| `dividend_payout_ratio` | sv.dv_ratio | ✅ | — |
| `dividend_ttm_event` | div (事件聚合) | ✅ | -0.01 |
| `dividend_growth_3y` | div (730D 滚动) | ✅ | — |
| `dividend_stability_event` | div (365D std) | ✅ | — |
| `dividend_consistency_3y` | dp (派现年数) | ❌ | — |
| `dividend_coverage` | fs (cashflow) | ❌ | — |
| `dividend_payout_consistency` | dp | ❌ | — |

### 2.5 Composite (合成) — 5 已实现 / 1 待激活

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `guotiao_div_lowvol` | 合成 | ✅ | — |
| `guotiao_qual_val` | 合成 | ✅ | — |
| `small_quality` (跨维) | 合成 | ✅ | — |
| `div_lowvol_rank` | 合成 | ✅ | — |
| `low_leverage` | 合成 | ✅ | — |
| **`defense_composite_score`** (4 维合一) | 合成 | ❌ | — |

---

## 3. 进攻 Alpha (Trend + Information) — 28 因子

### 3.1 价格动量 — 10

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `price_5/10/20/60d` | sd | ✅ | **-0.34 (10d)** |
| `rank_5/10/20/60d` | sd | ✅ | -0.34 |
| `momentum_20d/60d` | sd | ✅ | -0.25 |
| `trix_15d` | sd (EMA) | ✅ | -0.15 |
| `bbic_20d/60d` | sd | ✅ | -0.21 |

### 3.2 行业动量 — 5

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `industry_mom_20d/60d` | ind_d (L3) | ✅ | — |
| `industry_relative_strength_20d/60d` | sd + ind_d | ✅ | 评估失败 |
| `industry_rotation_signal` | ind_d | ✅ | 评估失败 |
| `theme_sector_linkage` | ind_d × tr_rank | ✅ | 评估失败 |
| `industry_l1_mom_20d` (L1 31 行业) | ind_d | ❌ | — |

### 3.3 机构行为 (北向) — 4

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `north_hold_ratio` | nh | ✅ | — |
| `north_hold_change` | nh | ✅ | — |
| `north_momentum_5d` | nh | ✅ | — |
| `north_divergence` | sd + nh | ✅ | -0.41 (10d) ★ |
| `north_price_confirm` | sd + nh | ✅ | — |

### 3.4 资金流 (Tushare/AKShare) — 7

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `mf_main_force_net` | mf | ✅ | — |
| `mf_super_large_net` | mf | ✅ | — |
| `mf_large_net` | mf | ✅ | — |
| `mf_medium_net` | mf | ✅ | — |
| `mf_small_net` | mf | ✅ | — |
| `mf_main_force_ratio` | mf | ✅ | — |
| `mf_retail_vs_main` | mf | ✅ | — |
| `mf_super_large_cum_5d` | mf | ✅ | — |
| `smart_money_activity` | mf (大单占比) | ✅ | — |

### 3.5 龙虎榜 — 3

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `dt_net_amount` | dt | ✅ | — |
| `dt_buy_sell_ratio` | dt | ✅ | — |
| `dt_strength` | dt | ✅ | — |

### 3.6 大宗交易 — 3

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `block_premium_rate` | bt | ✅ | — |
| `block_volume_ratio` | bt | ✅ | — |
| `block_signal` | bt | ✅ | — |

### 3.7 信息离散度 (VPIN) — 12

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `vpin_5/10/20/60` | sd (signed_vol) | ✅ | -0.18 (10d) |
| `order_imbalance_5/10/20/60` | sd | ✅ | **-0.41 (10d)** ★ |
| `vpin_div_5/10/20/60` | sd | ✅ | — |

---

## 4. 小盘暴露 (SMB) — 11 因子

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `size` (ln mcap) | sv | ✅ | **+0.28** |
| `size_inv` | sv | ✅ | -0.28 |
| `size_rank` | sv | ✅ | +0.28 |
| `mcap` | sv | ✅ | +0.28 |
| `inv_mcap` | sv | ✅ | -0.28 |
| `size_sq` | sv | ✅ | +0.28 |
| `size_cubed` | sv | ✅ | +0.28 |
| `size_non_linear` | sv | ✅ | +0.28 |
| `micro_cap` | sv | ✅ | — |
| `small_lowvol` (跨维) | sd + sv | ✅ | — |
| `small_quality` (跨维) | sd + sv | ✅ | — |
| `small_value` (跨维) | sd + sv | ✅ | — |

> **不需要补充** — SMB 维度最成熟。

---

## 5. 短线题材 (Sentiment) — 24 因子

### 5.1 情绪指标 — 8

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `AR_20d/60d` | sd (H/L) | ✅ | — |
| `BR_20d/60d` | sd + 成交量 | ✅ | — |
| `PSY_12d/24d` | sd | ✅ | — |
| `VR_20d/60d` | sd | ✅ | — |

### 5.2 资金博弈 — 5

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `WVAD_20d/60d` | sd | ✅ | — |
| `OBV_slope_20d` | sd (V+sign) | ✅ | — |
| `force_index_20d` | sd | ✅ | — |
| `CMF_20` | sd (amount) | ✅ | -0.34 |

### 5.3 K 线形态 — 3

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `body_ratio_20d` | sd (H/L/C) | ✅ | — |
| `upper_shadow_ratio_20d` | sd | ✅ | — |
| `close_location_value` | sd | ✅ | — |

### 5.4 题材连板 — 8

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `limit_up_2d/3d/5d_streak` | sd (ret>9.5%) | ✅ | **-0.48 (5d)** |
| `limit_down_2d/3d/5d_streak` | sd | ✅ | -0.29 (5d) |
| `limit_seal_rate` | lu (open_times) | ✅ | 评估失败 |
| `limit_repeat_strength` | lu (limit_times) | ✅ | 评估失败 |

### 5.5 概念热 — 2

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `concept_heat` | sv (turnover_ratio) | ✅ | **+0.36** |
| `concept_heat_rank` | sv | ✅ | +0.36 |

### 5.6 散户情绪复合 — 2

| 因子 | 数据 | 状态 | v4 IR5d |
|------|------|:----:|--------:|
| `baker_wurgler_index` | sd + sv | ✅ | **-0.85** ★ |
| `theme_sector_linkage` | ind_d × tr_rank | ✅ | 评估失败 |
| `concept_mom_20d` | cnfd | ❌ | — |
| `theme_persistence_20` | cnf | ❌ | — |

---

## 6. 状态汇总

| 维度 | 总因子 | 已实现 | 评估通过 | 待评估 | 数据阻塞 | 待实现 |
|------|------:|------:|--------:|------:|--------:|------:|
| 防御底仓 | 57 | 25 | 22 | 0 | 0 | 32 (1 合成+28 quality+3 dividend) |
| 进攻Alpha | 28 | 28 | 16 | 12 | 0 | 1 (industry_l1_mom) |
| 小盘暴露 | 11 | 11 | 9 | 2 | 0 | 0 |
| 短线题材 | 24 | 22 | 9 | 13 | 0 | 2 (concept_mom, theme_persistence) |
| **合计** | **120** | **86** | **56** | **27** | **0** | **35** |

> "已实现" = 因子在 v4 脚本中构建了 panel；"评估通过" = 出现在 v4 输出且 IC5d 有效；
> "待评估" = 已实现但因 column issue 等原因没出现在 v4 CSV；"数据阻塞" = 因子定义清晰但需新数据；
> "待实现" = 因子层需要新增代码。

---

## 7. Phase 0 修复任务清单

| 任务 | 类型 | 阻塞 |
|------|------|------|
| 修复 `industry_relative_strength_*` 评估 | 评估脚本 | 因子已实现 |
| 修复 `industry_rotation_signal` 评估 | 评估脚本 | 因子已实现 |
| 修复 `theme_sector_linkage` 评估 | 评估脚本 | 因子已实现 |
| 修复 `limit_seal_rate` 评估 | 评估脚本 | 因子已实现 |
| 修复 `limit_repeat_strength` 评估 | 评估脚本 | 因子已实现 |
| 修复 `small_lowvol/quality/value` 评估 | 评估脚本 | 因子已实现 |
| 评估 `dividend_ttm_event` / `dividend_growth_3y` | 评估脚本 | 因子已实现 |
| 写 `defense_composite_score` | 因子 | 合成层 |
| 写 `industry_l1_mom_20d` | 因子 | 行业 L1 映射截面动量 |
| 写 `theme_momentum_persistence` | 因子 | limit_repeat × limit_seal |
| 写 `dt_composite` | 因子 | 龙虎榜合成 |
| 写 `block_composite` | 因子 | 大宗交易合成 |
| 跑 v5 评估 (含 Evaluator 集成) | 评估 | — |


---

## v4 更新摘要（2026-07-01）

### 数据状态修正

| 数据 | v3 标记 | v4 实际 | 修正 |
|------|:----:|:----:|------|
| `finance_indicators` (19 列) | ❌ 需下载 | ✅ 已就绪 (1996-2026) | AKShare 简化版已拉取, 28 个 quality_* 因子**可立即激活** |
| `financial_income/balance/cashflow` (36+49+22 列) | ❌ 需下载 | ✅ 已就绪 | DSRI/GMI/SGAI/ACCA 可立即激活 |
| `dividend_plan` (849 事件) | ✅ 已就绪 | ⚠️ cash_dividend NaN 多 | 需 Phase 2 调研 cninfo ex_date |
| `concept_list` | ✅ 486 概念 | ⚠️ 4 fetch_dates 碎片化 | 需补全 fetch_date 覆盖 |

### v5 新增因子（6 个 builder，9 个新因子）

| 维度 | 因子 | Builder | 状态 | 优先级 |
|------|------|---------|:----:|:----:|
| 1_防御 | `defense_composite_score` | `build_defense_composite` (Q+V+L+D rank 均值) | ✅ 写好 | P0 |
| 2_进攻 | `industry_l1_mom_20d/60d` | `build_industry_l1_momentum` | ⚠️ dtype bug | P0 |
| 2_进攻 | `sector_volatility_20` | `build_sector_volatility` | ⚠️ dtype bug | P1 |
| 2_进攻 | `dt_composite` | `build_dt_composite` | ⚠️ schema 缺列 | P1 |
| 2_进攻 | `block_composite` | `build_block_composite` | ⚠️ schema 缺列 | P1 |
| 4_题材 | `limit_consecutive_persistence_1d/3d/5d` | `build_limit_consecutive_persistence` | ⚠️ fwd 包含 today | P0 |

### 4 个 v5 bug 修复路径

1. **limit_consecutive_persistence fwd 包含 today** — `c.shift(-h) / c.shift(-1) - 1`
2. **defense_composite_score NaN** — 检查 panel index/columns 对齐
3. **industry_l1_momentum / sector_volatility NaN** — `industry_code` cast `str` 对齐
4. **dt_composite / block_composite NaN** — 先 `print(dt_full.columns)` 确认 schema

### 真正缺失（P0 缺口仅 3 项）

| 数据 | 影响 | 估算时间 | 替代方案 |
|------|------|----------|----------|
| `concept_daily` (板块日线) | concept_mom_20d | ~10min | 用同花顺/东财行业动量 |
| `concept_member` (全量成员) | theme_sector_linkage | ~30min | 用 temp/concept_members 重组 |
| `limit_up_pool/down_pool` 22d 增量 | limit_seal_rate 实时 | ~5min | 立即可补 |

### Quality 28 因子激活路径（零数据成本）

```python
# 读取 finance_indicators
import pyarrow.parquet as pq
fi = pq.ParquetFile('data_cache/market_data/quarterly/finance_indicators/report_date=2026-03-31/data.parquet').read().to_pandas()
# 字段: roe, roa, gross_profit_margin, net_profit_margin, debt_to_asset, current_ratio, quick_ratio, eps, eps_yoy, bps, revenue, net_profit

# 读取 financial_income (DSRI/GMI/SGAI)
inc = pq.ParquetFile('data_cache/market_data/quarterly/financial_income/report_date=2026-03-31/data.parquet').read().to_pandas()
# 字段: operating_revenue, gross_profit_margin, sale_expense, admin_expense, research_expense

# 读取 financial_cashflow (ACCA / dividend_coverage)
cf = pq.ParquetFile('data_cache/market_data/quarterly/financial_cashflow/report_date=2026-03-31/data.parquet').read().to_pandas()
# 字段: operating_cf, dividend_interest_cash, free_cash_flow

# 读取 financial_balance (LVI/DEGM)
bs = pq.ParquetFile('data_cache/market_data/quarterly/financial_balance/report_date=2026-03-31/data.parquet').read().to_pandas()
# 字段: total_assets, total_liabilities, total_equity, current_liabilities, total_shares
```

### 关键数字

| 项 | 数值 |
|----|-----:|
| 评估总因子数（v4 评估） | 120 |
| v5 新增（待修复） | +9 |
| Quality 待激活（零数据成本） | +28 |
| Phase 1 P0 缺口 | 3 项 |
| 数据新鲜度（v4 评估窗口 196d） | 全部覆盖 |

### 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 初版 4 维度矩阵 |
| v2.0 | 2026-06-30 | 加入 v2 评估因子 |
| v3.0 | 2026-07-01 | 4 维 × 数据源 × 因子矩阵 (120+) |
| **v4.0** | **2026-07-01** | **修正 fi/fs 状态（v3 误标缺失→实际已就绪）；41 个 quality_* 行从"待 Phase 1"改为"待激活"；新增 v5 6 个 builder 摘要；新增 Quality 激活路径代码** |
