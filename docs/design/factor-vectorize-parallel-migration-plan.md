# 因子向量化 — 20 子任务并行迁移执行方案

> **配套文档**: `factor-vectorize-infra-design.md`（架构设计）, `factor-vectorize-migration-plan.md`（总体迁移方案）
>
> 本文档是可执行的并行迁移指南，将 ~190 个因子拆解为 20 个独立子任务，可 20 个 agent 并发完成。

---

## 前置条件（已就绪）

当前分支 `pre-factor-vectorization` 基础设施已 100% 完成：

| 组件 | 文件 | 功能 |
|------|------|------|
| `PanelContext` | `factor_batch/_panel_context.py` (767行) | `fin()`, `fin_ttm()`, `fin_yoy()`, `fin_qoq()`, `fin_lag()`, `val()`, `bcast()`, `evt()`, `ind_is()`, `analyst()` |
| `_data_loaders` | `factor_batch/_data_loaders.py` (565行) | 所有数据源的 ndarray 加载器（financial/valuation/broadcast/events/industry/analyst） |
| `_group_rolling` | `factor_batch/_group_rolling.py` (1512行) | numba kernel 含 `_decumulate_quarterly`, `_rolling_sum_n_kernel`, `_shift_n_kernel`, `_group_ratio_change` |
| `_financial_ops` | `factor_batch/_financial_ops.py` (203行) | `ttm_ndarray`, `yoy_ndarray`, `qoq_ndarray`, `lag_ndarray` |
| `category_data_map` | `factors/base.py` | 按 factor category 自动检测需要加载的数据类型 |
| `get_or_create_ctx` | `factors/_vectorize.py` | 三级回退：直接传入 ctx → 全局 batch ctx → 新建 PanelContext |
| `vec_to_wide` | `factors/_vectorize.py` | ndarray → DataFrame(index=date, columns=symbols) |

---

## 统一迁移模板

每个因子需要实现 `compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs)` 方法：

```python
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                             self.data_source, self.min_history, **kwargs)

    # ── 数据访问映射 ──
    # 旧方式                                新方式
    # get_financial("income")["net_profit"] → ctx.fin("net_profit")
    # _ttm(income["net_profit"])           → ctx.fin_ttm("net_profit")
    # get_valuation()["pe_ratio"]          → ctx.val("pe_ratio")
    # get_stock_daily()["close"]           → ctx.close
    # get_analyst_forecast()["eps_mean"]   → ctx.analyst("eps_mean")
    # get_shareholder_data()               → ctx.evt("shareholder_count")
    # get_north_money_holdings()           → ctx.bcast("north_*")
    # get_news_sentiment_daily()           → ctx.bcast("news_*")

    # ── 计算 ──
    # 在 ndarray 层面进行向量化运算（使用 np.where, np.divide 等）
    result: np.ndarray = ...  # shape=(n_rows,)，与 ctx.daily 行对齐

    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 委托因子模板

```python
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    from analysis_v2.factors import FactorRegistry
    target = FactorRegistry.get(self._target_factor_name)
    return target.compute_batch(symbols, end_date=end_date, _ctx=_ctx, **kwargs)
```

### category_data_map（base.py 中已配好，自动生效）

| category | 自动加载的数据类型 |
|----------|-------------------|
| `financials`, `style_quality`, `style_growth`, `guosheng` | financial + valuation |
| `style_value` | valuation |
| `barra` | financial + valuation + broadcast |
| `events`, `northbound` | events + broadcast |
| `macro`, `sentiment`, `news` | broadcast |
| `industry` | industry |
| `analyst` | analyst |

---

## 20 个子任务分组

### Group 1: style_value + style_growth + analyst（16 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/style_value.py`, `factors/style_growth.py`, `factors/analyst.py` |
| **难度** | ⭐ 低 |
| **预估新增行数** | ~200 |
| **数据源** | valuation, financial (income), analyst |
| **已有 compute_batch?** | 无 |

**因子清单**：

**style_value.py**（11）：
- `MarketCapFactor` — `ctx.val("market_cap")`
- `CirculatingMarketCapFactor` — `ctx.val("circulating_market_cap")`
- `PERatioFactor` — `ctx.val("pe_ratio")`
- `PBRatioFactor` — `ctx.val("pb_ratio")`
- `PSRatioFactor` — `ctx.val("ps_ratio")`
- `PCFRatioFactor` — `ctx.val("pcf_ratio")`
- `TurnoverRatioFactor` — OHLCV: `ctx.turnover_rate`
- `CapitalizationFactor` — `ctx.val("market_cap")` / `ctx.close`
- `CirculatingCapFactor` — `ctx.val("circulating_market_cap")` / `ctx.close`
- `NaturalLogOfMarketCapFactor` — `np.log(ctx.val("market_cap"))`
- `CubeOfSizeFactor` — `ctx.val("market_cap")` → 立方

**style_growth.py**（3）：
- `NpParentGrowthFactor` — income TTM YoY: `ctx.fin_ttm("net_profit_parent")` 算增长率
- `RevenueGrowthFactor` — income TTM YoY: `ctx.fin_ttm("revenue")` 算增长率
- `EarningsGrowthFactor` — 委托 `np_parent_growth`

**analyst.py**（2）：
- `AnalystEpsGrowthFactor` — `ctx.analyst("eps_mean")`
- `AnalystConsensusStrengthFactor` — `ctx.analyst("eps_*")` 相关字段

---

### Group 2: financials #1-15（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~406-1260 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~300 |
| **数据源** | financial (income/balance/cashflow), valuation, finance_indicators |

**因子清单**：`OperateNetIncomeFactor`, `PEGFactor`, `AccountReceivableTurnoverFactor`, `AccountsPayableTurnoverDaysFactor`, `AdjustedProfitFactor`, `AdjustedProfitPerShareFactor`, `AdministrationExpenseTTMFactor`, `AssetImpairmentLossTTMFactor`, `CapitalReserveFundPerShareFactor`, `CashAndEquivalentsPerShareFactor`, `CashFlowToPriceRatioFactor`, `CashflowPerShareTTMFactor`, `EBITFactor`, `EBITDAFactor`, `EPSFactor`

**关键模式**：
- 单表字段：`_get_col(df, "field")` → `ctx.fin("field")`
- TTM：`_ttm(series)` → `ctx.fin_ttm("field")`
- 多表比值：`income["profit"] / balance["equity"]` → `ctx.fin("profit") / ctx.fin("equity")`
- 委托：`PEGFactor` 调用 `np_parent_company_owners_ttm` → 改用 `compute_batch(..., _ctx=ctx)`
- EPS 有三层回退（`get_finance_indicators` → income → income+balance），需确认 `_data_loaders` 中 `get_finance_indicators` 字段

---

### Group 3: financials #16-30（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~1316-2004 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~300 |

**因子清单**：`FinancialExpenseTTMFactor`, `FinancialAssetsFactor`, `FinancialLiabilityFactor`, `FinancingCashGrowthRateFactor`, `GoodsSaleCashTTMFactor`, `GrossIncomeRatioFactor`, `GrossProfitMarginPctFactor`, `GrossProfitTTMFactor`, `IncNetProfitYOYFactor`, `IncOpProfitYOYFactor`, `IncReturnFactor`, `IncRevenueYOYFactor`, `IncTotalRevenueYOYFactor`, `InterestCarryCurrentLiabilityFactor`, `InterestFreeCurrentLiabilityFactor`, `InventoryTurnoverFactor`, `InventoryTurnoverDaysFactor`

**关键模式**：
- YoY：`ctx.fin_yoy("field")`（如 `IncNetProfitYOYFactor`, `IncRevenueYOYFactor`）
- 委托因子：`FinancingCashGrowthRateFactor`, `IncReturnFactor` 改委托为 batch

---

### Group 4: financials #31-45（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~2059-2856 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~300 |

**因子清单**：`NetAssetGrowthRateFactor`, `NetAssetPerShareFactor`, `NetAssetsPerShareFactor`, `NetDebtFactor`, `NetFinanceCashFlowTTMFactor`, `ShortTermPredictedEarningsGrowthFactor`, `LongTermPredictedEarningsGrowthFactor`, `PredictedEarningsToPriceRatioFactor`, `NetInterestExpenseFactor`, `NetInvestCashFlowTTMFactor`, `NetOperateCashFlowPerShareFactor`, `NetOperateCashFlowTTMFactor`, `NetOperateCashflowGrowthRateFactor`, `NetProfitMarginPctFactor`, `NetProfitRatioFactor`, `NetProfitTTMFactor`, `NetWorkingCapitalFactor`

**特殊注意**：
- `ShortTerm/LongTermPredictedEarningsGrowthFactor` 使用 `get_analyst_forecast` → `ctx.analyst("field")`
- `PredictedEarningsToPriceRatioFactor` 使用 analyst + stock_daily (close)

---

### Group 5: financials #46-60（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~2909-3572 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~300 |

**因子清单**：`NonOperatingNetProfitTTMFactor`, `NonRecurringGainLossFactor`, `NpParentCompanyOwnersTTMFactor`, `OCFTOOpProfitFactor`, `OCFTORevenueFactor`, `OperatingAssetsFactor`, `OperatingCostTTMFactor`, `OperatingCycleFactor`, `OperatingLiabilityFactor`, `OperatingProfitPerShareFactor`, `OperatingProfitPerShareTTMFactor`, `OperatingProfitTTMFactor`, `OperatingRevenuePerShareFactor`, `OperatingRevenuePerShareTTMFactor`

**关键模式**：
- `OperatingCycleFactor` 代理两个 turnover factor，需改委托
- `OperatingAssetsFactor` / `OperatingLiabilityFactor` 委托其他因子

---

### Group 6: financials #61-75（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~3626-4128 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~300 |

**因子清单**：`OperatingRevenueTTMFactor`, `RetainedEarningsFactor`, `RetainedEarningsPerShareFactor`, `RetainedProfitPerShareFactor`, `RNOATTMFactor`, `ROAEBITTTMFactor`, `ROAPctFactor`, `ROATTMFactor`, `ROEFactor`, `ROEPctFactor`

**关键模式**：ROA/ROE/ROIC 类——income + balance 多表运算 + TTM

---

### Group 7: financials #76-88（13 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/financials.py` |
| **行范围** | 类定义行 ~4192-4952 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~260 |

**因子清单**：`ROICTTMFactor`, `SaleExpenseTTMFactor`, `SalesToPriceRatioFactor`, `SurplusReserveFundPerShareFactor`, `TotalAssetGrowthRateFactor`, `TotalAssetTurnoverFactor`, `TotalOperatingCostPerShareFactor`, `TotalOperatingCostTTMFactor`, `TotalOperatingRevenuePerShareFactor`, `TotalOperatingRevenuePerShareTTMFactor`, `TotalOperatingRevenueTTMFactor`, `TotalProfitGrowthRateFactor`, `TotalProfitTTMFactor`, `ValueChangeProfitTTMFactor`

---

### Group 8: style_quality #1-17（17 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/style_quality.py` |
| **行范围** | 类定义行 ~281-1163 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~340 |

**因子清单**：`ACCAFactor`(委托), `DEGMFactor`, `DEGM8YFactor`(委托), `DSRIFactor`, `GMIFactor`, `LVGIFactor`, `MLEVFactor`(含 valuation), `OperatingCycleFactor`(委托), `ROAEBITTTMFactor`, `SGAIFactor`, `SGIFactor`, `AccountReceivableTurnoverDaysFactor`(委托), `AccountReceivableTurnoverRateFactor`, `QualityAccountsPayableTurnoverDaysFactor`(委托), `AccountsPayableTurnoverRateFactor`, `AdjustedProfitToTotalProfitFactor`, `AdminExpenseRateFactor`

**模式与 financials.py 相同**，仅字段名可能不同。

---

### Group 9: style_quality #18-34（17 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/style_quality.py` |
| **行范围** | 类定义行 ~1163-2031 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~340 |

**因子清单**：`CashRateOfSalesFactor`(cashflow+income), `CashToCurrentLiabilityFactor`, `CFOToEVFactor`(含 valuation), `CurrentAssetTurnoverRateFactor`, `CurrentRatioFactor`, `DebtToAssetRatioQualityFactor`, `DebtToEquityRatioFactor`(raw df), `DebtToTangibleEquityRatioFactor`, `EquityToAssetRatioFactor`(raw df), `EquityToFixedAssetRatioFactor`, `EquityTurnoverRateFactor`, `FinancialExpenseRateFactor`, `FinancialLiabilityFactor`(raw df), `FixedAssetRatioFactor`, `FixedAssetsTurnoverRateFactor`, `GoodsServiceCashToOperatingRevenueTTMFactor`, `GrossIncomeRatioTTMQualityFactor`, `IntangibleAssetRatioFactor`

---

### Group 10: style_quality #35-51（17 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/style_quality.py` |
| **行范围** | 类定义行 ~2080-2838 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~340 |

**因子清单**：`InventoryTurnoverDaysFactor`(委托), `InventoryTurnoverRateFactor`, `InvestIncomeAssociatesToTotalProfitFactor`, `LeverageQualityFactor`(raw df), `LiquidityFactor`(委托), `LongDebtToAssetRatioFactor`, `LongDebtToWorkingCapitalRatioFactor`, `LongTermDebtRatioFactor`(raw df), `LongTermDebtToAssetRatioQualityFactor`, `MaximumMarginFactor`(委托), `NetNonOperatingIncomeToTotalProfitFactor`, `NetOperateCashFlowToAssetFactor`, `NetOperateCashFlowToNetDebtFactor`, `NetOperateCashFlowToOperateIncomeFactor`, `NetOperateCashFlowToTotalCurrentLiabilityFactor`, `NetOperateCashFlowToTotalLiabilityFactor`

---

### Group 11: style_quality #52-68（17 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/style_quality.py` |
| **行范围** | 类定义行 ~2838-3762 |
| **难度** | ⭐⭐⭐ 高 |
| **预估新增行数** | ~340 |

**因子清单**：`NetProfitRatioQualityFactor`, `NonCurrentAssetRatioFactor`, `OperatingCostToOperatingRevenueRatioFactor`, `OperatingProfitRatioFactor`, `OperatingProfitToOperatingRevenueFactor`, `OperatingProfitToTotalProfitFactor`, `OperatingTaxToOperatingRevenueRatioTTMFactor`, `ProfitMarginTTMFactor`, `QuickRatioFactor`(raw df), `ROATTMQualityFactor`, `ROATTM8YFactor`(委托), `ROETTMQualityFactor`, `ROETTM8YFactor`(委托), `ROICTTMQualityFactor`, `SaleExpenseToOperatingRevenueFactor`, `TotalAssetTurnoverRateFactor`, `TotalProfitToCostRatioFactor`

---

### Group 12: guosheng proxies（20 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/guosheng.py` |
| **行范围** | `_ProxyFactor` 子类 (~197-1555) |
| **难度** | ⭐ 低 |
| **预估新增行数** | ~150 |

**因子清单**（全部是代理，20 个）：
`_DebtAssetRatioProxy`, `_DividendYieldProxy`, `_BpProxy`, `_EpProxy`, `_CfpProxy`, `_SpProxy`, `_RoeProxy`, `_RoaProxy`, `_RoicProxy`, `_YoYTotalAssetsProxy`, `_YoYNPProxy`, `_YoYORProxy`, `_YoYOPProxy`, `_EpsAdjustProxy`, `_GrossMarginRatioProxy`, `_GrossProfitProxy`, `_IlliqProxy`, `_TurnoverMean1mProxy`, `_AssetTurnoverProxy`, `_Mom1yProxy`

**模式**：每个代理只需覆写 `compute_batch`，通过 `FactorRegistry.get(target).compute_batch(..., _ctx=_ctx)` 完成委托。

---

### Group 13: guosheng ExpressionFactors + custom #26-35（15 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/guosheng.py` |
| **行范围** | ~358-766 |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~250 |

**ExpressionFactors**（5）：`clo_5d_60d`, `close_max_div_min_1m`, `amt_1m_3m`, `ln_volume_mean_1m`, `return_max_1m`
- 这些调用表达式引擎 + `get_stock_daily()`。迁移时需让表达式引擎接受 PanelContext 或保持原样（纯 OHLCV 链式）。

**Custom factors**（10）：
`_CurrentRatioFactor`, `_YoYBpsFactor`, `_YoYorpsFactor`, `_YoYepsFactor`, `_YoYTotEquityFactor`, `_YoYorpsQFactor`, `_YoYepsQFactor`, `_YoYocfpsFactor`, `_YoYocfpsQFactor`, `_YoYnpQFactor`

- YoY/QoQ per share 因子：使用 `ctx.fin("field")` + `ctx.fin_ttm/yoy/qoq`

---

### Group 14: guosheng custom #36-48（13 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/guosheng.py` |
| **行范围** | ~745-1460 |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~250 |

**因子清单**：`_YoYorQFactor`, `_YoYopQFactor`, `_YoYocfFactor`, `_YoYocfQFactor`, `_YoYroeFactor`, `_GrossProfitAssetsFactor`, `_CurrentLiabRatioFactor`, `_FCFFPFactor`(含 valuation), `_OCFPFactor`(含 valuation), `_CorrCloseTurnoverFactor`(OHLCV), `_SafexpOperrevFactor`, `_AdmExpRatioFactor`, `_BpsFactor`, `_CurrencyRatioFactor`

---

### Group 15: guosheng custom #49-56（8 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/guosheng.py` |
| **行范围** | ~1352-1813 |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~160 |

**因子清单**：`_InvTurnoverFactor`, `_FinaExpRatioFactor`, `_FixRatioFactor`, `_NetworkcapAssetsFactor`, `_MoneycapAssetsFactor`, `_Reverse1mFactor`(OHLCV), `_GsRetStd20Factor`(OHLCV)

---

### Group 16: barra.py 非 OHLCV（8 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/barra.py` |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~200 |

**因子清单**（不含已有 compute_batch 的 Beta/ResidualVolatility）：
- `EarningsYieldFactor` — valuation + income
- `BookToPriceFactor` — valuation + balance
- `SizeFactor` — valuation (log market_cap)
- `NonLinearSizeFactor` — valuation (size 平方/立方)
- `ProfitabilityFactor` — balance + income
- `GrowthFactor` — income YoY
- `LeverageFactor` — balance
- `MomentumFactor` — 已有部分 OHLCV compute_batch，需补充非 OHLCV 部分

---

### Group 17: events.py（7 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/events.py` |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~140 |

**因子清单**：
- `ShareholderCountChangeFactor` — `ctx.evt("shareholder_*")`
- `DividendYieldTrailingFactor` — `ctx.evt("dividend_*")` + `ctx.val("market_cap")`
- `PledgeRiskScoreFactor` — `ctx.evt("pledge_*")`
- `RestrictedUnlockImpactFactor` — `ctx.evt("restricted_*")` + `ctx.val("market_cap")`
- `PerformanceSurpriseFactor` — `ctx.evt("forecast_*")`
- `RepurchaseIntensityFactor` — `ctx.evt("repurchase_*")` + `ctx.val("market_cap")`
- `AuditOpinionScoreFactor` — `ctx.evt("audit_*")`

**注意**：需确认 `_data_loaders.load_events_columns` 返回的具体字段名（可能带 `events_` 前缀）。

---

### Group 18: northbound.py（4 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/northbound.py` |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~120 |

**因子清单**：
- `NorthNetInflowFactor` — `ctx.bcast("north_*")`
- `NorthFlowRatioFactor` — `ctx.bcast("north_*")` + `ctx.turnover_rate` / `ctx.amount`
- `NorthMomentumFactor` — `ctx.bcast("north_*")`
- `NorthStockFlowFactor` — `ctx.bcast("north_*")`

**注意**：需确认北向资金数据在 `_data_loaders` 中的字段名（broadcast vs events 的划分）。

---

### Group 19: news_factors.py（14 factors）

| 属性 | 值 |
|------|-----|
| **文件** | `factors/news_factors.py` |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~280 |

**因子清单**：
- `NewsSentimentTrendFactor` — `ctx.bcast("news_sentiment_*")`
- `NewsVolumeFactor` — `ctx.bcast("news_volume_*")`
- `NewsBurstIntensityFactor` — `ctx.bcast("news_*")`
- `NewsHeatRankFactor` — `ctx.bcast("stock_hot_rank_*")`
- `AnalystRatingScoreFactor` — polling 风格，需特殊处理或保持原样
- `AnalystRatingChangeFactor` — 同上
- `AnalystAttentionFactor` — 同上
- `InsiderBuyIntensityFactor` — `ctx.bcast("insider_*")` + `ctx.val("market_cap")`
- `InsiderSellIntensityFactor` — 同上
- `InsiderNetRatioFactor` — `ctx.bcast("insider_*")`
- `ContractAmountImpactFactor` — `ctx.bcast("contract_*")`
- `AnnouncementCountFactor` — `ctx.bcast("announcement_*")`
- `QASentimentFactor` — `ctx.bcast("qa_*")`
- `PolicyExposureFactor` — `ctx.bcast("policy_*")` + `ctx.ind_is("银行")`

---

### Group 20: 集成测试 + 等价性验证

| 属性 | 值 |
|------|-----|
| **文件** | `tests/test_migration_equivalence.py`, `tests/test_vectorize_integration.py` |
| **难度** | ⭐⭐ 中 |
| **预估新增行数** | ~300 |

**任务**：
1. 扩展 `test_migration_equivalence.py` — 为非 OHLCV 因子添加等价性测试（mock 数据 + 新旧对比）
2. 验证 `_data_loaders` 中的字段名是否与因子代码中 `_get_col(df, "field")` 的字段名一致
3. 为每个迁移 group 添加至少一个代表性因子的端到端测试

**测试模板**：
```python
def test_factor_XXX_batch_equivalence(ctx_with_data):
    """验证 compute_batch 与逐 symbol compute 输出一致。"""
    factor = FactorRegistry.get("factor_name")
    old = {}
    for sym in symbols:
        old[sym] = factor.compute(sym, end_date)
    new = factor.compute_batch(symbols, end_date, _ctx=ctx_with_data)
    for sym in symbols:
        np.testing.assert_allclose(old[sym].values, new[sym].values,
                                    atol=1e-8, rtol=1e-5, equal_nan=True)
```

---

## 执行流程（每个 agent 操作步骤）

### Step 1: 阅读理解（~10 分钟）
1. 读取分配的因子文件对应行范围
2. 对每个因子，理解 `compute()` 方法的逻辑
3. 识别数据访问模式（`get_financial`, `get_valuation`, `get_analyst_forecast`, 委托, 等）
4. 确认 `_data_loaders.py` 中对应字段的命名约定

### Step 2: 实现 compute_batch（~20-40 分钟）
1. 按照统一模板添加 `compute_batch()` 方法
2. 将 per-symbol 数据源调用映射到 `ctx.*` 访问器
3. 将 pandas 运算转换为 numpy 向量化运算
4. 对委托因子，改为调用目标因子的 `compute_batch(..., _ctx=ctx)`

### Step 3: 基本验证（~10 分钟）
1. 运行为分配因子编写的等价性测试
2. 运行 `pytest -v -x tests/test_migration_equivalence.py` 确认已有测试仍然通过
3. 运行 `ruff check <file> && ruff format <file>` 确保代码风格一致

---

## 数据字段映射参考

### Financial（income/balance/cashflow）

通过 `ctx.fin("field")` 访问，字段名由 `_data_loaders.load_financial_columns` 定义：

| 原始表 | 前缀 | 示例字段名 |
|--------|------|-----------|
| income | `income_`（如果 normalize_tables=True） | `income_net_profit`, `income_revenue` |
| balance | 无前缀 | `total_assets`, `total_equity`, `total_liabilities` |
| cashflow | `cf_` | `cf_net_operate_cash_flow` |

**注意**：`_data_loaders.py` 中的 `normalize_tables=True` 会通过 `_normalize_income/balance/cashflow` 对三表进行字段标准化，同时 `_merge_financial_tables` 为收入表加 `income_` 前缀、为现金流表加 `cf_` 前缀。迁移时需要确认当前因子代码使用的字段名是否与这些命名一致。

### Valuation

`ctx.val("field")`：`pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio`, `market_cap`, `circulating_market_cap` 等。

### Broadcast

`ctx.bcast("field")`：`macro_cpi`, `macro_ppi`, `macro_m2`, `sentiment_*`, `news_*`, `index_close` 等。

### Events

`ctx.evt("field")`：`shareholder_*`, `pledge_*`, `restricted_*`, `forecast_*`, `repurchase_*`, `audit_*`, `dividend_*` 等。

### Industry

`ctx.ind_is("银行")`：返回 bool ndarray。

### Analyst

`ctx.analyst("field")`：`eps_mean`, `eps_max`, `eps_min` 等。

---

## 风险与注意事项

1. **字段名不匹配**：`_data_loaders` 返回的字段名可能含前缀（如 `income_net_profit` vs `net_profit`）。每个 agent 需先阅读 `_data_loaders.py:1-100` 确认命名约定。

2. **委托因子链**：A → B → C 的委托链中，如果 B 尚未迁移 `compute_batch`，则 A 的委托会回退到旧的逐 symbol `compute()`。不建议第一批迁移所有委托因子——留到后续批次。

3. **ExpressionFactors**（Group 13）：表达式引擎内部调用 `get_stock_daily()`，迁移需让表达式引擎接受 PanelContext 作为数据源。如果难度过高，可暂时跳过改为后续处理。

4. **raw df 因子**（style_quality.py 中未使用 `_normalize_*` 的因子）：数据未标准化，迁移时直接用 `ctx.fin("field")`（已由 `_data_loaders` 对齐到交易日）。

5. **get_finance_indicators**：`EPSFactor` 等因子优先使用此接口，回退到 raw financials。需确认 `_data_loaders` 中包含此数据源或提供回退逻辑。

6. **文件级合并冲突**：多个 agent 修改同一文件（financials.py 6 个 agent, style_quality.py 4 个 agent, guosheng.py 4 个 agent），每个 agent 操作不同的行范围。建议先顺序执行（或至少最后合并时做 `fixup commit`）。

---

## 总体统计

| 维度 | 数值 |
|------|------|
| 总子任务数 | 20 |
| 总因子数 | ~190 |
| 修改文件数 | 11（含 2 个测试文件） |
| 预估总新增代码行 | ~4,500 |
| 可并行度 | **100%**（全部 20 group 独立、非重叠行范围） |
| 最复杂 | Group 2-7（financials.py 财务因子，需处理多表运算、TTM、缓存等） |
| 最简单 | Group 1（style_value/growth/analyst）、Group 12（guosheng proxies） |
