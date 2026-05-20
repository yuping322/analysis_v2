# 财务因子 Cube 迁移 第二阶段方案

> status: 执行中（第二批 10 agent 并行已完成）  
> 已完成：37/88 个实际因子从 `FactorBase` → `Factor`/Cube base  
> 第二阶段范围：financials.py 中 51 个因子仍在 `FactorBase`

## 一、现状（实际代码状态）

### 已迁移（37/88）

目前 `financials.py` 中已从 `FactorBase` 迁至 `Factor` 或 Cube 基类的因子：

| 基类 / 方式 | 因子数 | 因子 |
|---|---|---|
| `FinancialCubePassthroughPerShareDualFallbackFactor` | 4 | AdjustedProfitPerShare, CashAndEquivalentsPerShare, NetAssetPerShare, NetAssetsPerShare |
| `FinancialCubeTTMPerShareDualFallbackFactor` | 4 | CashflowPerShareTTM, EPSTTM, OperatingRevenuePerShareTTM, TotalOperatingRevenuePerShareTTM |
| `FinancialCubePassthroughPerShareDualFallbackFactor` | 1 | OperatingRevenuePerShare |
| `FinancialIncomeCubeTTM` | 10 | AdminExpenseTTM, AssetImpairmentLossTTM, FinancialExpenseTTM, OperatingCostTTM, OperatingProfitTTM, SaleExpenseTTM, TotalOperatingCostTTM, TotalOperatingRevenueTTM, TotalProfitTTM, ValueChangeProfitTTM |
| `FinancialCashflowCubeTTM` | 4 | GoodsSaleCashTTM, NetFinanceCashFlowTTM, NetInvestCashFlowTTM, NetOperateCashFlowTTM |
| `FinancialCubeTTMOverBalanceAvgFactor` | 2 | ROATTMFactor, ROAEBITTTMFactor |
| `Factor` + 自定义 `evaluate` | 11 | EBITDA, EBIT, NetInterestExpense, FinancialAssets, NetWorkingCapital, NonOperatingNetProfitTTM, NonRecurringGainLoss, RetainedEarnings, OperatingCycle, GrossIncomeRatio, GrossProfitTTM |
| `Factor` + 自定义 `evaluate`（TTM→YoY） | 3 | FinancingCashGrowthRate, NetOperateCashflowGrowthRate, TotalProfitGrowthRate |
| `Factor` + 自定义（balance YoY） | 2 | NetAssetGrowthRate, TotalAssetGrowthRate |
| `Factor` + custom 多列 | 2 | InterestFreeCurrentLiability, NetDebt |

> 注：其余 78 个因子仍为 `FactorBase` + `compute()`，含已配 `compute_batch` 的 TTM 因子（如 AdminExpenseTTM、OperatingProfitTTM 等）。  
> 这些 `compute_batch` 与 cube 路径等价，迁移本质是**将 `compute()` 转换为 `inputs` + `evaluate()`**，batch 行为不变。

### 基础设施已就绪

| 文件 | 新增内容 |
|---|---|
| `financial_cube_bases.py` | `FinancialCubePassthroughPerShareDualFallbackFactor`, `FinancialCubeTTMPerShareDualFallbackFactor` |
| `financial_panel_utils.py` | `quarterly_shift1_avg_to_panel`, `panel_yoy_shift_to_panel`, `cum_over_avg_to_panel` |
| `financials.py` imports | `Factor`, `DataContext`, `ClassVar`, 两类新基类, `cum_over_avg_to_panel` |

### 剩余（78/88）

按迁移难度分为 6 类。

## 二、分类与迁移方案

### A 类 — Dual-Fallback PerShare（已完成 ✅）

已新增 2 个 base class，覆盖 9 个因子。全部已迁移。

基类（`financial_cube_bases.py`）：

| Base Class | 功能 |
|---|---|
| `FinancialCubePassthroughPerShareDualFallbackFactor` | 两列回退 / total_shares，含 `_primary_is_ratio` 标记 |
| `FinancialCubeTTMPerShareDualFallbackFactor` | 两列回退 TTM / total_shares |

已迁移因子：

| 因子 | primary | fallback |
|---|---|---|
| `AdjustedProfitPerShareFactor` | `income_adjusted_net_profit` | `income_net_profit` |
| `CashAndEquivalentsPerShareFactor` | `cash_equivalents` | `monetary_fund` |
| `NetAssetPerShareFactor` | `equity_parent` | `total_equity` |
| `NetAssetsPerShareFactor` | `net_assets_per_share`（ratio=True） | `total_equity` |
| `OperatingRevenuePerShareFactor` | `income_operating_revenue` | `income_total_revenue` |
| `EPSTTMFactor` | `income_net_profit_parent` | `income_net_profit` |
| `OperatingRevenuePerShareTTMFactor` | `income_operating_revenue` | `income_total_revenue` |
| `TotalOperatingRevenuePerShareTTMFactor` | `income_total_revenue` | `income_operating_revenue` |
| `CashflowPerShareTTMFactor` | `cf_net_increase_cash` | `cf_operating_cash_flow` |

---

### B 类 — 自定义 evaluate（~12 个）

核心逻辑独特，无法用模板，适合手写 `evaluate` + cube `inputs`。每因子约 15 行。

#### B1: 多列加减汇总（5 个）

`FinancialAssetsFactor` 已完成（`Factor` + 自定义 `evaluate`）。剩余 4 个模式类似：

| 因子 | 公式 | 状态 |
|---|---|---|
| `EBITDAFactor` | net_profit + tax + interest + depreciation + amortization | 待迁 |
| `InterestFreeCurrentLiabilityFactor` | sum(8 balance 列) | 待迁 |
| `NetDebtFactor` | short_term_loan + long_term_debt + bonds - cash | 待迁 |
| `TotalOperatingCostPerShareFactor` | total_cost/shares, 回退 sum(4)/shares | 待迁 |

#### B2: 跨表均值周转率（5 个）

工具函数 `cum_over_avg_to_panel` 已就绪。以下因子可直接复用：

| 因子 | 公式 | 状态 |
|---|---|---|
| `AccountReceivableTurnoverFactor` | revenue / avg(AR, 2Q) | 待迁 |
| `InventoryTurnoverFactor` | cost / avg(inventory, 2Q) | 待迁 |
| `InventoryTurnoverDaysFactor` | 365 / inventory_turnover | 待迁 |
| `AccountsPayableTurnoverDaysFactor` | 360 / (cost / avg(AP, 2Q)) | 待迁 |
| `TotalAssetTurnoverFactor` | revenue / avg(total_assets, 2Q) | 待迁 |

#### B3: RNOA/ROIC TTM（2 个）

| 因子 | TTM 分子 | 分母 | 分母构造 |
|---|---|---|---|
| `RNOATTMFactor` | `income_total_profit` | avg(NOA, 2Q) | NOA = total_assets - current_liabilities |
| `ROICTTMFactor` | `income_total_profit` | avg(IC, 2Q) | IC = total_equity + total_liabilities - accounts_payable |

**实现思路**: 在 evaluate 中先对分母各列做差值，再对差值列做 `(col + shift(4)) / 2`（ROIC 用 shift(4)，与现有 `compute_batch` 一致）。

**工作量**: ~12 因子 × 30 行 = ~360 行

---

### C 类 — 交叉因子调用（~10 个）

这些因子通过 `FactorRegistry.get().compute()` 调用其他因子。迁移方式有两种：

**方案 C1（推荐）**: 改 cube path，直接引用 cube 列计算，不依赖其他因子。

| 因子 | 当前依赖 | cube 方案 |
|---|---|---|
| `FinancingCashGrowthRateFactor` | `net_finance_cash_flow_ttm` | 读 `cf_financing_cash_flow` → TTM → YoY (即 FinancialCubeYoYGrowthFactor) |
| `NetOperateCashflowGrowthRateFactor` | `net_operate_cash_flow_ttm` | 读 `cf_operating_cash_flow` → TTM → YoY |
| `TotalProfitGrowthRateFactor` | `total_profit_ttm` | 读 `income_total_profit` → TTM → YoY |
| `IncReturnFactor` | `roe_pct` (非 cube) | **特殊**: roe_pct 自身有 indicators 回退，需先迁移 roe_pct 或保留 |
| `FinancialLiabilityFactor` | `interest_free_current_liability` | 可在 cube 内直接计算: `current_liabilities − ifc` |
| `InterestCarryCurrentLiabilityFactor` | `interest_free_current_liability` | 同上 |
| `OperatingAssetsFactor` | `financial_assets` | 读 cube 列直接计算: `total_assets − financial_assets` |
| `OperatingLiabilityFactor` | `financial_liability` | 读 cube 列直接计算 |
| `RetainedEarningsPerShareFactor` | `retained_earnings` (已迁) | 读 `surplus_reserve` + `undistributed_profit` → / total_shares |

**方案 C2（备选）**: 保持 `FactorRegistry.get()` 调用不变，只改写为自定义 evaluate，在 evaluate 内部用 chain 方式从 ctx 读取数据后计算。

**评估**: C1 更干净但工作量大，C2 改动小但保持耦合。建议 GrowthRate 类（前 3 个）走 C1（因为它们本质就是 TTM→YoY），其余走 C2 或保留原 `compute`。

**工作量**: 3 个 × 10 行 (C1) + 7 个 × 20 行 (C2) = ~170 行

---

### D 类 — 多源回退（~7 个）

需要从 `finance_indicators` 或 `valuation` 表取值，cube 中没有这些表的数据。

| 因子 | 优先数据源 | 回退数据源 |
|---|---|---|
| `EPSFactor` | `finance_indicators.eps` | `income.eps` → `net_profit / total_shares` |
| `GrossProfitMarginPctFactor` | `finance_indicators.gross_profit_margin × 100` | `(rev − cost) / rev × 100` |
| `NetProfitMarginPctFactor` | `finance_indicators.net_profit_margin × 100` | `net_profit / rev × 100` |
| `ROAPctFactor` | `finance_indicators.roa × 100` | `net_profit / avg(total_assets) × 4 × 100` |
| `ROEPctFactor` | `finance_indicators.roe × 100` | `net_profit / avg(total_equity) × 4 × 100` |
| `CashFlowToPriceRatioFactor` | `valuation.pcf_ratio` (→ `1/pcf`) | — |
| `SalesToPriceRatioFactor` | `valuation.ps_ratio` (→ `1/ps`) | — |

**方案**: 
- `finance_indicators` 回退类：保留 `compute()` 不变，暂不迁移。cube path 无法处理跨数据源回退。
- `valuation` 直接取值类：若 cube 中有 valuation 字段（`pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio`），可仿 `FinancialCubePassthroughFactor` 做 passthrough 后再 `safe_divide(1.0, v)`。

**决策**: 暂不迁移，待 cube 支持 `finance_indicators` 和 valuation 表后再统一处理。

---

### E 类 — 其他无法模板化的特殊因子（~6 个）

| 因子 | 原因 |
|---|---|
| `PEGFactor` | 多源 (valuation.pe + np_parent_ttm factor)，条件逻辑复杂 (PE>0 & growth>0) |
| `ShortTermPredictedEarningsGrowthFactor` | 分析师预测数据 (analyst_forecast)，cube 不支持 |
| `LongTermPredictedEarningsGrowthFactor` | 同上 |
| `PredictedEarningsToPriceRatioFactor` | 分析师预测 + 日线行情 |
| `GrossIncomeRatioFactor` | `(rev − cost) / rev`——非简单除法，需在 evaluate 中做减法和除法 |
| `GrossProfitTTMFactor` | TTM(rev − cost)——需对差值做 TTM，不是单列 TTM |
| `NetAssetGrowthRateFactor` | shift(3) 而非 shift(4)，需特殊处理 |
| `TotalAssetGrowthRateFactor` | balance 列 shift(4) YoY——非 TTM-based |
| `ROEFactor` | 2Q 均值 denominator，非 TTM，非 cube 模板 |

**方案**: 各写 20-30 行自定义 `evaluate` + cube `inputs`。`GrossIncomeRatioFactor` 和 `GrossProfitTTMFactor` 因涉及 income 累积列，需先在 cube 中做差值再处理。

---

## 三、剩余执行顺序

已完成 37 个（42%），剩余 51 个（58%），分组如下：

| 优先级 | 类目 | 因子数 | 方式 | 说明 |
|---|---|---|---|---|
| **P0** | TTM + CF TTM 模板 | ~10 | 改继承 | 可套 `FinancialIncomeCubeTTM` / `FinancialCashflowCubeTTM` / `FinancialCubePassthroughFactor` |
| **P1** | PerShare + YoY 模板 | ~8 | 改继承 | 可套 `FinancialCubePassthroughPerShareFactor` / `FinancialCubeYoYGrowthFactor` / `FinancialIncomeCubeTTMPerShareFactor` |
| **P2** | B1/B2 剩余 | ~9 | `Factor` + `evaluate` | EBITDA, NetDebt, InterestFreeCurrentLiability, TotalOperatingCostPerShare, AccountReceivableTurnover, InventoryTurnover, InventoryTurnoverDays, AccountsPayableTurnoverDays, TotalAssetTurnover |
| **P3** | C 类交叉 | ~5 | 手写 `evaluate` | FinancialLiability, InterestCarryCurrentLiability, OperatingAssets, OperatingLiability, RetainedEarningsPerShare |
| **P4** | Yield + ratio | ~4 | 改继承 | OCFTOOpProfit, OCFTORevenue, NetProfitRatio, OperatingProfitPerShareTTM |
| **P5** | TTM dual-fallback | ~2 | 改继承 | NpParentCompanyOwnersTTM, NetProfitTTM |
| **Defer** | D 类 + 分析师 + PEG | ~7 | 保留 | EPS, GrossProfitMarginPct, NetProfitMarginPct, ROAPct, ROEPct, CashFlowToPriceRatio, SalesToPriceRatio, PEG, ShortTerm/LongTermPredicted, PredictedEarningsToPriceRatio |
| **Defer** | 其他 | ~2 | 保留 | NetOperateCashFlowPerShare, CapitalReserveFundPerShare, SurplusReserveFundPerShare |

**总计**: 剩余 ~40 个实际可迁因子 + ~11 个 Defer，预计 **~3-4h** 完成。

## 四、附录：已新增的共用函数

### `financial_panel_utils.py`

已实现 3 个新函数：

| 函数 | 用途 |
|---|---|
| `quarterly_shift1_avg_to_panel(dates, symbols, values, shift_periods=1)` | balance 列 → (val + val.shift(n)) / 2 → ffill 回日频（B2 分母） |
| `panel_yoy_shift_to_panel(dates, symbols, values, shift_periods=4, multiply_100=False)` | balance 列 → val/val.shift(n) - 1（E 类 YoY，可指定 shift(3)） |
| `cum_over_avg_to_panel(dates, symbols, cum_values, balance_values, shift_periods=1)` | cumulative / avg(balance, shift(n)) — 周转率分子/分母联合计算 |

需新增（E 类）：

| 函数 | 用途 |
|---|---|
| `cum_diff_ttm_to_panel`（待实现） | income 两列差值后做 TTM，用于 `GrossProfitTTMFactor` |
| `ttm_ratio` 模式的扩展 | 用于 `GrossIncomeRatioFactor`（差值/除法） |
