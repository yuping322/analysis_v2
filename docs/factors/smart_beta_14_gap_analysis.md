# 14 个 Smart Beta 因子在 analysis_v2 中的覆盖分析

> 生成时间: 2026-07-21
> 范围: 用户列出的 14 个 Smart Beta 因子（红利 / 红利低波 / 低波 / 质量成长 /
> 基本面 / GARP / PB-ROE / 现金流 / 特质波动率 / 负债倒数 / MGMT / PERF / BAB / QMJ）
> 目标: 回答两个问题
>   1. 当前系统里**是否已有**等价因子（已注册到 FactorRegistry）
>   2. 每个因子的**数据依赖**（来自 akshare / tushare 哪个表、哪个字段）
> 约束: 本次任务**只做分析，不写一行代码**

---

## 0. 一页结论（TL;DR）

- **直接可用 4 个**: #3 低波动、#7 PB-ROE、#10 负债倒数、#13 BAB
- **部分可用、需自合成 5 个**: #1 红利、#2 红利低波、#4 质量成长、
  #8 现金流（OCF 端齐 / FCF 端缺）、#9 特质波动率（已有更规范版本）
- **需新建复合因子 5 个**: #5 基本面 5 年 Z、#6 GARP、#11 MGMT、
  #12 PERF、#14 QMJ
  - 其中 #11 MGMT 数据缺口最严重（**无股票发行变动表** → "净股票发行"
    和 "复合股权发行" 两异象无法构造）
- **已知数据 Bug 提醒**: `dv_ratio` / `dv_ttm` 在 `stock_valuation` 表的
  tushare_backfill 来源 7.3M 行中缺失（Bug 23，见 AGENTS.md Known
  Limitations），需 `data sync bulk` 或 `scripts/data/fix_stock_valuation*.py`
  补齐后才能跑 #1 / #2 / #14 派息维

---

## 1. 总览对照表

| # | 因子名 | 系统是否存在 | 现有最接近的因子 | 依赖的源表 / 字段 |
|---|---|:---:|---|---|
| 1 | 红利因子（3 年平均股息率排名 + 连续 3 年分红） | ⚠ 部分（无 3 年均值） | `dividend_yield_ttm` / `dividend_yield_trailing` / `dividend_score` / `dividend_quality` / `dividend_stability` / `dividend_growth_3y` / `dividend_consistency_3y` | `stock_valuation.dv_ttm` / `dv_ratio`；`dividend.cash_dividend` |
| 2 | 红利低波（股息率 / 126d 波动率） | ⚠ 部分（无原生复合） | `dividend_yield_ttm` + `volatility_60` / `volatility_120` 自合成 | `stock_valuation.dv_ttm` + 日频 `close` |
| 3 | 低波动因子（-1× 年化波动率） | ✅ 完全等价 | `volatility_60` / `volatility_120` / `volatility_250` / `volatility_20`；`residual_volatility`；`gs_rolling_volatility` | 日频 `close` (`stock_daily`) |
| 4 | 质量成长（ROE_Z + 营收增速_Z + 净利增速_Z)/3 | ⚠ 部分（无原生三元复合） | `roe_ttm` + `revenue_growth` + `earnings_growth` + 类似复合 `growth_composite` / `growth_composite_z` / `growth_composite_score` | `finance_indicators.roe`；利润表 `revenue` / `net_profit` |
| 5 | 基本面因子（营收5Z + 现金流5Z + 净资产Z + 分红5Z)/4 | ❌ 不存在 | 各分量有 TTM / 当前值，无 5 年滚动 Z 版 | 利润表 revenue；现金流 `net_operate_cash_flow_ttm`；`bps` / `net_assets_per_share`；`dv_ttm` |
| 6 | GARP（PB分位-ROE分位 + PE分位-净利增速分位）取负 | ❌ 不存在 | 类似 `PB_ROE`（quality，非 GARP 公式）；`peg_ratio` / `PEG`（非分位差） | `stock_valuation.pb_ratio` / `pe_ratio`；`finance_indicators.roe`；净利增速 |
| 7 | PB-ROE 选股（BP分位 + ROE分位） | ✅ 存在 | `PB_ROE`（quality 类） | `stock_valuation.pb_ratio` + `finance_indicators.roe` |
| 8 | 现金流（OCF_TTM + FCF_TTM)/(2×总市值) | ⚠ 部分（OCF 有 / FCF 无） | `cash_flow_to_price_ratio` / `cfp` / `cfo_to_ev` / `ocfp` / `cash_earnings_to_price_ratio` | 现金流表 `n_cashflow_act` + `n_cashflow_inv_end`；`stock_valuation.market_cap` |
| 9 | 特质波动率（市值+PCF+Benchmark 三因子回归残差 std） | ✅ 存在且更规范 | `gs_ivol_60`（FF3 残差 std）；`gs_ivr_60`；`residual_volatility`（Barra） | 日频收益率 + 基准指数 + SMB/HML |
| 10 | 负债因子倒数（1/资产负债率） | ✅ 等价物 | `equity_ratio`（=1-资产负债率）；`debt_to_asset_ratio` 直接取倒数；`debt_to_equity_ratio` | `finance_indicators.debt_to_asset`（tushare `fina_indicator.debt_to_assets`；akshare `ZCFZL`） |
| 11 | MGMT 管理错定价（六异象截面均值） | ❌ 不存在 | 部分分量有：`ACCRUAL` / `total_asset_growth_rate` | 净股票发行（无）/ 复合股权发行（无）/ 应计（有）/ 净经营资产（无直接版）/ 资产增长（有）/ 投资资产比（无） |
| 12 | PERF 业绩错定价（五异象均值） | ❌ 不存在 | `M_SCORE` / `F_SCORE` / `altman_z` / `grossprofit` / `roa` / `momentum` 单异象均存在 | 同财务类 + Barra 动量；O-Score 缺 |
| 13 | BAB 押注低 Beta | ✅ 完全等价 | `bab`（= -beta），`analysis_v2/factors/barra.py:1552` | 日频 `close` + 基准指数 |
| 14 | QMJ 质量减垃圾 | ❌ 不存在（仅 `best_strategy_definitive.py:90` 注释提及） | 四维原料齐：盈利 `roe_ttm` / `roa_ttm` / `gross_profit_margin_pct`；成长 `earnings_growth` / `revenue_growth`；安全 `beta` / `leverage` / `debt_to_asset_ratio`；派息 `dividend_yield_ttm` / `dividend_yield_ratio` | 见各分量 |

---

## 2. 逐因子详解

### 因子 1 —— 红利（3 年平均股息率排名 + 连续 3 年现金分红）

- **现有版本**: `analysis_v2/factors/defense_dividend.py:135` 注册 6 个红利因子
  - `dividend_yield_ttm`（别名 `dv_ttm`）— TTM 股息率
  - `dividend_yield_trailing`（别名 `dv_ratio`）— 滚动股息率
  - `dividend_stability` — -CV(20d)
  - `dividend_growth_ttm` — `pct_change`
  - `dividend_score` — 收益率 + 稳定性 等权
  - `dividend_quality` — 三维合成（稳定性 + 增长 + 收益率）
- **3 年版**: `analysis_v2/factors/portfolio_dividend.py:159,244` 注册
  - `dividend_consistency_3y`（连续 3 年分红）
  - `dividend_growth_3y`（3 年增长率）
  - `dividend_payout_ratio`、`dividend_coverage`
- **缺口**: 无"**3 年均值股息率排名**" 原生因子
  - 可合成公式: `dividend_yield_ttm.rolling(252*3).mean().rank(pct=True)`
- **数据源**:
  - **tushare** `daily_basic` 字段 `dv_ttm` / `dv_ratio`，落本地为 `stock_valuation` 表（见 `analysis_v2/data/storage.py:449`，`session_cache.py:1245`）
  - **akshare** `stock_a_pe_and_pb` 返回股息率字段 → `daily/stock_valuation`
  - 分红明细: `get_dividend()` → `cash_dividend` / `ex_date`（`abstract_data_source.py:1337-1349`，`akshare_adapter.py:1278`）
- **已知 Bug 23**: `stock_valuation` 中 tushare_backfill 来源 7.3M 行**缺 `dv_ratio` 和 `dv_ttm` 列**，需 `data sync bulk` 重新拉取或 `scripts/data/fix_stock_valuation*.py` 补齐（详见 AGENTS.md Known Limitations）

### 因子 2 —— 红利低波（股息率 / 1 年波动率）

- **现状**: 无原生复合因子，但原料齐
- **合成方案**: `dividend_yield_ttm / volatility_120`（或 `volatility_60`）
- **所需因子**:
  - `dividend_yield_ttm`（见 §1）
  - `volatility_60` / `volatility_120` / `volatility_250`（`analysis_v2/factors/volatility_extended.py:287`）
- **数据源**: `stock_valuation.dv_ttm` + 日频 `close` → 对数收益率 std × √252

### 因子 3 —— 低波动因子（-1× 年化波动率）

- **完全等价**: `volatility_20` / `volatility_60` / `volatility_120` / `volatility_250` 注册在 `analysis_v2/factors/volatility_extended.py:287`
- **Barra 版**: `residual_volatility`（`analysis_v2/factors/barra.py`）
- **GS 量化版**: `gs_rolling_volatility`、`gs_volatility`、`gs_sharpe_ratio`、`gs_rolling_sortino`（`analysis_v2/factors/gs_quant_factors.py:421,500`）
- **数据源**: 日频 `close`（`stock_daily`，来自 tushare `daily` 或 akshare `stock_zh_a_hist`）→ `pct_change().std() × √252`
- **备注**: 用户公式使用 126 个交易日 ≈ 半年，对应 `volatility_120` 最接近；要精确 126d 可 `custom_factor()` 自定义窗口

### 因子 4 —— 质量成长（ROE_Z + 营收增速_Z + 净利增速_Z)/3

- **现状**: 无原生三元复合因子，但所有分量齐
- **ROE 候选**:
  - `roe_ttm`（financial）/ `roe_pct` / `roe_q` / `roe_ttm_8y`（quality）/ `yoy_roe`（guosheng）/ `ROE`（quality）/ `PBRATIO`（quality）
- **营收增速候选**:
  - `inc_revenue_yoy` / `inc_total_revenue_yoy`（growth）
  - `sales_growth` / `revenue_growth`（growth）
- **净利增速候选**:
  - `earnings_growth` / `np_parent_growth`（growth）
  - `inc_op_profit_yoy` / `total_profit_growth_rate`（financial）
- **类似复合（已存在）**:
  - `growth_composite`、`growth_composite_z`、`growth_composite_score`
  - `defense_composite.py:284` 起
- **数据源**:
  - **tushare** `fina_indicator`: `roe`、`q_profit_yoy`、`profits_yoy`、`or_yoy`、`op_yoy`
  - **akshare** 财务指标: `净资产收益率(%)`、`营业收入同比`、`净利润同比`
- **建议合成路径**: `analysis_v2.api.custom_factor()` 写三元等权 zscore

### 因子 5 —— 基本面因子（营收5Z + 现金流5Z + 净资产Z + 分红5Z)/4

- **现状**: **不存在**。所有分量有 TTM / 当前值，但**没有 5 年滚动窗口版**
- **原料清单**:
  - 营收: `total_operating_revenue_ttm` / `operating_revenue_ttm` / `operating_revenue_per_share_ttm`
  - 现金流: `net_operate_cash_flow_ttm` / `cashflow_per_share_ttm` / `net_operate_cash_flow_per_share`
  - 净资产: `net_assets_per_share` / `bps` / `bps_per_share` / `bps_ttm`
  - 分红: `dividend_yield_ttm`
- **数据源**:
  - **tushare**:
    - 利润表 `income`: `revenue`
    - 现金流量表 `cashflows`: `n_cashflow_act`（经营现金流）
    - 资产负债表 `balancesheet`: `total_hldr_eqy_exc_min_int`（净资产）
    - `daily_basic.dv_ttm`（股息率）
  - **akshare**: `stock_financial_report_sina` 系列
- **建议**: 自合成 5 年滚动 z-score 后等权平均

### 因子 6 —— GARP 成长合理估值

- **公式**: `-[(PB分位 - ROE分位)×0.5 + (PE分位 - 净利增速分位)×0.5]`
- **现状**: **不存在原生版**
- **类似（但公式不同）**:
  - `PB_ROE`（quality 类）— 不是 GARP 公式
  - `peg_ratio` / `PEG`（financial 类）— PE / 净利增速，但**不是分位差**
- **数据源**:
  - **tushare** `daily_basic`: `pb`、`pe_ttm`
  - **tushare** `fina_indicator`: `roe`、`netprofit_yoy`
  - **akshare** `stock_a_pe_and_pb` + `stock_financial_abstract`
- **建议**: `custom_factor()` 写截面分位差

### 因子 7 —— PB-ROE 选股（BP 分位 + ROE 分位）

- **存在**: 因子名 `PB_ROE`（注册在 quality 类，见 `analysis-v2 factor list`）
- **数据源**:
  - `stock_valuation.pb_ratio`（tushare `daily_basic.pb`；akshare `stock_a_pe_and_pb`）
  - `finance_indicators.roe`（tushare `fina_indicator.roe`；akshare 财务指标）

### 因子 8 —— 现金流因子（OCF_TTM + FCF_TTM)/(2×总市值）

- **现状**: **只有 OCF 部分，无 FCF 复合**
- **已有相关因子**:
  - `cash_flow_to_price_ratio`（别名"现金流市值比"，三处注册: `financials.py:1002`、`financials/liquidity.py:388`、`financials/per_share.py:1175`）
  - `cfp`（guosheng）、`ocfp`（guosheng）
  - `cfo_to_ev`（quality）
  - `cash_earnings_to_price_ratio`（financial）
  - `net_operate_cash_flow_per_share`（financial）
  - `cashflow_per_share_ttm`（financial）
- **缺口**: FCF（自由现金流）= OCF - CapEx，**无现成因子**
- **数据源**:
  - **tushare** `cashflows` 表:
    - `n_cashflow_act`（经营现金流 → OCF）
    - `n_cashflow_inv_end`（投资现金流，取负得资本开支 → CapEx）
  - **akshare** `stock_financial_report_sina` 现金流量表
  - `stock_valuation.market_cap`（总市值）

### 因子 9 —— 特质波动率（市值+PCF+Benchmark 三因子回归残差 std）

- **完全等价且更规范**: `gs_ivol_60`（FF3 三因子回归残差 std）
- **注册**: `analysis_v2/factors/guosheng.py:1983`
- **实现**: `analysis_v2/factors/cross_sectional_transforms.py:237-296`
  - `_run_ff_regression(mode="ivol")` 同时产出 `gs_ivol_60` 和 `gs_ivr_60`
  - FF3 = 市场 + SMB + HML（比用户描述的"市值 + PCF + Benchmark"更标准）
- **旁路版本**:
  - `residual_volatility`（Barra 单因子市场回归残差，`analysis_v2/factors/barra.py`）
  - `residual_volatility_annualized`（年化版）
- **同族**:
  - `gs_ivr_60`（IVR）
  - `gs_rolling_sharpe`、`gs_rolling_sortino`
- **数据源**:
  - 日频 `close` → 日收益率
  - 基准指数（如 `000300.XSHG`）
  - SMB/HML 因子矩阵（系统内部构造）
- **参考**:
  - `analysis_v2/backtesting/attribution.py:53,209` 也实现了 `residual_volatility` 用于归因

### 因子 10 —— 负债因子倒数（1 / 资产负债率）

- **现状**: **有等价物**
  - `equity_ratio`（= 1 - 资产负债率，即股东权益占比）— 完全等价于倒数关系
  - `debt_to_asset_ratio`（直接取 `1/x` 即可）
  - `debt_to_equity_ratio`、`debt_to_tangible_equity_ratio`、`long_term_debt_ratio`、`long_debt_to_asset_ratio`、`financial_liability_ratio`
- **数据源**:
  - **tushare** `fina_indicator.debt_to_assets`
  - **akshare** 财务指标 `资产负债率(%)` → 系统归一化为 `debt_to_asset`（见 `akshare_adapter.py:1175`、`lixinger_adapter.py:778`、`eastmoney_adapter.py:916`）
  - **baostock** `profit_data` 中 `liabilityToAsset`（见 `baostock_adapter.py:513`）
- **建议**: 直接用 `equity_ratio` 或对 `debt_to_asset_ratio` 做 `1/x` 即可

### 因子 11 —— MGMT 管理错定价（六异象截面均值）

- **公式**: `cross_sectional_rank_mean(净股票发行 + 复合股权发行 + 应计 + 净经营资产 + 资产增长 + 投资资产比)`
- **现状**: **不存在**；六异象中只有部分有
- **分量覆盖情况**:
  | 异象 | 系统是否可用 | 现有相关因子 |
  |---|:---:|---|
  | 应计 (Accrual) | ✅ | `ACCRUAL`（quality）、`ACCA`、`TATA`、`defense_accrual_proxy` |
  | 资产增长 | ✅ | `total_asset_growth_rate`（financial）、`net_asset_growth_rate`、`yoy_total_assets`（guosheng） |
  | 净股票发行 (Net Stock Issuance) | ❌ | **无股票发行变动表桥接** |
  | 复合股权发行 (Composite Equity Issuance) | ❌ | 同上 |
  | 净经营资产 (NOA) | ⚠ 部分 | `operating_assets` 有，但无 NOA = OA - OL 复合版 |
  | 投资资产比 | ❌ | 无直接版 |
- **数据源缺口**:
  - **tushare**: 股份变动需 `stk_holdernumber` / `top10_floatholders`，但**没有专门的股票发行表**
  - **akshare**: `stock_share_change`（部分覆盖）
- **结论**: MGMT 在当前系统中**无法完整还原**，6 个异象里 2 个完全无数据源

### 因子 12 —— PERF 业绩错定价（五异象均值）

- **公式**: `cross_sectional_mean(财务困境 + O-Score + 动量 + 毛利率 + ROA)`
- **现状**: **不存在复合版**，但 4/5 分量有
- **分量覆盖情况**:
  | 异象 | 系统是否可用 | 现有相关因子 |
  |---|:---:|---|
  | 财务困境 | ✅ | `altman_z`（quality，Altman Z-Score） |
  | O-Score (Ohlson) | ❌ | **无现成实现** |
  | 动量 | ✅ | `momentum`（Barra）、`momentum_10`（technical）、`factor_momentum` |
  | 毛利率 | ✅ | `grossprofit`（quality）、`gross_profit_ttm`（financial）、`gross_profit_margin_pct`（financial） |
  | ROA | ✅ | `roa`、`roa_ttm`、`ROA1`、`ROA2`、`roa_ebit_ttm`、`roa_parent_ttm`、`roa_ttm_8y` |
- **类似复合（已存在，但公式不同）**:
  - `M_SCORE`（quality）— Beneish M-Score，8 个分量复合
  - `F_SCORE`（quality）— Piotroski F-Score，9 个分量复合
  - `rfscore7`、`rfscore7_pb10`（quality）
- **结论**: PERF 复合版需自行实现；4/5 分量齐，唯独 O-Score 缺

### 因子 13 —— BAB 押注低 Beta

- **完全等价**: `bab` 因子在 `analysis_v2/factors/barra.py:1552-1598`
- **公式**: 精确匹配 `BAB = -Beta`（做多低 Beta、做空高 Beta）
- **实现**: 代理 `beta` 因子后取负
- **测试**: `tests/test_new_factors_20260630.py:65`、`tests/test_new_factors_comprehensive.py:772` 已覆盖
- **数据源**:
  - `beta` 因子（注册在 `analysis_v2/factors/barra.py:58`，别名 `贝塔`/`Beta`/`beta`）来自日频 `close` 对基准指数回归
  - 基准指数: `000300.XSHG` 等
- **变体**: `beta_annualized`（年化版，`barra.py:1629`）、`beta_raw`、`beta_raw_extra`、`liquidity_beta`、`liquidity_liq_beta_60/120`

### 因子 14 —— QMJ 质量减垃圾

- **现状**: **未注册为因子**。仅在 `scripts/best_strategy_definitive.py:90` 的注释中提到 "QMJ family"，但实际**没有 QMJ 复合因子**
- **四维原料**:
  | 维度 | 现有相关因子 | 是否齐全 |
  |---|---|:---:|
  | 盈利 (Profitability) | `roe_ttm`、`roa_ttm`、`gross_profit_margin_pct`、`profitability`(Barra)、`grossprofit`、`gross_profit_ttm`、`roic_ttm` | ✅ |
  | 成长 (Growth) | `earnings_growth`、`revenue_growth`、`growth`(Barra)、`growth_composite` | ✅ |
  | 安全 (Safety，低 Beta / 低杠杆) | `beta`、`debt_to_asset_ratio`、`leverage`(Barra)、`market_leverage`、`altman_z` | ✅ |
  | 派息 (Payout) | `dividend_yield_ttm`、`dividend_yield_ratio`(guosheng)、`dividend_payout_ratio`、`dividend_quality` | ✅ |
- **数据源**: 上述因子都已在系统中（数据源详见各分量）
- **结论**: 四维原料齐全，**无 QMJ 合成因子**，需自行做截面排名均值

---

## 3. 关键数据源对照总表

| 数据需求 | 物理表 (`data_cache/market_data/daily/`) | tushare 接口 | akshare 接口 | 关键字段 |
|---|---|---|---|---|
| 行情（开高低收量额） | `stock_daily` | `daily` / `daily_basic` | `stock_zh_a_hist` | `close`、`open`、`high`、`low`、`vol`、`amount`、`pct_chg` |
| 估值（PE/PB/PS/PCF/市值/股息率） | `stock_valuation` | `daily_basic` | `stock_a_pe_and_pb` | `pe_ttm`、`pb`、`ps_ttm`、`pcf_ttm`、`total_mv`、`circ_mv`、`dv_ttm`、`dv_ratio` |
| 财务指标（ROE/ROA/资产负债率等） | `finance_indicators` | `fina_indicator` | `stock_financial_abstract` | `roe`、`roa`、`debt_to_assets`、`grossprofit_margin`、`netprofit_margin`、`q_profit_yoy`、`or_yoy`、`op_yoy` |
| 利润表 | `income` | `income` | `stock_financial_report_sina` | `revenue`、`net_profit`、`netprofit_yoy` |
| 现金流量表 | `cashflow` | `cashflows` | `stock_financial_report_sina` | `n_cashflow_act`(OCF)、`n_cashflow_inv_end`(投资现金流，得 CapEx) |
| 资产负债表 | `balancesheet` | `balancesheet` | `stock_financial_report_sina` | `total_assets`、`total_liabilities`、`total_hldr_eqy_exc_min_int`(净资产) |
| 红利明细 | `dividend` | `dividend_detail` | `stock_fhps_em` | `cash_dividend`、`ex_date`、`record_date` |

---

## 4. 行动建议（按优先级）

### P0 — 直接可用（4 个，无需任何工作）

- #3 低波动：`volatility_60` / `volatility_120`
- #7 PB-ROE：`PB_ROE`
- #10 负债倒数：`equity_ratio` 或 `1/debt_to_asset_ratio`
- #13 BAB：`bab`

### P1 — 简单合成（5 个，用 `analysis_v2.api.custom_factor()` 即可）

- #1 红利 3 年版: `dividend_yield_ttm.rolling(252*3).mean().rank(pct=True)`
- #2 红利低波: `dividend_yield_ttm / volatility_120`
- #4 质量成长: 三元 zscore 等权 → 见 §2.#4 各分量
- #8 现金流 FCF 版: `(net_operate_cash_flow_ttm - CapEx) / market_cap`
- #14 QMJ: 四维原料排名等权

### P2 — 需新建复合（3 个）

- #5 基本面 5 年 Z: 5 年滚动 z-score 合成（原料齐，需新写表达式）
- #6 GARP: PB/PE 截面分位 - ROE/净利增速截面分位（原料齐）
- #12 PERF: 4/5 分量齐 + O-Score 缺（需自实现 Ohlson 模型）

### P3 — 数据缺口（1 个）

- #11 MGMT: 6 分量中 2 个完全无数据源（净股票发行、复合股权发行），
  需先补 `stock_share_change` / tushare 股份变动表桥接，再谈因子合成

### 前置依赖（适用于任何红利相关因子）

- 修复 **Bug 23**: `data sync bulk` 重新拉取 `dv_ratio` / `dv_ttm` 列，
  或运行 `scripts/data/fix_stock_valuation*.py` 补齐
