# 数据获取与因子开发方案 v3

> 版本: v3.0 — 2026-07-01
> 基础: v4 综合评估 (120 因子 × 4 维度 × 4425 股 × 196 天)
> 数据窗口: 2025-09-01 → 2026-06-30
> 数据源: Tushare Pro + AKShare (东方财富)

---

## 一、目标与背景

### 1.1 4 维度因子框架

| # | 维度 | 解决什么问题 | v4 因子数 | 主力数据源 |
|---|------|------------|----------|------------|
| 1 | **防御底仓** | Quality + Value + LowVol + Dividend | 57 | 估值 / 财务 / 分红 |
| 2 | **进攻 Alpha** | 趋势 + 信息（机构 / 资金流 / 聪明钱）| 28 | 行情 / 北向 / 龙虎榜 / 大宗 |
| 3 | **小盘暴露** | SMB（规模因子）| 11 | 行情 / 估值 |
| 4 | **短线题材** | 散户情绪 + 题材连板 | 24 | 行情 / 涨停池 / 资金流 |

### 1.2 v4 评估结论 (IC5d / IR5d)

```
防御底仓    主力: value_pb_inv       (IC5d=-0.063, IR5d=-0.36)
            副:   volatility_10_inv   (IC5d=+0.062, IR5d=+0.32)
                  dividend_yield       (IC5d=-0.055, IR5d=-0.30)
进攻Alpha   主力: price_10d           (IC5d=-0.065, IR5d=-0.34)
            副:   order_imbalance_10  (IC5d=-0.044, IR5d=-0.41)
                  industry_relative_strength_20d / 60d
小盘暴露    size (ln mcap)            (IC5d=+0.046, IR5d=+0.28)
短线题材    baker_wurgler_index       (IC5d=-0.067, IR5d=-0.85) ★ 最强
            concept_heat             (IC5d=+0.063, IR5d=+0.36)
            limit_up_5d_streak       (IC5d=-0.045, IR5d=-0.48)
```

> 关键洞察: 防御底仓 / 进攻Alpha 的因子方向为负（IC5d<0, IR<0 表示高 → 低收益）。
> 这与 2026-04-01 开始的"科技牛 + 小票普跌" regime 一致——low vol / low turnover / 优质大盘
> 在这个 regime 下跑输小盘。

---

## 二、Tushare + AKShare 调研

### 2.1 Tushare Pro API（账号: 4b3396...）

| 数据 | API | 频率 | 适配器 | v3 用法 |
|------|-----|------|--------|---------|
| 日 K 线 | `pro_bar` / `pro.daily` | 日 | ✅ 完整 | 主力行情 |
| 分钟 K 线 | `pro.mindex_bar` | 1/5/15/30/60m | ✅ 完整 | 备用 |
| 每日估值 | `pro.daily_basic` | 日 | ✅ 完整 | 防御底仓 (PE/PB/PS/PCF/PEG) |
| 财务三表 | `pro.income` / `pro.balancesheet` / `pro.cashflow` | 季 | ✅ 完整 | 防御底仓 (quality_*) |
| 财务指标 | `pro.fina_indicator` | 季 | ✅ 完整 | 防御底仓 (ROE/ROA/ACCA/DSRI/GMI/SGAI) |
| 分红 | `pro.dividend` | 事件 | ✅ 完整 (3609 partitions) | 防御底仓 (dividend_*) |
| 个股资金流 | `pro.moneyflow` | 日 | ✅ 完整 | 进攻Alpha (main_force/super_large/...) |
| 沪深港通 | `pro.moneyflow_hsgt` / `pro.hk_hold` | 日 | ✅ 完整 | 进攻Alpha (north_*) |
| 融资融券 | `pro.margin` | 日 | ✅ 完整 | 短线题材 |
| 龙虎榜 | `pro.top_list` | 日 | ✅ 完整 | 进攻Alpha (dt_*) |
| 股东人数 | `pro.stk_holdernum` | 周 | ✅ 完整 | 防御底仓 (散户集中度) |
| 业绩预告 / 快报 | `pro.forecast` / `pro.express` | 季 | ✅ 完整 | 防御底仓 (earnings_signal) |
| 营收构成 | `pro.fina_mainbz` | 季 | ✅ 完整 | 防御底仓 (营收稳定) |
| 申万行业 | `pro.sw_daily` / `pro.index_weight` | 日 | ✅ 完整 | 进攻Alpha (industry_*) |
| 指数估值 | `pro.index_dailybasic` | 日 | ✅ 完整 | 风格选择 |

**Token 限制**: 5000 points/天（标准账户）。优先用于财务 + 估值 + 行情 + 资金流。

### 2.2 AKShare API (东方财富主源)

| 数据 | API | 频率 | 适配器 | v3 用法 |
|------|-----|------|--------|---------|
| 东方财富 K 线 | `ak.stock_zh_a_hist` | 日 | ✅ 完整 | Tushare 失败的 fallback |
| 东方财富估值 | `ak.stock_value_em` | 日 | ✅ 完整 | 备用 |
| 三大报表 | `ak.stock_profit_sheet_by_report_em` 等 | 季 | ✅ 完整 | Tushare 失败的 fallback |
| 财务指标 | `ak.stock_financial_analysis_indicator_em` | 季 | ✅ 完整 | 备用 |
| 同花顺行业 | `ak.stock_board_industry_index_ths` | 日 | ✅ 完整 | industry_daily (90 行业) |
| 行业映射 | `ak.stock_board_industry_name_em` | 静态 | ✅ 完整 | ✅ 已修复 (3000 stocks) |
| 概念板块 | `ak.stock_board_concept_name_em` | 静态 | ✅ 完整 | 短线题材 (concept_*) |
| 涨停股池 | `ak.stock_zt_pool_em` | 日 | ✅ 完整 | 短线题材 (limit_*) |
| 龙虎榜明细 | `ak.stock_lhb_detail_em` | 日 | ✅ 完整 | 进攻Alpha (dt_*) |
| 资金流 | `ak.stock_individual_fund_flow` | 日 | ✅ 完整 | 进攻Alpha (mf_*) |
| 北向资金 | `ak.stock_hsgt_hist_em` | 日 | ✅ 完整 | 进攻Alpha (north_*) |
| 融资融券 | `ak.stock_margin_detail_sse` / `_szse` | 日 | ✅ 完整 | 短线题材 |
| 股东人数 | `ak.stock_zh_a_gdhs_detail_em` | 周 | ✅ 完整 | 防御底仓 |
| 分红 | `ak.stock_history_dividend_detail` | 事件 | ✅ 完整 | 防御底仓 (dividend_*) |
| 前十大股东 | `ak.stock_gdfx_top_10_em` | 季 | ✅ 完整 | 进攻Alpha (smart_money) |
| 机构持股 | `ak.stock_fund_stock_holder` | 季 | ✅ 完整 | 进攻Alpha (institutional_holding) |
| ETF 日线 | `ak.fund_etf_hist_em` | 日 | ✅ 完整 | 基准 |
| 宏观 (CPI/PPI/PMI/M2/GDP/Shibor) | `ak.macro_china_*` | 月/日 | ✅ 完整 | 宏观维度 (v3.1) |

### 2.3 适配器覆盖率

```bash
$ python -c "
from analysis_v2.data.tushare_adapter import TushareAdapter
from analysis_v2.data.akshare_adapter import AkshareAdapter
print('TushareAdapter: 已注册', len(TushareAdapter.supported_tables()), '张表')
print('AkshareAdapter: 已注册', len(AkshareAdapter.supported_tables()), '张表')
"
```

适配器层 (Tushare + AKShare) 已覆盖 80+ 张表，几乎所有 v3 框架所需的数据。
**结论**: 数据源层面不缺；缺的是**下载覆盖**与**因子提取**。

---

## 三、当前缓存状态 (2026-07-01 扫描)

### 3.1 已就绪数据 (可直接用)

| 数据 | 覆盖 | 最新 | 状态 |
|------|------|------|:----:|
| `stock_daily` (OHLCV) | 5193 天 × 4400+ 股 | **2026-06-30** | ✅ |
| `stock_valuation` (PE/PB/PS/PCF/PEG/DV) | 2056 天 | **2026-06-26** | ✅ |
| `index_daily` (基准) | 2039 天 | **2026-06-30** | ✅ |
| `dividend` (事件) | 3609 个 ex_date | **2026-06-08** | ✅ |
| `industry` (映射) | 3000 股 × 31/129/312 行业 | **2026-06-29** | ✅ |
| `block_trade` | 809 天 × 912 股 | **2026-06-18** | ✅ |
| `dragon_tiger` | 886 天 | **2026-06-18** | ✅ |
| `north_money` (聚合) | 2690 天 | **2026-06-18** | ✅ |

### 3.2 落后但可用数据

| 数据 | 最新 | 落后 | 修复优先级 |
|------|------|:---:|:---:|
| `industry_daily` (90 行业 K 线) | 2026-05-07 | 55d | P0 |
| `north_holdings` (个股北向) | 2026-03-31 | 92d | P0 |
| `money_flow` (散单资金流) | 2026-05-08 | 54d | P0 |
| `limit_up_pool` / `limit_down_pool` | 2026-06-09 | 22d | P0 |
| `limit_stats` | 2026-05-08 | 54d | P1 |
| `bond_yield` / `shibor_rate` | 2025-01-08 | 540d | P2 (有 v3 polyfill) |

### 3.3 缺失数据 (需补下载)

| 缺失 | 影响因子 | 维度 | 估算时间 | 优先级 |
|------|----------|------|----------|:---:|
| 概念板块映射 (~494 概念) | theme_sector_linkage / concept_mom | 短线题材 | ~16min | P0 |
| 概念板块日线 | concept_mom_20d | 短线题材 | ~10min | P0 |
| 财务指标 (Tushare fina_indicator) | ROE/ROA/ACCA/DSRI/GMI/SGAI/ACCA | 防御底仓 | ~50min (top500) / ~8h (全量) | P0 |
| 三大报表 (Tushare 批量) | ACCA, OCF/Equity, SGA | 防御底仓 | ~30min (top500) | P0 |
| 分红派现历史 (cninfo) | dividend_payable, dividend_payout_consistency | 防御底仓 (Dividend 维度) | 需调研 | P1 |
| 财务比率 (cninfo) | 同上 | 防御底仓 | 需调研 | P1 |
| 融资融券明细 | margin_balance_ratio | 短线题材 | ~5min | P1 |
| 股东人数 (Tushare) | shareholder_concentration | 防御底仓 | ~10min | P1 |
| 业绩预告 / 快报 | earnings_pre_announce | 防御底仓 | ~5min | P1 |
| 财务三表 (AKShare fallback) | 备用 | 防御底仓 | 备用 | P2 |

---

## 四、4 维度 × 数据源 × 因子矩阵

### 4.1 防御底仓 (Defense) — 57 因子

| 子维度 | 因子 | 数据源 | 状态 | v4 IR5d |
|--------|------|--------|:----:|---------|
| **Quality (好公司)** | profitability | `stock_valuation` + `stock_daily` | ✅ | -0.24 |
| | quality_raw | 同上 | ✅ | -0.17 |
| | quality_profitability | 同上 | ✅ | -0.07 |
| | roa_proxy / roe_proxy | 同上 | ✅ | -0.25 / - |
| | accrual_proxy | 同上 | ✅ | - |
| | earnings_stability | 同上 | ✅ | - |
| | return_on_risk_20/60 | 同上 | ✅ | - |
| | gain_loss_asym | 同上 | ✅ | - |
| | profit_ratio_20 | 同上 | ✅ | - |
| | downside_protection | 同上 | ✅ | - |
| | ROAEBITTTM | 需 `fina_indicator` | ❌ 数据缺 | - |
| | ACCA | 需 `cashflow` + `balance` | ❌ 数据缺 | - |
| | DSRI / GMI / SGAI | 需 `income` | ❌ 数据缺 | - |
| | (24 个 quality_* 因子) | 需 `fina_indicator` | ❌ 数据缺 | - |
| **Value (便宜)** | value_pe_inv | `stock_valuation` | ✅ | -0.30 |
| | value_pb_inv | `stock_valuation` | ✅ | **-0.36** ★ |
| | value_ps_inv | `stock_valuation` | ✅ | -0.33 |
| | value_pcf_inv | `stock_valuation` | ✅ | - |
| | value_peg_inv | `stock_valuation` | ✅ | - |
| | value_composite (合成) | 同上 | ✅ | - |
| **LowVol (稳定)** | volatility_5/10/20/60/120 | `stock_daily` | ✅ | 0.32 (10d) |
| | volatility_*_inv | 同上 | ✅ | -0.32 |
| | max_dd_20/60 | 同上 | ✅ | - |
| | downside_risk_20/60 | 同上 | ✅ | - |
| | var_95_20/60 | 同上 | ✅ | - |
| | cvar_95_20/60 | 同上 | ✅ | - |
| | sharpe_20/60/120 | 同上 | ✅ | - |
| | calmar_20/60/120 | 同上 | ✅ | - |
| | beta_60 / beta_sq | 同上 | ✅ | - |
| | specific_risk | 同上 | ✅ | - |
| | skew / kurtosis / tail_ratio / pain_index | 同上 | ✅ | - |
| **Dividend (分红)** | dividend_yield | `stock_valuation.dv_ttm` | ⚠️ 部分 NaN | -0.30 |
| | dividend_yield_rank | 同上 | ⚠️ | -0.30 |
| | dividend_payout_ratio | `stock_valuation.dv_ratio` | ⚠️ | - |
| | dividend_ttm_event | `meta/dividend/*` (事件聚合) | ✅ | -0.01 |
| | dividend_growth_3y | 同上 (730D 滚动) | ✅ | - |
| | dividend_stability_event | 同上 (365D std) | ✅ | - |
| | **dividend_consistency_3y** | 需 `dividend_payable` 历史 | ❌ | - |
| | **dividend_coverage** | 需 `cashflow.dividend_interest_cash` | ❌ | - |
| **Composite (合成)** | guotiao_div_lowvol | 已合成 | ✅ | - |
| | guotiao_qual_val | 已合成 | ✅ | - |
| | small_quality (跨维) | 已合成 | ✅ | - |
| | div_lowvol_rank | 已合成 | ✅ | - |
| | low_leverage | 已合成 | ✅ | - |
| | **defense_composite_score** | 4 维合一 | ❌ 因子层缺 | - |

**结论**:
- Quality 子维度: 大量 `quality_*` 因子 (28 个) 因缺 `fina_indicator` 而未激活。
- Dividend 子维度: 缺 `dividend_payable` 历史，无法计算 `dividend_consistency_3y`。
- Composite: 4 维合成的"防御得分"未在因子层实现。

### 4.2 进攻 Alpha (Trend + Information) — 28 因子

| 子维度 | 因子 | 数据源 | 状态 | v4 IR5d |
|--------|------|--------|:----:|---------|
| **价格动量** | price_5/10/20/60d | `stock_daily` | ✅ | -0.34 (10d) |
| | rank_5/10/20/60d | 同上 | ✅ | -0.34 |
| | momentum_20/60d | 同上 | ✅ | -0.25 |
| | trix_15d | `stock_daily` (EMA) | ✅ | - |
| | bbic_20d/60d | 同上 | ✅ | - |
| **行业动量** | industry_mom_20d/60d | `industry_daily` (90 行业) | ✅ | - |
| | industry_relative_strength_20d/60d | 同上 | ✅ | - |
| | industry_rotation_signal | 同上 (rank diff) | ✅ | - |
| | industry_l1_mom (新) | `industry` L1 映射 | ❌ 待开发 | - |
| | sector_vol_20 (新) | 同上 | ❌ | - |
| **机构行为** | north_hold_ratio / change | `north_holdings` | ✅ | - |
| | north_momentum_5d | 同上 | ✅ | - |
| | north_divergence | 同上 + `stock_daily` | ✅ | - |
| | north_price_confirm | 同上 | ✅ | - |
| **资金流 (Tushare)** | mf_main_force / super_large / large / medium / small / total | `money_flow` | ⚠️ 数据滞后 | - |
| | mf_main_force_ratio | 同上 | ⚠️ | - |
| | mf_retail_vs_main | 同上 | ⚠️ | - |
| | mf_super_large_cum_5d | 同上 | ⚠️ | - |
| **龙虎榜** | dt_net_amount | `dragon_tiger` | ✅ | - |
| | dt_buy_sell_ratio | 同上 | ✅ | - |
| | dt_strength | 同上 | ✅ | - |
| **大宗交易** | block_premium_rate | `block_trade` | ✅ | - |
| | block_volume_ratio | 同上 | ✅ | - |
| | block_signal | 同上 | ✅ | - |
| **信息离散度 (PIN/VPIN)** | vpin_5/10/20/60 | `stock_daily` (signed_vol) | ✅ | - |
| | order_imbalance_5/10/20/60 | 同上 | ✅ | **-0.41 (10d)** ★ |
| | vpin_div_* | 同上 | ✅ | - |
| **聪明钱** | smart_money_activity | `money_flow` 大单占比 | ✅ | - |
| | institutional_holding_chg | 需 `institution_holdings` | ⚠️ 季度 | - |
| | insider_trade_signal | 需 `insider_trade` | ✅ 有但未接入 | - |

**结论**:
- 行业动量子维度需补 `industry_l1_mom` (L1 行业 31 个, 强于 L3 312 个)。
- 资金流因子因 `money_flow` 数据滞后 54d，建议在 daily 计划里 daily 增量。
- VPIN 因子从成交量+价格符号构造（已实现），不需新数据。
- 行业 L1 映射未做映射后的截面动量；缺失。

### 4.3 小盘暴露 (SMB) — 11 因子

| 因子 | 数据源 | 状态 | v4 IR5d |
|------|--------|:----:|---------|
| size (ln mcap) | `stock_valuation.market_cap` | ✅ | **+0.28** ★ |
| size_inv / size_rank | 同上 | ✅ | -0.28 |
| mcap / inv_mcap | 同上 | ✅ | +0.28 |
| size_sq / size_cubed / size_non_linear | 同上 | ✅ | +0.28 |
| micro_cap (10% 分位) | 同上 | ✅ | - |
| small_lowvol (跨维) | 同上 + defense | ✅ | - |
| small_quality (跨维) | 同上 + defense | ✅ | - |
| small_value (跨维) | 同上 + defense | ✅ | - |

**结论**: **不需要补充**。SMB 是最成熟维度，直接用 size 因子。
v4 评估显示大盘优于小盘 (IC5d=+0.046, IR5d=+0.28)，与 2026Q2 科技牛 + 小票普跌一致。

### 4.4 短线题材 (Sentiment) — 24 因子

| 子维度 | 因子 | 数据源 | 状态 | v4 IR5d |
|--------|------|--------|:----:|---------|
| **情绪指标** | AR_20d/60d | `stock_daily` (H/L) | ✅ | - |
| | BR_20d/60d | 同上 + 成交量 | ✅ | - |
| | PSY_12d/24d | 同上 | ✅ | - |
| | VR_20d/60d | 同上 | ✅ | - |
| | WVAD_20d/60d | 同上 | ✅ | - |
| **资金博弈** | OBV_slope_20d | `stock_daily` (V+sign) | ✅ | - |
| | force_index_20d | 同上 | ✅ | - |
| | CMF_20 | `stock_daily` (amount) | ✅ | -0.34 |
| **K 线形态** | body_ratio_20d | `stock_daily` (H/L/C) | ✅ | - |
| | upper_shadow_ratio_20d | 同上 | ✅ | - |
| | close_location_value | 同上 | ✅ | - |
| **题材连板** | limit_up_2d/3d/5d_streak | `stock_daily` (ret>9.5%) | ✅ | -0.48 (5d) |
| | limit_down_2d/3d/5d_streak | 同上 | ✅ | -0.29 |
| | **limit_seal_rate** | `limit_up_pool.open_times` | ✅ 已实现 | - |
| | **limit_repeat_strength** | `limit_up_pool.limit_times` | ✅ 已实现 | - |
| **概念热** | concept_heat (turnover_ratio) | `stock_valuation` | ✅ | +0.36 |
| | concept_heat_rank | 同上 | ✅ | +0.36 |
| **散户情绪复合** | baker_wurgler_index | turnover + dv_ttm | ✅ | **-0.85** ★ |
| | **theme_sector_linkage** | industry_mom × tr_rank | ✅ | - |
| | **industry_rotation_signal** | rank20 - rank60 | ✅ | - |
| | **concept_mom (新)** | 缺概念日线 | ❌ | - |
| | **theme_persistence_20 (新)** | 需 `concept_member` | ❌ | - |

**结论**:
- baker_wurgler_index 是 v4 最强单因子 (IR5d=-0.85)。
- 概念板块日线缺失 → concept_mom / concept_relative_strength 无法开发。
- 题材连板的"封单率"和"重复强度"在 v4 中已实现但未评估（需修复评估脚本）。

---

## 五、获取方案（按优先级）

### Phase 0: 零数据成本因子（立即开发）— P0

> 目标: 用现有缓存实现全部 v4 评估中可计算的因子，加上"防御得分"复合因子

| 因子 | 数据 | 状态 | 工作量 |
|------|------|:----:|--------|
| `defense_composite_score` | quality_rank + value_rank + lowvol_rank + dividend_rank | ❌ | 0.5d |
| `theme_momentum_persistence` | limit_repeat_strength × limit_seal_rate | ❌ | 0.5d |
| `industry_l1_mom_20d` | industry_l1 映射 + industry_daily | ❌ | 0.5d |
| `dt_composite` | dt_net + dt_strength + dt_buy_sell_ratio 合成 | ❌ | 0.5d |
| `block_composite` | premium + volume_ratio + 信号合成 | ❌ | 0.5d |
| 修复 `limit_seal_rate` / `limit_repeat_strength` 评估 | 已实现但未评估 | ❌ | 0.5d |
| 修复 `industry_relative_strength_*` / `industry_rotation_signal` 评估 | 同上 | ❌ | 0.5d |
| 跑 v5 评估 (含 Evaluator 集成) | — | ❌ | 0.5d |

### Phase 1: 数据补齐（P0 缺口修复）— 1-2 天

| 任务 | API | 时间 | 生成的因子 | 优先级 |
|------|-----|------|------------|:---:|
| 补 `industry_daily` (55d gap) | `ak.stock_board_industry_hist_em` (90 行业 × 60d) | ~10min | industry_mom 实时 | P0 |
| 补 `north_holdings` (92d gap) | `pro.hk_hold` 全市场 | ~20min | north_divergence 实时 | P0 |
| 补 `money_flow` (54d gap) | `ak.stock_individual_fund_flow` × 60d | ~15min | mf_* 实时 | P0 |
| 补 `limit_up_pool` / `limit_down_pool` (22d gap) | `ak.stock_zt_pool_em` / `ak.stock_dt_pool_em` | ~5min | limit_* 实时 | P0 |
| 下载 `concept_list` + `concept_member` (494 概念) | `ak.stock_board_concept_name_em` | ~16min | concept_mom / theme_sector_linkage | P0 |
| 下载财务指标 (top500 股票) | `pro.fina_indicator` | ~50min | ROE/ROA/ACCA/DSRI/GMI/SGAI | P0 |
| 下载三大报表 (top500 股票) | `pro.income/balance/cashflow` | ~30min | ACCA, OCF/Equity | P0 |

**总耗时**: ~2.5h (单线程), ~1h (并行)

### Phase 2: 财务深度 (Dividend 维度激活) — 1-2 周

| 任务 | API | 时间 | 生成的因子 |
|------|-----|------|------------|
| 拉分红派现历史 (cninfo) | cninfo 公告 / Tushare dividend | TBD | dividend_payable, dividend_consistency_3y |
| 拉财务比率 (cninfo) | cninfo 财务摘要 | TBD | dividend_coverage, payout_stability |
| 拉股东人数 (Tushare) | `pro.stk_holdernum` | ~10min | shareholder_concentration |
| 拉业绩预告 (Tushare) | `pro.forecast` / `pro.express` | ~5min | earnings_pre_announce |
| 拉机构持股 (Tushare) | `pro.stk_holdernumber` 等 | ~30min | institutional_holding_chg |

### Phase 3: 实时管线（生产化）— 持续

| 任务 | 频率 | 内容 |
|------|------|------|
| 每日增量同步 | daily | stock_daily / valuation / index / limit / block / dt / money_flow / north |
| 每周增量同步 | weekly | industry_daily / industry mapping 校验 / shareholder / bond_yield |
| 季度增量同步 | quarterly | 财务三表 / fina_indicator / institution_holding / revenue_composition |
| 事件触发 | on event | 分红实施 / 业绩预告 / 重大合同 |

---

## 六、因子开发顺序

```
Phase 0 ─── 零数据成本因子（已可计算）
  ├─ 防御合成: defense_composite_score
  ├─ 题材动量: theme_momentum_persistence
  ├─ 行业 L1: industry_l1_mom_20d
  ├─ 龙虎榜合成: dt_composite
  ├─ 大宗合成: block_composite
  └─ 评估脚本: v5 + Evaluator 集成
            │
            ▼
Phase 1 ─── 数据补齐
  ├─ 修复 industry_daily / north_holdings / money_flow / limit 实时性
  ├─ 下载 concept_list + concept_member
  ├─ 下载财务指标 (top500) → Quality 子维度全激活
  └─ v6 评估（150+ 因子）
            │
            ▼
Phase 2 ─── 财务深度
  ├─ 拉分红历史 → Dividend 维度激活
  ├─ 拉股东人数 + 业绩预告
  └─ v7 评估（200+ 因子）
            │
            ▼
Phase 3 ─── 复合维度面板
  ├─ 防御 / 进攻 / 题材 三合成得分 → 用于组合构建
  └─ v8 + 实盘回测
```

---

## 七、关键约束与风险

| 风险 | 缓解 |
|------|------|
| Tushare token 限额 (5000/day) | 优先 top500 股票 + AKShare fallback |
| 财务三表下载耗时长 | 分批：先 top500 → top1000 → 全量 |
| industry_daily 仅 90 行业（已固定） | 限制在 sw_l1 (31) + 同花顺 90 |
| 概念板块映射变更频繁 | 每次下载做 diff 校验 |
| v4 评估窗口 196d，样本较小 | 后续扩展到 2y+ |
| amount 列从 hfq → 缺失（2026-06-18） | `fast_batch_evaluator.py` 已修复，需在 daily 计划里加 normalize |
| 缺失日期散落在非交易日 | 已在 `data_gaps_analysis.txt` 标注 |

---

## 八、验证与监控

```bash
# 1. 跑 v5 综合评估（含 Evaluator 集成）
uv run python scripts/comprehensive_factor_eval_v5.py

# 2. 校验数据新鲜度
uv run analysis-v2 data sync --dry-run

# 3. 监控关键因子
uv run python scripts/monitor_key_factors.py  # 监控 baker_wurgler_index, value_pb_inv 等
```

---

## 九、版本与依赖

| 文档 | 关系 |
|------|------|
| [v2 数据方案](data_acquisition_plan.md) | v3 替代 v2 |
| [数据字典](data_dictionary.md) | 字段定义 |
| [数据缺口](data_gaps_analysis.txt) | 历史缺口日志 |
| [15 维度设计](portfolio-dimensions-design.md) | v3.0 已升级到 15 维度（4D ⊂ 15D）|
| [v4 评估输出](../output/temp/evaluation/four_dimensions/scored_eval_v4.csv) | 120 因子基线 |
| [comprehensive_factor_eval_v4.py](../scripts/comprehensive_factor_eval_v4.py) | 评估脚本 |

---

## 十、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 初版，4 维度设计 |
| v2.0 | 2026-06-30 | 加入 Phase 0/1/2 + AKShare API 调研 |
| **v3.0** | **2026-07-01** | **基于 v4 评估结果（120 因子）+ Tushare/AKShare 适配器审计**；新增 Phase 0 零数据成本因子；更新 4 维 × 数据源 × 因子矩阵；新增验证与监控；明确 Phase 1 补齐清单 |

