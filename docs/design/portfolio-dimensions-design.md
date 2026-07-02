# 15 维度因子体系设计方案
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

> 版本: v4.0 — 2026-07-01
> 基于 202 个因子 × 15 个有效维度的实证评估

---

## 设计目标

将分散在各类技术指标和基本面信号中的因子，归入 **15 个正交维度**，每个维度回答一个独立的市场问题。直接用于多因子组合构建和市场状态诊断。

v3.0 在 v2.0 的 11 维度基础上新增了 **Liquidity** (流动性)、**Macro** (宏观)、**Flow** (资金流)、**Sector** (行业轮动) 四个维度，并把 **Dividend** (分红) 从 Defense 中拆出独立成维度，凑齐 15 维度。目的是回答一个具体问题：

> 4 维度（防御 / 进攻 / 小盘 / 题材）能卡住市场分析吗？

答案直接来自这 15 维度的实证：**不够**。15D 多出来的 4 个维度里，**Sector 是 4D 完全看不到的 regime 信号**（具体见末尾"4 类维度够不够？"）。

---

## 15 维度全景

```
                       ┌─────────────────────────────┐
                       │       市场状态诊断 (15D)        │
                       └──────────┬──────────────────┘
                                  │
       ┌──────────┬──────────┬───┴────┬──────────┬──────────┐
       │          │          │        │          │          │
   ┌───┴──┐  ┌────┴──┐  ┌────┴──┐ ┌──┴───┐ ┌────┴──┐ ┌────┴───┐
   │防御  │  │进攻   │  │题材   │ │小盘   │ │量价   │ │波动风险 │
   │Defense│ │Alpha  │  │Theme  │ │SMB    │ │Vol-Price│ │VolRisk │
   └───┬──┘  └────┬──┘  └────┬──┘ └──┬───┘ └────┬──┘ └────┬───┘
       │          │          │       │          │          │
   ┌───┴──┐  ┌────┴──┐  ┌────┴──┐ ┌──┴───┐ ┌────┴──┐ ┌────┴───┐
   │形态  │  │趋势   │  │量能   │ │技术   │ │资金流 │ │宏观    │
   │Pattern│ │Trend  │  │Volume │ │Tech  │ │Flow   │ │Macro   │
   └──────┘  └───────┘  └───────┘ └──────┘ └───────┘ └───────┘
   ┌──────────┐  ┌──────────┐  ┌──────────┐
   │ 流动性   │  │ 行业轮动  │  │ 分红     │
   │Liquidity │  │ Sector   │  │Dividend  │
   └──────────┘  └──────────┘  └──────────┘
   v3 新增                        v3 新增（数据源阻塞）
```

| #  | 维度 | 回答的问题 | 因子数 | 核心因子 |
|----|------|-----------|--------|---------|
| 1  | **防御 (Defense)** | 现在避险还是追逐风险？ | 9 | profitability, accrual, value, sharpe |
| 2  | **进攻 (Alpha)** | 趋势跟踪有效还是反转有效？ | 43 | momentum, vpin, block, dragon tiger, return |
| 3  | **题材 (Theme)** | 散户情绪亢奋还是恐慌？ | 18 | sentiment composite, limit up/down, streak |
| 4  | **小盘 (SMB)** | 大盘在涨还是小盘在涨？ | 1 | size (ln mcap) |
| 5  | **量价结构 (VolumePrice)** | 聪明钱在买入还是卖出？ | 9 | vwap, corr_cv, cmf, obv, mf_net, mfi |
| 6  | **波动风险 (VolatilityRisk)** | 市场需要高波溢价还是低波溢价？ | 16 | volatility, sharpe, kurtosis, skew, atr |
| 7  | **形态识别 (Pattern)** | K线形态信号可信吗？ | 5 | body, shadow, close_location |
| 8  | **趋势强度 (Trend)** | 强趋势还是震荡？ | 11 | efficiency_ratio, dist, bias |
| 9  | **量能 (Volume)** | 资金在放量还是缩量？ | 15 | vol_ma, dvol, amount_ma, volume_ratio |
| 10 | **技术 (Technical)** | 基础技术指标指向何方？ | 36 | MA, MACD, KDJ, RSI, Bollinger |
| 11 | **风格 (Style)** | 估值贵还是便宜？ | 3 | pe_inv, pe_log, ep |
| 12 | **流动性 (Liquidity)** 🔥 v3 新增 | 流动性收紧还是宽松？ | 10 | turnover, amihud, amihud_amt_per_share |
| 13 | **宏观 (Macro)** 🔥 v3 新增 | 利率与流动性是否在施压？ | 8 | shibor_beta, spread_beta, agg_corr |
| 14 | **行业轮动 (Sector)** 🔥 v3 新增 | 现在的市场是窄领导还是分散？ | 9 | sector_rotation_ma20, sector_mom_spread_20/60 |
| 15 | **分红 (Dividend)** 🟡 数据源阻塞 | 公司是否愿意回报股东？ | 0 | (dividend stability / growth / composite) |

> v3 相比 v2.0 多出 33 个因子（11D = 169 → 15D = 202 评估）。

---

## 分类规则

每个因子按前缀/名称精确映射到 15 个维度之一：

```python
# 分类优先级（越高越早匹配；与代码 categorize() 中 elif 顺序一致）
1.  liquidity_/turnover_/amihud_/illiq_        → Liquidity        🔥 v3
2.  defense_/value_/dividend_                  → Defense          (drill dividend_payable → Dividend first)
3.  dividend_payable/dividend_yield_*/dividend_* → Dividend         🟡 v3
4.  momentum_/mom_/vpin_/block_/dt_/return_/log_return_/roc_/trix → Alpha
5.  sent_/limit_                               → Theme
6.  size                                       → SMB
7.  vwap/corr_cv/cmf_/obv/mf_net/mfi_          → VolumePrice
8.  volatility_/sharpe_/kurt_/skew_/atr_/vol_20 → VolatilityRisk
9.  body/body_ratio/upper_shadow/lower_shadow/close_location → Pattern
10. efficiency_ratio_/dist_high_/dist_low_/ma20_bias/bias_    → Trend
11. vol_ma_/vma_/dvol_/amount_ma_/volume_ratio/amount_ratio/vol_ratio_ → Volume
12. ma_/ema_/boll_/macd_/kdj_/rsi_/williams_/cci_/aroon_      → Technical
13. pe_/ep                                     → Style
14. macro_/shibor_/bond_/spread_/agg_corr_     → Macro            🔥 v3
15. sector_/industry_/rotation_/mom_spread_    → Sector           🔥 v3
16. flow_/fund_/north_/money_flow_             → Flow             🔥 v3
17. → Other (ideally 0)
```

---

## 实证评估 (2025-09-01 → 2026-06-26)

在 **202 个因子、15 个维度、181 个交易日、1600+ 股票** 上的全因子评估结果：

### 15 维度 IC/IR 总览（按 mean_IR 排序）

```
| #  | 维度         | n  | mean_IC  | mean_IR  | pos%  | 角色        |
|---:|-------------|---:|---------:|---------:|------:|:-----------|
|  1 | Theme        | 18 | +0.1416  | +2.5029 🔥 | 70.4% | 散户情绪主导 |
|  2 | Defense      |  9 | +0.0237  | +0.1875    | 56.9% | 防御仍正    |
|  3 | Alpha        | 43 | -0.0004  | +0.0562    | 50.7% | 中性偏强    |
|  4 | Flow         |  9 | +0.0033  | +0.0333    | 50.6% | 资金流信号  |
|  5 | Style        |  3 | +0.0049  | +0.0298    | 49.7% | 风格选择    |
|  6 | Liquidity    | 10 | +0.0020  | +0.0170    | 50.1% | 流动性新维  |
|  7 | Pattern      |  5 | -0.0013  | +0.0084    | 50.3% | K 线形态    |
|  8 | SMB          |  1 | -0.0014  | -0.0151    | 46.4% | 规模因子    |
|  9 | Technical    | 36 | -0.0023  | -0.0183    | 49.5% | 杂袋技术    |
| 10 | Trend        | 11 | -0.0089  | -0.0526    | 47.6% | 趋势强度    |
| 11 | Macro        |  8 | -0.0099  | -0.0716    | 46.8% | 宏观新维    |
| 12 | VolatilityRisk|16 | -0.0208  | -0.1577    | 44.9% | 波动率下行 |
| 13 | VolumePrice  |  9 | -0.0183  | -0.1731    | 43.5% | 量价背离   |
| 14 | Volume       | 15 | -0.0242  | -0.1987    | 40.7% | 放量后回落 |
| 15 | Sector       |  9 | -0.0965  | -1.0627 🔻 | 20.0% | 窄领导 regime 信号 🔥 |
|  - | Dividend     |  0 |    -     |     -     |   -   | 数据源阻塞 🟡 |
```

> **标注说明**：🔥 表示该维度 "v3 新增或显著加强"；🔻 表示市场级 IC 方向（不是简单的 stock-level 反向）；🟡 表示存在但暂未激活。

### 关键观察

- **Theme 主导**：情绪复合指数 `sent_adv_ratio` (IR=+23.3, pos=100%)、`sent_adv_ma5` (IR=+8.8) 在长达 9 个月的窗口里几乎单调占优——这意味着 2026 年整段市场定价由散户情绪主导。
- **Defense profitability 仍然是单一最强防御信号**：IR=+1.315, IC=+0.167, pos=90.7%。其他 defensive 子因子都较弱，价值 / 估值 / 股息贡献小。
- **Sector IR=-1.06 是 15D 升级的核心证据**：它是市场级 IC（详见下文"市场级 IC 分支"），含义是"行业轮动强度高时，等权市场回报为负"——即窄领导 regime。Tech 牛 / 全 A 普跌的分化状态。
- **L1/L2/Liquidity/Macro/Flow** 这四个 v3 新增维度的多空表现各异：Liquidity (amihud) 是稳定 +0.26 IR；Flow (主力净流入) 弱 +0.16；Macro 整体负 -0.07（SHIBOR 上行是负向）；Sector 市场级 -1.06。

---

## 市场级 IC 分支：Sector 维度怎么评

15D 评估有一个与 11D 不同的关键修复——`is_market_level` 分支。

一些因子面板是"市场级"的：每天给所有股票同一个值（行业轮动强度、SHIBOR 滚动相关系数、整体资金净流入等）。如果直接用 per-stock rank-IC，会被 0 标准差压到 0 IC。

```python
# analysis_v2/evaluation/fast_batch_evaluator.py
per_row_std = f.std(axis=1)
per_row_mean = f.abs().mean(axis=1).replace(0, np.nan)
is_market_level = bool(per_row_mean.notna().any() and
                       (per_row_std / per_row_mean).fillna(0).median() < 1e-6)
```

当 `is_market_level=True` 时，切到滚动 60d rank-IC: 因子每日市场均值 vs 等权市场次日收益。这就是 Sector 维度 IR=-1.06 的来源。

**直接意义**：
- 在 2026-04-01 ~ 2026-06-26 这段，"行业轮动强度"（sector_rotation_ma20）越高，"等权 A 股次日回报"越低 → 窄领导 + 小票阴跌。

这是 11D 体系**完全看不到**的 regime 信号。

---

## 数据状态

| 数据源 | 最新日期 | 维度 | 状态 |
|--------|---------|------|------|
| stock_daily (OHLCV) | 2026-06-26 | 全 | ✅ 正常 |
| stock_valuation | 2026-06-26 | Defense/Style | ✅ 正常 |
| limit_data | 2026-06-05 | Theme | ✅ 正常（5日延迟）|
| block_trade | 2026-06-18 | Alpha | ✅ 正常 |
| dragon_tiger | 2026-06-18 | Alpha | ✅ 正常 |
| north_money (聚合)| 2026-06-18 | Flow | ✅ 正常 |
| **bond_yield / shibor** | 2025-01-08 | Macro | ❌ 停更但 polyfill 重启（来自 v3 修复）|
| **industry_daily** | 2025-01-08 | Sector | ❌ 停更但有 stock_daily 工程替代 |
| **money_flow 散单** | 2026-04-14 | Flow | 🟡 只剩聚合 |
| **financial_balance.dividend_payable** | 2025-12-31 | **Dividend** | ❌ 100% NaN（数据源）|
| **financial_cashflow.dividend_interest_cash** | 2025-12-31 | **Dividend** | ❌ 100% NaN |

> Dividend 维度暂时无因子。如要激活，需要拉 cninfo / tushare 的分红派现历史（或者直接把 stock_valuation.dv_ttm 修通）。当前 100% NaN。

---

## 维度间独立性

按 IR / 因子相关性估算（IR 同号不代表不独立，下表是按因子面板相关性排序）：

| 强重叠 | 部分重叠 | 独立 |
|-------|---------|------|
| Technical vs Trend | Theme vs Volume | Defense vs Alpha |
| VolumePrice vs Volume | Alpha vs Technical | Sector vs 大多数 |
| VolRisk vs Trend | Sector vs Macro | SMB vs 大多数 |
| Liquidity vs Volume | Flow vs Alpha | Liquidity vs Defense |

> Sector 维度与单股类因子相关性低，因为它是市场级信号；它的"独立性"主要体现在 IC 评估口径的不同（市场级 vs 截面级）。

---

## 组合构建 API

```python
from analysis_v2.evaluation.evaluate_defense_alpha_theme import evaluate_new_factors

# 1) 跑一次 15D 全评估 (~30s)
eval_df = evaluate_new_factors()  # 默认 2025-09-01 → 2026-06-26
#   → data_cache/temp/evaluation/defense_alpha_theme/factor_15d_evaluation.csv

# 2) 看最近一周哪些维度在 regime
from pathlib import Path
import pandas as pd
from scripts.debug.market_view_15d import ...  # 见 docs/analysis_review_20260630.md
```

### 维度面板合成流程（与 v2.0 相同）

```
各维度子因子
    ↓
截面 z-score 标准化
    ↓
方向调整 (long/short)
    ↓
带权平均 → 维度得分
    ↓
再次 z-score → 最终维度面板
```

---

## 缺失维度与优先级 (v3)

### 🟡 数据源阻塞

| 维度 | 阻塞原因 | 需要数据 |
|------|---------|---------|
| **Dividend** | stock_valuation.dv_ttm 100% NaN；financial_balance.dividend_payable 100% NaN | cninfo 分红派现 / tushare dividend |

### 🔥 v3 新激活维度的待补强

| 新因子 | 所属维度 | 预期收益 |
|--------|---------|---------|
| turnover_rank_pct（百分位排）| Liquidity | 相对换手率 |
| liq_residual（市场流动性残差）| Liquidity | 与 SMB 正交 |
| fund_flow_continuation（连续 5 日净流入）| Flow | 主力持续性 |
| industry_l1_mom（L1 行业动量排序）| Sector | 个股级映射 |
| sector_vol_20（行业截面波动率）| Sector | 行业 beta |
| macro_lpr_credit（LPR - 信用利差）| Macro | 流动性 + 信用溢价 |
| dividend_payout_consistency（连续派现年数）| Dividend | 分红稳定性 |

### P2 — 维度工程化

| 设施 | 目的 |
|------|------|
| 维度面板 Fama-MacBeth 回归 | 维度显著性检验 |
| 维度级 IC 衰减曲线 | 信号时效性 |
| Sector 行业级 → 个股级映射 | 让市场级信号变成可叠加信号 |
| Liquidity × SMB 正交化 | 拆开"小票高换手"混淆 |

---

## 与其他文档的关系

| 文档 | 关系 |
|------|------|
| `docs/analysis_review_20260630.md` | 15D 实战市场分析（11D → 15D 升级实证）|
| `docs/alpha_source_analysis.md` | Alpha 来源的经济学分析 |
| `data_cache/temp/evaluation/defense_alpha_theme/factor_15d_evaluation.csv` | 完整评估结果 |
| `scripts/debug/market_view_15d.py` | 15D 最近窗口视角生成器 |

---

## 4 类别（防御 / 进攻 / 小盘 / 题材）够不够？—— 不是

直觉上 4 类别已经覆盖了"主要风险源 + 风格选择"，但 2026 年初的 A 股市场给了一个反例：

- 11D 体系（含 Theme + Defense + Alpha + SMB + 7 个技术类维度）的评估结果里，Tech 牛 + 小票普跌 regime 的可识别性弱。
- 升级到 15D 后，Sector 维度的 market-level IR 单独提供 -1.06 的窄领导信号——它跟 Theme / Defense / Alpha / SMB 都不重叠，是一个"看不见的轴"。

**经验法则**：当你的问题包含"市场是不是窄领导""行业轮动是否极端"，光看 4 类别是看不见的，至少要加 Sector（行业轮动）和 Liquidity（流动性）两个维度；问"利率是否施压"要加 Macro；问"主力 / 散户谁在买"要加 Flow。

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 4 维度初始设计 |
| v2.0 | 2026-06-30 | 扩展为 11 维度 |
| **v4.0** | **2026-07-01** | **15D -> 20D 候选维度调研（survey_v20_dimensions.py）：Growth = STRONG (0.696, 32/53 real)，Events 占位符，News/Info_Asym/Intraday 待数据修复；15D 不是天花板，但 8 候选里 7 个暂时不可用** |
| **v3.0** | **2026-06-30** | **扩展为 15 维度（+Liquidity / Macro / Sector / Flow；拆分 Dividend）；新增市场级 IC 分支；Sector 维度证明 regime 信号可见性 ↑** |

---

## v4.0 候选维度 (15D 之后还有哪些)

用 `scripts/debug/survey_v20_dimensions.py` 对 8 个候选维度做了系统调研。结果是：**15D 也不是天花板，但 8 个候选里有 7 个暂时不能用**。

### 候选维度评分

| 候选 | 已注册因子 | 在面板中 | 有真实信号 | 占位符 | 数据新鲜 | 评分 | 建议 |
|------|-----------|---------|-----------|--------|----------|------|------|
| **Growth** | 53 | 45 | **32** | 10 | 2026-05-15 | **0.696** | ✅ **STRONG 激活** |
| **Events** | 8 | 3 | 0 | 3 | 2026-06-01 | 0.410 | ⚠️ 先修数据再激活 |
| Info_Asym | 3 | 0 | 0 | 0 | 2026-04-14 | 0.193 | ❌ 缺分钟线 |
| News | 24 | 2 | 0 | 2 | none | 0.060 | ❌ 修占位符再说 |
| Intraday | 28 | 0 | 0 | 0 | ? | 0.035 | ❌ 缺分钟线 |
| SmartMoney | 0 (signals only) | – | – | – | current | 0.000 | ❌ 要先转 FactorBase |
| Calendar | 0 (signals only) | – | – | – | current | 0.000 | ❌ 要先转 FactorBase |
| Sent_Comp | 0 (composite) | – | – | – | computed | 0.000 | 🔨 自行构造 |

### 关键发现

1. **Growth 是唯一可激活的下一维度**：
   - 19 个 `yoy_*` 因子（注册在 `analysis_v2/factors/guosheng.py`）已经在 `2026-05-15` 横截面面板里有真实信号（894~912 个唯一值 / 913 行）。
   - 但 2026-05-20 起日度面板丢了这些列（只剩 12-31 的 1 行均值快照），所以**激活 Growth 的前提是修复 `factors_financial.parquet` 的写入路径**，让它每天都被填充。

2. **Events 看着有数据，但其实全是占位符**：
   - `audit_opinion_score`（最近事件 2025-12-31）、`pledge_risk_score`、`shareholder_count_change` 都是常量（5504 个非空值 = 同 1 个值）。
   - 这意味着 `events.py` 的 factor 计算逻辑没跑通，要么 source 表是空表、要么异常被吞了。

3. **News 同病**：24 个注册的里只有 `news_burst_intensity` 和 `news_sentiment_trend` 进了面板，但它们是 5504 行同 1 个值的占位符（=1.0 和 =0.0）。需要先把 newsnow/news_sentiment 表打通。

4. **Info_Asym + Intraday + SmartMoney + Calendar 全部受限于分钟线 / 信号-因子桥**：暂时无解，等基础设施准备好再回来。

### v4.0 行动清单

| 步骤 | 内容 | 谁做 |
|------|------|------|
| 1 | 修复 `factors_financial.parquet` 写入：每天都有 yoy_* 列 | backfill pipeline |
| 2 | 修复 events.py 的 audit_opinion_score / pledge_risk_score 占位符 | events 计算逻辑 |
| 3 | 修复 newsnow / news_sentiment 表，并让 news_factors 跑出真实值 | data pipeline |
| 4 | 重新跑 survey，确认 Growth 已落地、News 已激活 | scripts/debug/survey_v20_dimensions.py |

### 评分公式

```
score = 0.30 * panel_presence      # 在面板中的因子比例
      + 0.35 * data_freshness      # 0..1，30 天内 = 0.85
      + 0.35 * real_signal_ratio   # 有真实信号的因子 / 在面板里的因子
```

阈值：`>= 0.60` STRONG | `>= 0.40` consider | `>= 0.20` weak | `< 0.20` skip。


---

## v4.1 Update — 2026-07-01 Composite Factor Fix

### Bug Fixes

| Bug | Symptom | Fix |
|-----|---------|-----|
| `pd.read_parquet(fp, nrows=0)` | All composite factors returned 0 stocks | Replaced with `pq.read_schema(fp).names` |
| SUB_FACTORS reference non-existent columns | Composite factors referenced `profitability`/`earnings_yield`/`volatility_60`/`dividend_yield_trailing` etc. | Remapped to actual cache columns |
| `get_cache_dir` import missing | ImportError in `compute_batch()` | Replaced with `FACTOR_CACHE_DIR` from core.config |

### Fixed Sub-factor Mapping

| Composite | Sub-factors (from actual cache) |
|-----------|-------------------------------|
| **defense_score** | sharpe_ratio_60 (Q), gs_sharpe_ratio (Q), pe_ratio_lag0 (V,inv), pb_ratio_lag0 (V,inv), variance_60 (LV,inv), variance_20 (LV,inv), gs_sortino_ratio (Q) |
| **alpha_composite_score** | price_1m, price_3m, trix_10, raw_money_flow_net_inflow_lag0, bbic, plrc_6 |
| **theme_temp_composite** | psy, vr, ar, br, cmf_20, close_location_value, body_ratio |
| **smb_composite_score** | raw_valuation_market_cap_lag0 (inv) |

### v4 → v4.1 Factor Counts

| Category | Registered | Real Signal | Composite |
|----------|-----------|-------------|-----------|
| Defense | 17+7s=24 | 22 real | 1 defense_score |
| Alpha | 10+6s=16 | 12 real | 1 alpha_composite_score |
| SMB | 1 | 1 | 1 smb_composite_score |
| Theme | 12+7s=19 | 17 real | 1 theme_temp_composite |
| **Total (4 pillars)** | **60** | **52** | **4 composites** |

> s: composite sub-factors included in count

### Current Data Freshness

| Data Source | Coverage | Latest Date |
|------------|----------|-------------|
| Stock daily prices | 5533 stocks × 39 days | 2026-06-30 |
| Factor parquet (15 files) | ~1035 columns × 5779 stocks | 2026-05-29 |
| Raw financial (PE/PB/PS/PCF) | 3768-4280 stocks | 2026-05-29 |
| Market cap | 4285 stocks | 2026-05-29 |
| Sentiment (PSY/VR/AR/BR) | 5151 stocks | 2026-05-29 |
| Volume (CMF/force_index/OBV) | 5006-5496 stocks | 2026-05-29 |
| Index data | 6 indices × 21 days | 2026-06-30 |

| **v5.0** | **2026-07-01** | **16D 体系：激活 Growth 维度；新增 growth_composite_score 复合因子；categorize() 新增 yoy_* → Growth 路由；更新 FOUR_DIMENSION_EVAL.md v7；Growth 数据窗口：2026-05-06 ~ 2026-05-12（pipeline 缺口导致 5-12 后无更新） |

### v5.0 — Growth 维度激活

#### 变更详情

1. **categorize() 新增路由**: `yoy_*`, `growth_*`, `grossprofit_*` → **Growth** 维度
2. **新复合因子**: `growth_composite_score` — 5 个成长因子等权合成（yoy_eps, yoy_roe, yoy_np_q, yoy_orps, yoy_ocfps）
3. **15D → 16D**: 新增 Growth (#12) 后，Macro→13, Sector→14, Flow→15, Liquidity→16

#### 数据限制

Growth 因子仅存在于 `factors.parquet`，数据范围为 2026-05-06 到 2026-05-12（仅 5 个交易日，913 只股票）。
pipeline 在 5 月 13 日后停止写入 `factors.parquet`，导致 Growth 因子在最新仓位因子中不可用。

**完全激活 Growth 的前提**：
- 修复 `factor_batch` 管线的写入逻辑，确保 `factors.parquet` 每日写入 yoy_* 列
- 或直接从 `raw_financial_*` 原始列重新计算 yoy_* 因子并加入缓存

#### 16D 体系全景

```
                       ┌─────────────────────────────┐
                       │       市场状态诊断 (16D)        │
                       └──────────┬──────────────────┘
                                  │
       ┌──────────┬──────────┬───┴────┬──────────┬──────────┐
       │          │          │        │          │          │
   ┌───┴──┐  ┌────┴──┐  ┌────┴──┐ ┌──┴───┐ ┌────┴──┐ ┌────┴───┐
   │防御  │  │进攻   │  │题材   │ │小盘   │ │成长   │ │量价     │
   │Defense│ │Alpha  │  │Theme  │ │SMB    │ │Growth │ │Vol-Price│
   └───┬──┘  └────┬──┘  └────┬──┘ └──┬───┘ └───┬───┘ └────┬───┘
       │          │          │       │          │          │
   ┌───┴──┐  ┌────┴──┐  ┌────┴──┐ ┌──┴───┐ ┌────┴──┐ ┌────┴───┐
   │形态  │  │趋势   │  │量能   │ │技术   │ │资金流 │ │宏观    │
   │Pattern│ │Trend  │  │Volume │ │Tech  │ │Flow   │ │Macro   │
   └──────┘  └───────┘  └───────┘ └──────┘ └───────┘ └───────┘
   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
   │ 流动性   │  │ 行业轮动  │  │ 波动风险  │  │ 分红     │
   │Liquidity │  │ Sector   │  │VolRisk   │  │Dividend  │
   └──────────┘  └──────────┘  └──────────┘  └──────────┘
   v5 新增: Growth
```

#### 维度计数

| # | 维度 | 核心因子 | 数据状态 |
|---|------|---------|---------|
| 1 | Defense | profitability, accrual, value_pb/pe/ps | ✅ |
| 2 | Alpha | price_momentum, vpin, block_trade, dt | ✅ |
| 3 | Theme | AR/BR/PSY/VR/CMF, limit_up/down | ✅ |
| 4 | SMB | raw_valuation_market_cap_lag0 | ✅ |
| **5** | **Growth** | **yoy_eps, yoy_roe, yoy_np_q, yoy_orps, yoy_ocfps** | ⚠️ **Limited** |
| 6 | VolumePrice | vwap, obv, cmf, mf_net | ✅ |
| 7 | VolatilityRisk | volatility, sharpe, kurtosis | ✅ |
| 8 | Pattern | body_ratio, shadow_ratio, close_location | ✅ |
| 9 | Trend | efficiency_ratio, bias | ✅ |
| 10 | Volume | vol_ma, dvol, volume_ratio | ✅ |
| 11 | Technical | MA, MACD, KDJ, RSI, Bollinger | ✅ |
| 12 | Style | pe_inv, ep | ✅ |
| 13 | Dividend | dividend_yield (partial) | 🟡 |
| 14 | Macro | shibor_beta, spread_beta | ✅ |
| 15 | Sector | rotation_ma20, mom_spread | ✅ |
| 16 | Flow | flow_net_mom | ✅ |
| 7 | Liquidity | amihud, turnover | ✅ |

> Growth 激活后 16D 体系第一次包含"盈利增长"这个主流 alpha 维度。这是从技术/情绪/估值信号向基本面信号的跨越。
