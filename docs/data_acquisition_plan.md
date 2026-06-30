# 数据获取与因子开发方案 v2

## 概述

基于对 AKShare / Tushare 数据源的调研，以及全量数据新鲜度扫描，规划四维度因子（防御底仓、进攻 Alpha、小盘暴露、短线题材）缺失数据的获取路径和因子开发顺序。

---

## 一、数据现状（2026-06-30 扫描）

### ✅ 已缓存 + 可用

| 数据集 | 覆盖范围 | 最新日期 | 说明 |
|--------|----------|---------|------|
| `stock_daily` | 5191 天 × 5193 股 | **2026-06-26** | OHLCV + amount + volume，主力数据源 |
| `stock_valuation` | 2056 天 | **2026-06-26** | PE/PB/PS/PCF/PEG/MCap/DV_ratio/DV_ttm |
| `block_trade` | 809 天 × 912 股 | **2026-06-18** | 大宗交易（premium_rate, amount_to_float_ratio） |
| `dragon_tiger` | 886 天 | **2026-06-18** | 龙虎榜（buy_amount, sell_amount, net_amount） |
| `north_money` | 2690 天 | **2026-06-18** | 北向资金总额（**总量级别，非个股**） |
| `index_daily` | 各指数日线 | **2026-06-26** | 用于基准收益 |

### ⚠️ 可用但需更新

| 数据集 | 覆盖范围 | 最新日期 | 落后天数 | 说明 |
|--------|----------|---------|:-------:|------|
| `limit_up_pool` | 85 天 | **2026-06-09** | 21 天 | 涨停池（limit_times, turnover_rate） |
| `limit_down_pool` | 95 天 | **2026-06-09** | 21 天 | 跌停池 |
| `industry_daily` | 1534 天 × 90 行业 | **2026-05-07** | 54 天 | 行业指数日线 |
| `north_holdings` | 2024 天 × 707 股 | **2026-03-31** | 91 天 | 北向持仓明细（个股级别） |
| `money_flow` | 149 天 | **2026-05-08** | 53 天 | 资金流向（超大单/大单/中单/小单） |
| `limit_stats` | 64 天 | **2026-05-08** | 53 天 | 涨停跌停统计 |

### ❌ 缺失数据

| 缺失数据 | 影响因子数量 | 用于哪个维度 | 状态 |
|----------|:-----------:|-------------|:----:|
| **Industry stock mapping** | 12+ | Alpha（行业动量）、题材 | **仅 3 只股票，需重下** |
| Concept 概念板块映射 | 5+ | 短线题材（题材联动） | 未下载 |
| 分析师预测 | 8 | Alpha（分析师预期） | 未下载 |
| 财务季报数据 | 216 | 防御底仓（质量因子） | 未下载 |

### ⚠️ 已有数据但未写成因子

| 数据 | 天数 | 待开发因子 | 优先级 |
|------|:----:|-----------|:------:|
| `block_trade` | 809 | 折价率、大宗成交比、大宗交易信号 | P0 |
| `dragon_tiger` | 886 | 龙虎榜净额因子、买卖比、综合强度 | P0 |
| `dv_ttm / dv_ratio` | 2056 | 分红稳定性、分红增长 | P0 |
| `limit_up_pool` | 85 | 连板强度、封板率 proxy | P1 |

### 🐛 已知数据问题

| 问题 | 影响 | 发生日期 | 修复方案 |
|------|------|---------|---------|
| `adjust` 列从 hfq → 缺失/qfq | 跨窗口 rolling 因子 | 2026-06-18 | `fast_batch_evaluator.py` 已修复 |
| amount 量级突变 ~100-300x | 成交额/量相关因子 | 2026-06-18 | 数据源切换，待排查 |
| `stock_daily` 两个 schema 变体 | 加载兼容问题 | 持续 | 已修复 |

---

## 二、AKShare API 调研结果

### 2.1 Industry 行业板块映射 ← P0

```
API: ak.stock_board_industry_name_em()  → 496 行业 (东财分类)
API: ak.stock_board_industry_cons_em(board_name) → 每行业成分股
```
- 496 行业 × ~2s = **~17 分钟**（单线程）/ **~2 分钟**（8 线程并行）
- 覆盖 ~5000 只股票
- 输出: `data_cache/market_data/meta/industry/`

### 2.2 Concept 概念板块映射 ← P1

```
API: ak.stock_board_concept_name_em()  → 494 概念
API: ak.stock_board_concept_cons_em(board_name) → 每概念成分股
```
- 494 概念 × ~2s = **~16 分钟**（单线程）
- 用于题材联动因子

### 2.3 Financial 财务数据 ← P2

```
API: ak.stock_financial_analysis_indicator(symbol, start_year) → 86 指标/股
```
- 每只股票 ~6s，5000 只 → **8.3 小时**（太慢）
- **优化**: 只下载 top 500 活跃股 → ~50 分钟
- 可用 Tushare 批量接口替代（faster）

### 2.4 Analyst 分析师预测 ← P1

```
API: ak.stock_profit_forecast_em()  → 2765 只股票，~4 秒
```
- 包含：研报数、买入/增持评级、2025-2028 预测 EPS
- 输出: `data_cache/market_data/daily/analyst_forecast/`

### 2.5 Industry 行业日线

已有 90 行业日线（至 2026-05-07），需补充 406 行业：
```
API: ak.stock_board_industry_hist_em(board_name)
```

---

## 三、Tushare 替代调研

Tushare Pro（token: 4b3396...）：

| 接口 | 用途 | 速度 |
|------|------|:----:|
| `income` | 利润表 | 批量 |
| `balancesheet` | 资产负债表 | 批量 |
| `cashflow` | 现金流量表 | 批量 |
| `financial_indicator` | 财务指标 | 批量 |
| `forecast` | 业绩预告 | 批量 |

**建议**: Tushare 作为 AKShare 的 fallback，主要用于财务数据批量获取。

---

## 四、数据获取方案

### Phase 0: 零数据成本因子（已有缓存 → 因子，无需新下载）

| 因子名 | 维度 | 数据源 | 开发状态 |
|--------|------|--------|:-------:|
| `dividend_stability` | 防御底仓 | dv_ttm 60d CV | ❌ 待开发 |
| `dividend_growth_ttm` | 防御底仓 | dv_ttm 年同比 | ❌ 待开发 |
| `block_premium_rate` | 进攻 Alpha | block_trade.premium_rate | ❌ 待开发 |
| `block_volume_ratio` | 进攻 Alpha | block_trade.volume / daily_volume | ❌ 待开发 |
| `block_signal` | 进攻 Alpha | 折价率 + 成交量信号 | ❌ 待开发 |
| `dt_net_amount` | 进攻 Alpha | dragon_tiger.net_amount | ❌ 待开发 |
| `dt_buy_sell_ratio` | 进攻 Alpha | dragon_tiger.buy/sell ratio | ❌ 待开发 |
| `dt_strength` | 进攻 Alpha | net_amount / total_turnover | ❌ 待开发 |
| `limit_up_times` | 短线题材 | limit_up_pool.limit_times | ❌ 待开发 |
| `defense_composite_score` | 防御底仓 | Quality+Value+LowVol+Dividend 合成 | ❌ 待开发 |
| `sentiment_composite_bw` | 短线题材 | 换手率+波动率+活跃度+AD比率 | ✅ 已有 |

### Phase 1: 一次下载 → 因子（需数据下载）

| 任务 | 时间预估 | 生成因子 | 优先级 |
|------|:-------:|---------|:------:|
| 下载行业映射 (496 板块 × 成分股) | ~17min 单线程 / ~2min 并行 | industry_momentum, industry_exposure | P0 |
| 下载分析师预测 | ~10s | analyst_eps_growth, analyst_upgrade | P1 |
| 下载概念板块映射 (494 概念) | ~16min | concept_momentum, concept_exposure | P1 |
| 更新涨停池(limit_up_pool) | ~10s | 连板强度、封板信号 | P1 |
| 更新行业日线(496 行业) | ~17min | industry_relative_strength | P1 |

### Phase 2: 财务数据（慢，需分阶段）

| 任务 | 时间预估 | 生成因子 |
|------|:-------:|---------|
| 下载 top 500 股票财务指标 | ~50min | quality_ROE, quality_ROA |
| 下载三大报表（Tushare 批量） | ~30min | quality_ACCA, quality_DSRI, altman_z |
| 全量财务指标 | ~8h | quality_GMI, M_SCORE |

---

## 五、因子开发顺序

```
Phase 0 ──── 零数据成本（BlockTrade/DragonTiger/分红/防御复合）
    │
    ▼
Phase 1 ──── 下载行业映射 + 分析师预测 → 行业动量 + 分析师因子
    │
    ▼
Phase 2 ──── 下载财务数据 → 质量因子套件（ROE/ACCA/DSRI/AltmanZ）
    │
    ▼
Phase 3 ──── 复合因子（Defense Score / Alpha Score / Sentiment Composite）
```

---

## 六、评估方案

使用现有 `analysis_v2/evaluation/` 框架逐轮评估：

```
Round 0: evaluate_defense_alpha_theme.py — 已有 153 因子基线 ✅
Round 1: Phase 0 新因子（BlockTrade/DragonTiger/Dividend）→ IC/IR
Round 2: Phase 1 新因子（行业动量/分析师）→ IC/IR
Round 3: Phase 2 新因子（质量财务）→ IC/IR
Round 4: 复合因子 vs 单因子对比
```
