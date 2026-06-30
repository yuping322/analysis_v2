# 11 维度因子体系设计方案

> 版本: v2.0 — 2026-06-30  
> 基于 169 个因子 × 146 个有效面板的实证评估

---

## 设计目标

将分散在各类技术指标和基本面信号中的因子，归入 **11 个正交维度**，每个维度回答一个独立的市场问题。直接用于多因子组合构建和市场状态诊断。

---

## 11 维度全景

```
                        ┌─────────────────────────┐
                        │      市场状态诊断         │
                        │  11 个独立信号维度         │
                        └──────────┬──────────────┘
                                   │
       ┌─────────┬─────────┬───────┴───────┬─────────┬─────────┐
       │         │         │               │         │         │
   ┌───┴───┐ ┌───┴───┐ ┌──┴───┐     ┌────┴───┐ ┌──┴───┐ ┌───┴───┐
   │防御    │ │进攻   │ │题材  │     │小盘    │ │量价   │ │波动   │
   │Defense │ │Alpha  │ │Theme │     │SMB     │ │VP     │ │VolRisk│
   └───┬───┘ └───┬───┘ └──┬───┘     └────┬───┘ └──┬───┘ └───┬───┘
       │         │        │              │        │         │
   ┌───┴───┐ ┌───┴───┐ ┌──┴───┐     ┌────┴───┐ ┌──┴───┐ ┌───┴───┐
   │形态   │ │趋势   │ │量能  │     │技术    │ │资金流 │ │宏观   │
   │Pattern│ │Trend  │ │Volume│     │Technical│ │FundFlow│ │Macro  │
   └───────┘ └───────┘ └──────┘     └────────┘ └───────┘ └───────┘
```

| # | 维度 | 回答的问题 | 因子数 | 核心因子 |
|---|------|-----------|--------|---------|
| 1️⃣ | **防御 (Defense)** | 现在避险还是追逐风险？ | 10 | quality, value, dividend, sharpe |
| 2️⃣ | **进攻 (Alpha)** | 趋势跟踪有效还是反转有效？ | 37 | momentum, vpin, block, dragon tiger, return |
| 3️⃣ | **题材 (Theme)** | 散户情绪亢奋还是恐慌？ | 15 | sentiment composite, limit up/down, streak |
| 4️⃣ | **小盘 (SMB)** | 大盘在涨还是小盘在涨？ | 1 | size (ln mcap) |
| 5️⃣ | **量价结构 (VolumePrice)** | 聪明钱在买入还是卖出？ | 8 | vwap, corr_cv, cmf, obv, mf_net, mfi |
| 6️⃣ | **波动风险 (VolatilityRisk)** | 市场需要高波溢价还是低波溢价？ | 15 | volatility, sharpe, kurtosis, skew, atr |
| 7️⃣ | **形态识别 (Pattern)** | K线形态信号可信吗？ | 5 | body, shadow, close_location |
| 8️⃣ | **趋势强度 (Trend)** | 强趋势还是震荡？ | 7 | efficiency_ratio, dist, bias |
| 9️⃣ | **量能 (Volume)** | 资金在放量还是缩量？ | 13 | vol_ma, dvol, amount_ma, volume_ratio |
| 🔟 | **技术 (Technical)** | 基础技术指标指向何方？ | 32 | MA, MACD, KDJ, RSI, Bollinger |
| 1️⃣1️⃣ | **风格 (Style)** | 估值贵还是便宜？ | 3 | PE, EP |

> 注: 另有 **资金流 (FundFlow)**、**宏观 (Macro)**、**行业轮动 (Sector)** 三个维度已预留接口，因数据源停更暂为 0 因子。

---

## 分类规则

每个因子按前缀/名称精确映射到 11 个维度之一。分类优先级决定逻辑（按代码 `categorize()` 中的 elif 顺序）：

```python
# 分类优先级（越高越早匹配）
1. defense_ / value_ / dividend_  → Defense
2. momentum_ / mom_ / vpin_ / block_ / dt_ / return_ / log_return_ / roc_ / trix → Alpha
3. sent_ / limit_ → Theme
4. size → SMB
5. vwap / corr_cv / cmf_ / obv / mf_net / mfi_ → VolumePrice
6. volatility_ / sharpe_ / kurt_ / skew_ / atr_ / vol_20 → VolatilityRisk
7. body / body_ratio / upper_shadow / lower_shadow / close_location → Pattern
8. efficiency_ratio_ / dist_high_ / dist_low_ / ma20_bias / bias_ → Trend
9. vol_ma_ / vma_ / dvol_ / amount_ma_ / volume_ratio / amount_ratio / vol_ratio_ → Volume
10. ma_ / ema_ / boll_ / macd_ / kdj_ / rsi_ / williams_ / cci_ / aroon_ → Technical
11. pe_ / ep → Style
12. (reserved) macro_ / sector_ / flow_  → future
13. → Other (ideally 0)
```

---

## 实证评估 (2026-03-01 → 2026-06-26)

在 169 个因子、146 个有效面板、181 个交易日、1600+ 股票上的评估结果：

### 各维度 IC 表现

| 维度 | 因子数 | 平均 IC | 平均 IR | 显著因子 | 显著率 |
|------|--------|---------|---------|---------|-------|
| **Theme** | 15 | **+0.0598** | **+0.718** | 7 | 46.7% |
| Technical | 32 | +0.0278 | +0.171 | 7 | 21.9% |
| Trend | 7 | +0.0199 | +0.120 | 0 | 0.0% |
| VolumePrice | 8 | +0.0105 | +0.062 | 2 | 25.0% |
| **Alpha** | 37 | +0.0060 | +0.069 | 3 | 8.1% |
| Pattern | 5 | +0.0045 | +0.047 | 0 | 0.0% |
| Defense | 10 | +0.0017 | +0.052 | 3 | 30.0% |
| SMB | 1 | -0.0011 | -0.009 | 0 | 0.0% |
| Style | 3 | -0.0058 | -0.027 | 0 | 0.0% |
| VolatilityRisk | 15 | -0.0106 | -0.105 | 2 | 13.3% |
| Volume | 13 | -0.0122 | -0.097 | 0 | 0.0% |

### 最强因子 Top 10

| 因子 | 维度 | IC | IR | 多空年化 |
|------|------|----|----|---------|
| defense_profitability | Defense | +0.201 | +1.425 | +5.1% |
| sent_streak_down_3 | Theme | +0.260 | +2.215 | +12.6% |
| ma_20 | Technical | +0.077 | +0.456 | -32.5% |
| cmf_20 | VolumePrice | +0.065 | +0.410 | -4.4% |
| boll_mid_20 | Technical | +0.077 | +0.456 | -32.5% |
| sharpe_20 | VolatilityRisk | +0.028 | +0.154 | -3.1% |
| dividend_yield_ttm | Defense | -0.093 | -0.474 | +12.6% |

### 数据状态

| 数据源 | 最新日期 | 可用天数 | 状态 |
|--------|---------|---------|------|
| stock_daily (OHLCV) | 2026-06-26 | 5191 | ✅ 正常 |
| stock_valuation | 2026-06-26 | 2056 | ✅ 正常 |
| limit_data | 2026-06-05 | 746 | ✅ 正常(5日延迟) |
| block_trade | 2026-06-18 | 809 | ✅ 正常 |
| dragon_tiger | 2026-06-18 | 886 | ✅ 正常 |
| north_money | 2026-06-18 | 2690 | ✅ 正常(仅聚合) |
| **money_flow** | **2026-04-14** | **149** | ⚠️ 暂停更新 |
| **bond_yield** | **2025-01-08** | **6992** | ❌ 停更(宏观因子无法运行) |
| **industry_daily** | **2025-01-08** | **1534** | ❌ 停更(行业轮动无法运行) |
| **shibor_rate** | **2025-01-08** | **2301** | ❌ 停更 |

---

## 维度间独立性

11 个维度按信号源正交性设计：

| 强正交 (>0.7) | 部分重叠 (0.3~0.6) | 独立 (<0.3) |
|--------------|-------------------|------------|
| — | Technical vs Trend | Defense vs Alpha |
| — | VolumePrice vs Volume | Theme vs Defense |
| — | Alpha vs Technical | SMB vs all others |
| — | VolatilityRisk vs Trend | Pattern vs all others |

> 注意：Technical 是一个"杂袋"维度（32 个因子），后续可进一步拆分为 TrendSignal / MomentumIndicator / VolatilityBands 等子类。

---

## 组合构建 API

```python
from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data, make_factors, fast_ic_eval

# 1) 加载数据
c, o, h, l, v, a, rets, pe, mc = load_raw_data("data_cache", "2026-01-01", "2026-06-26")

# 2) 构建因子
panels = make_factors(c, o, h, l, v, a, pe, mc)

# 3) 全评估
result = fast_ic_eval(panels, rets, min_dates=20, min_stocks=50)

# 4) 维度分类
from analysis_v2.evaluation.evaluate_defense_alpha_theme import evaluate_new_factors
eval_result = evaluate_new_factors()
```

### 维度面板合成流程

```
各维度子因子
    ↓
截面 z-score 标准化 (factor_batch/_cross_sectional_kernels.py)
    ↓
方向调整 (long/short)
    ↓
带权平均 → 维度得分
    ↓
再次 z-score → 最终维度面板
```

---

## 缺失维度与优先级

### P0 — 数据刷新后可激活

| 维度 | 阻塞原因 | 需要数据 |
|------|---------|---------|
| **宏观 (Macro)** | bond_yield 停更于 2025-01-08 | 国债收益率、期限利差、SHIBOR |
| **行业轮动 (Sector)** | industry_daily 停更于 2025-01-08 | 90 个申万行业指数 |
| **资金流 (FundFlow)** | money_flow 仅到 2026-04-14 | 主力/散户净流入 |

### P1 — 需要新增因子

| 新因子 | 所属维度 | 预期收益 |
|--------|---------|---------|
| 涨停封单率 (limit_order_rate) | Theme | 短线强度度量 |
| 连板强度 (consecutive_limit) | Theme | 题材持续性 |
| 分析师修正 (analyst_revision) | Alpha | 信息流 alpha |
| SUE (标准化未预期盈利) | Alpha | PEAD 最强代理 |
| 机构持仓集中度 (fund_holding) | FundFlow | 聪明钱信号 |

### P2 — 基础设施

| 设施 | 目的 |
|------|------|
| 因子正交化 | 剥离共线信号 |
| Fama-MacBeth 回归 | 维度显著性检验 |
| IC 衰减检验 | 信号时效性 |
| 成交量-动量正交化 | 剥离噪音 |

---

## 与其他文档的关系

| 文档 | 关系 |
|------|------|
| `docs/alpha_source_analysis.md` | Alpha 来源的经济学分析（10 大 Alpha 来源） |
| `docs/analysis_review_20260630.md` | 基于 4 维度的市场分析实证（v4） |
| `data_cache/temp/evaluation/defense_alpha_theme/factor_11d_evaluation.csv` | 完整评估结果 |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 4 维度初始设计 |
| **v2.0** | **2026-06-30** | **扩展为 11 维度体系，0 孤儿因子，完整评估流水线** |

