# 独立评估脚本 — 规格 & 提示词

> 生成: 2026-07-20 | 用途: 每条调研线一个独立的 eval 脚本

---

## 现状: 已存在 vs 缺失

### ✅ 已有独立 eval 脚本 (13 条线)

| # | 线条 | 脚本 | 位置 |
|---|------|------|------|
| 1 | salience_str | `eval_salience_str_ic.py` | `analysis_v2/` |
| 2 | CPV daily proxy | `eval_cpv_ic.py` | `analysis_v2/` |
| 3 | CPV intraday | `run_intraday_cpv_eval.py` | `analysis_v2/` |
| 4 | 筹码分布 (PRP/CYQK_C) | `eval_chip_distribution.py` | `analysis_v2/evaluation/` |
| 5 | 行业反转 | `eval_industry_reversal.py` | `analysis_v2/scripts/` |
| 6 | 新闻情绪 | `eval_news_sentiment.py` | `analysis_v2/evaluation/` |
| 7 | 分析师修订 | `eval_consensus_rev_ic.py` | `analysis_v2/consensus_revision/` |
| 8 | ETF Beta | `eval_etf_beta.py` + `eval_etf_beta_ic.py` | `analysis_v2/evaluation/` + `etf_beta/` |
| 9 | CGO 处置效应 | `eval_cgo_disposition.py` | `analysis_v2/evaluation/` |
| 10 | 龙虎榜 | `eval_dragon_tiger.py` | `analysis_v2/evaluation/` |
| 11 | CTA 期货 | `eval_cta_futures.py` | `analysis_v2/evaluation/` |
| 12 | 跨资产动量/波动率 | `run_ic_eval.py` | `analysis_v2/evaluation/` |
| 13 | 行为因子组合 | `evaluate_behavioral_factors.py` | `scripts/` |

### ❌ 缺失独立 eval 脚本 (2 条线)

| # | 线条 | 因子数 | 数据 | 难度 |
|---|------|--------|------|------|
| 14 | **smart_money** | 3 (q/q_20d/q_5d) | QG stocks parquet | 低 |
| 15 | **CB 可转债** | 9 | CB 专项数据 | 中 |

---

## 每条线的独立规格 & 提示词

### 线14: smart_money (聪明钱因子)

**逻辑**: 天风证券《聪明钱因子 2.0》，用每交易日 S=|R|/ln(V) 识别"聪明钱"时段。高分 S 的日子价格在成交量确认下运行（机构参与）。滚动10天，取S最高的20%天量计算VWAP。

**已有代码**: AV2 `analysis_v2/factors/smart_money_20.py` (核心算法完整，3个FactorBase子类)

**差什么**: 一个独立的 IC 评估脚本，从 QG `data/stocks/*.parquet` 加载 close/volume/amount，直接计算 S/Q 系列因子，做面向池的截面 IC。

**数据**: QG `data/stocks/` 有 ~5200 stocks × 2024-01→2026-06

**因子变体**:

| 因子名 | 定义 |
|--------|------|
| `smart_money_q` | 滚动10天，S最高的20%天的VWAP / 全部VWAP - 1 |
| `smart_money_q_20d` | 同上，滚动20天 |
| `smart_money_q_5d` | 同上，滚动5天 |

**池**: hs300, csi500

**提示词**:

```
在 QuantGPT/analysis_v2/evaluation/ 下建 eval_smart_money_ic.py (独立脚本，不依赖 FactorBase)，

数据加载：
  从 /Users/fengzhi/Downloads/git2/QuantGPT/data/stocks/*.parquet 加载
  trade_date, stock_code, close, volume, amount
  日期范围 2024-01-01 → 2026-06-30
  stock_code 列统一为 sh_XXXXXX / sz_XXXXXX 格式（用 replace('.','_')）

池筛选：
  从 analysis_v2/data_cache/stock_pools/ 或直接在脚本里硬编码 hs300/csi500 成分股列表
  如果没有 csv，先用全部股票（pool=all），后续可替换

因子计算 (纯 numpy/pandas)：
  S = abs(pct_change) / ln(volume + 1)   # daily per stock
  对每个 stock 滚动 10 天 window：
    每窗口内按 S 降序排序，取前 20% 的天
    计算 VWAP_smart = sum(close * volume for smart days) / sum(volume for smart days)
    计算 VWAP_all = sum(close * volume for all days) / sum(volume for all days)
    Q = VWAP_smart / VWAP_all - 1

  Q_20d: 窗口 20 天，同样逻辑
  Q_5d:  窗口 5 天，同样逻辑

  输出 3 个 factor wide DataFrame (date × stock)

IC 评估：
  forward return = ln(close_t+h / close_t)  # h in [5, 20, 60]
  每个 horizon: cross-sectional Spearman rank IC per date
  IS=2024-01→2025-12, OOS=2026-01→2026-06
  按池分别评估 (hs300, csi500)

输出：
  打印表格：因子 × 池 × 区间 × horizon → mean_ic, ic_ir, win_rate, n_dates
  写入 analysis_v2/evaluation/reports/smart_money_ic.csv + smart_money_ic.md

性能要求：
  股票上限 500 只，向量化操作（无逐股for循环）
  预计耗时 <60秒
```

---

### 线15: CB 可转债 (9因子)

**逻辑**: 可转债截面因子，之前 IS→OOS 过拟合。需要重新独立评估。

**已有代码**: AV2 `analysis_v2/factors/convertible_bond.py` 有 FactorBase 框架, QG `docs/research/cb_factor_research_*.md` 有详细的因子定义和回测结果。

**差什么**: 一个独立 IC 评估脚本，使用 QG `data/stocks/` 的底层正股数据 + CB 专项数据（转股价、溢价率等）。

**因子清单** (9因子):

| 因子 | 定义 | 方向 |
|------|------|------|
| `cb_underlying_momentum` | 正股20日动量 | 正值→CB涨 |
| `cb_underlying_reversal` | 正股5日反转 | 负值→CB涨 |
| `cb_premium` | 转股溢价率 = (CB价 - 转股价值) / 转股价值 | 负值→低估 |
| `cb_premium_5d` | 溢价率5日变化 | 负值→改善 |
| `cb_delta` | CB对正股的敏感度 (Black-Scholes delta近似) | 正值→跟涨 |
| `cb_double_low` | 双低 = 溢价率 rank + 价格 rank (越低越好) | 负值→双低 |
| `cb_ytm` | 到期收益率 = (面值+剩余利息)/现价 - 1 | 正值→高收益 |
| `cb_convexity` | 凸性 = delta变化率 | 正值→跟涨加速 |
| `cb_liquidity` | 流动性 = 20日日均成交额 rank | 正值→高流动性 |

**池**: 全市场可转债 (一般 400-500 只)

**数据来源**:
- 正股数据: QG `data/stocks/*.parquet` (close, volume)
- CB 专项数据: 需要 AKShare `bond_cb_jsl` 或 Tushare `cb_daily`。可以先用 QG parquet 做正股因子，CB 特有因子（溢价率、ytm、delta）暂用 price-proxy 或下载

**提示词**:

```
在 QuantGPT/analysis_v2/evaluation/ 下建 eval_cb_factors_ic.py，

数据准备（3选1）:
  A. 如果有 CB 专项 parquet (如 data_cache/cb_daily/):
     直接读取，字段: trade_date, cb_code, stock_code, cb_close, premium_rate, ytm, conversion_price, outstanding
  B. 如果用 AKShare:
     调用 akshare.bond_cb_jsl() 获取当日全市场CB行情
     缓存到 data_cache/cb_daily/date=YYYY-MM-DD/data.parquet
  C. 如果只有正股数据:
     先用正股做 cb_underlying_momentum 和 cb_underlying_reversal
     CB 特有因子后续下载数据后补跑

因子计算：
  正股类（直接从 QG stocks parquet 算）:
    cb_underlying_momentum = rank(close / close_shift(20) - 1)
    cb_underlying_reversal  = rank(-(close / close_shift(5) - 1))

  CB 特有类（需 CB 行情数据）:
    cb_premium = rank(-premium_rate)  # 溢价率越低越好
    cb_premium_5d = rank(-(premium_rate - premium_rate_shift(5)))  # 溢价率改善
    cb_delta = rank(black_scholes_delta(stock_price, strike=conversion_price, ...))
    cb_double_low = rank(rank(premium_rate) + rank(cb_price_percentile), reverse)
    cb_ytm = rank(ytm)
    cb_convexity = rank(delta(t) - delta(t-20))
    cb_liquidity = rank(rolling_mean(amount, 20))

  如果 CB 数据不可得，先用正股类因子跑 IC，标记 CB 特有因子为 "data pending"

IC 评估：
  截面 Spearman rank IC (所有CB stocks, 按日)
  forward: 5d/10d/20d CB收益率
  IS=2023-01→2025-06, OOS=2025-07→2026-06
  (CB 市场 2023 年前数据可能不完整，根据实际数据调整)

输出：
  表格：因子 × 区间 × horizon → mean_ic, ic_ir, win_rate, n_dates
  analysis_v2/evaluation/reports/cb_factors_ic.csv + cb_factors_ic.md

已知陷阱 (从之前研究):
  cb_double_low IS ICIR=+0.72 → OOS=+0.004  (过拟合)
  cb_ytm       IS ICIR=+0.53 → OOS=-0.003  (过拟合)
  脚本需要按年做 rolling IS 评估来捕捉过拟合

性能：
  CB 股票量~400-500只，无限制
```

---

### 额外: 已有线但需要改进的脚本

如果你想把已有线的脚本做得更独立/更规范:

**B+3: Salience STR 跨池稳定化**

```
在 QuantGPT/analysis_v2/evaluation/ 下建 eval_salience_stability.py，

目标: 对比 salience_str 的 4 种改进变体在 csi1000/csi500/hs300 三池的表现

因子变体:
  v0: 原始 = rank(-1 * ts_max(returns,20) / (ts_std(returns,60) + 0.001))  # 现有
  v1: 行业中性化后 rank
  v2: ts_rank(returns, 20)  # 取消极端值处理，改用纯rank
  v3: rank(-ts_max(returns,20)) / (rank(ts_std(returns,60)) + 0.1)  # rank分母

数据: QG data/stocks/*.parquet
池: csi1000, csi500, hs300 (成分股硬编码或从 stock_pools csv 加载)
区间: IS=2023-01→2025-12, OOS=2026-01→2026-06
horizon: 20d
IC: 截面 Spearman rank per pool × date

输出:
  v0-v3 × 3池 × IS/OOS 的 IC对比表
  analysis_v2/evaluation/reports/salience_stability_ic.csv
```

**B+2: CPV intraday 1-min 重测**

```
在 QuantGPT/analysis_v2/evaluation/ 下建 eval_cpv_1min.py，

对比 3 个 CPV 变体:
  A) daily_proxy_cpv: corr(returns, vol_changes, 20d) 用日频数据  # OOS IC=-0.112
  B) 5-min intraday CPV (已有结果: |IC|≈0.02)
  C) 1-min intraday CPV (待评估)

数据: analysis_v2/data_cache/market_data/intraday/ (已有1分钟K线)
因子: CPV = cross-sectional rank of corr(1min_returns, 1min_vol_changes, 20d)
池: CSI500 (可用全部有intraday数据的stock)
IS/OOS: 根据intraday数据实际范围
horizon: 5d/10d/20d

输出: 3变体 IC 对比 (mean_ic, ic_ir, win_rate)
       analysis_v2/evaluation/reports/cpv_1min_comparison.csv
```

---

## 对照总表

| # | 线条 | 因子数 | Eval脚本 | 状态 |
|---|------|--------|---------|------|
| 1 | salience_str | 1 | eval_salience_str_ic.py | ✅ |
| 2 | CPV daily | 1 | eval_cpv_ic.py | ✅ |
| 3 | CPV intraday | 1 | run_intraday_cpv_eval.py | ✅ |
| 4 | 筹码分布 | 4 | eval_chip_distribution.py | ✅ |
| 5 | 行业反转 | 2 | eval_industry_reversal.py | ✅ |
| 6 | 新闻情绪 | 3 | eval_news_sentiment.py | ✅ |
| 7 | 分析师修订 | 7/7* | eval_consensus_rev_ic.py | ✅ |
| 8 | ETF Beta | 4 | eval_etf_beta.py | ✅ |
| 9 | CGO 处置效应 | 3 | eval_cgo_disposition.py | ✅ |
| 10 | 龙虎榜 | 5 | eval_dragon_tiger.py | ✅ |
| 11 | CTA 期货 | N | eval_cta_futures.py | ✅ |
| 12 | 跨资产动量 | 8 | run_ic_eval.py | ✅ |
| 13 | 行为因子 | 2 | evaluate_behavioral_factors.py | ✅ |
| **14** | **smart_money** | 3 | **—** | **❌ 缺** |
| **15** | **CB 可转债** | 9 | **—** | **❌ 缺** |
| — | Cascade P1-P6 | — | 策略层，不用eval | N/A |
| — | Factor Momentum | — | 治理层，不用eval | N/A |

*7 proxy 因子 + 7 真实 consensus 因子

---

## 脚本写法参考

所有独立 eval 脚本应遵循这个模板（参考 `eval_cgo_disposition.py`）：

1. **无外部依赖**: 不依赖 `FactorBase`、`FactorRegistry`、`analysis_v2.factors.*`
2. **数据直接从 Parquet 加载**: `pd.read_parquet(QG/data/stocks/*.parquet)`
3. **因子计算用 numpy/pandas 向量化**: 避免逐股循环
4. **IC 用截面 Spearman rank**: `scipy.stats.spearmanr`
5. **输出格式**: 终端表格 + CSV + Markdown 报告
6. **位置**: `analysis_v2/evaluation/eval_XXX_ic.py`
7. **报告**: `analysis_v2/evaluation/reports/XXX_ic.csv` + `.md`

已有的好模板: `eval_cgo_disposition.py` (最简洁), `eval_dragon_tiger.py` (外部数据源示例)
