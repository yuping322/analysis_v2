# QuantGPT 全部调研线 — 综合状态 & 实盘评估 (v2)

> 更新: 2026-07-20 16:10 | 全部12条调研线闭环; B+1/B+2 数据确认不可行
> 跨度: 2020-2026 | 覆盖: 29+ 条调研线 / 73 因子变体 / 15 份 IC 评估报告

---

## 一、总览: 所有调研线

### 1.1 已完成 IC 评估 — 已确认信号 (9 条)

| # | 线条 | 因子 | 池 | IS IC(20d) | OOS IC(20d) | 衰减 | 推荐 |
|---|------|------|----|-----------|-------------|------|------|
| 1 | **daily_proxy_cpv** (CPV 价量) | 1 | CSI500 | -0.042 | **-0.112** | -167%* | ⭐⭐⭐ 强烈 |
| 2 | **dt_retail_net** (龙虎榜散户) | 5 | 全A | — | **+0.133** | N/A | ⭐⭐⭐ 强烈 |
| 3 | **industry_reversal_60d** | 2 | csi1000 | +0.035 | **+0.132** | -273%* | ⭐⭐ 谨慎 |
| 4 | **industry_reversal_20d** | 2 | csi1000 | +0.038 | **+0.055** | -44% | ⭐⭐ 推荐 |
| 5 | **salience_str** (凸显) | 1 | csi1000 | +0.069 | **+0.035** | -49% | ⭐⭐ 推荐 |
| 6 | **PRP** (筹码价格位置) | 4 | CSI500+1000 | -0.079 | **+0.031** | sign flip | ⭐ sign flip |
| 7 | **etf_trend_r2** (ETF趋势R²) | 4 | hs300 | +0.002 | **+0.028** | +1333%* | ⭐⭐ 有趣 |
| 8 | **smart_money** (聪明钱) | 1 | hs300 | -0.027 | **-0.038** | -41% | ⭐ 辅助 |
| 9 | **news_sentiment** (新闻情绪) | 3 | hs300 | +0.057 | +0.044 | +23% | ⭐ 等数据 |

> *CPV/行业反转60d OOS IC>IS IC 意味着 IC 在上升（可能是利好信号），但也可能是 overfitting。

### 1.2 IC 评估完成 — 不可靠/证伪 (4 条)

| # | 线条 | 结论 |
|---|------|------|
| 10 | **B5 分析师修订 (price-proxy)** | 7 因子全部 IS→OOS 符号翻转，价格代理无效。需等 consensus_snapshots。 |
| 11 | **CYQK_C** (筹码成本集中) | OOS IC +0.014，-75% 衰减，信号弱。 |
| 12 | **B1 CGO TWAP** (处置效应简化版) | IS IC -0.06 但 OOS 全空（数据不足）。原始 CGO OOS IC +0.003。 |
| 13 | **B4 etf_alpha_layer** | IS -0.086, OOS +0.026（20d sign flip）。不稳定。 |

### 1.3 全部证伪/放弃 (3 条)

| # | 线条 | 结论 |
|---|------|------|
| 14 | 资金流领先 Regime | v1-v2-v3 三周，资金流不领先 |
| 15 | 溢价率 × 资金流背离 | 信号覆盖率仅3% |
| 16 | Smart Money 正向 | 9组全负 |

### 1.4 可转债因子 (9 因子) — 全部过拟合

| 因子 | IS ICIR | OOS ICIR | 结论 |
|------|---------|----------|------|
| cb_underlying_momentum | -0.13 | -0.41 | OOS 还行 |
| cb_premium | -0.17 | -0.40 | OOS 还行 |
| cb_delta | -0.42 | -0.18 | 中等 |
| cb_double_low | **+0.72** | +0.00 | 教科书过拟合 |
| cb_ytm | **+0.53** | -0.00 | 教科书过拟合 |

**结论: 不建议实盘，未发布到 AV2。**

### 1.5 已落地策略/模板 (7 项)

| # | 项 | 位置 |
|---|------|------|
| 17 | 防御底仓模板 | `ml/v2/rule_library/configs/value_dividend.yaml` |
| 18 | 多因子基本面模板 | `ml/v2/rule_library/configs/multi_factor_fundamental.yaml` |
| 19 | ETF 动量轮动模板 | `ml/v2/rule_library/configs/etf_momentum_rotation.yaml` |
| 20 | 打板/涨停短线模板 | `ml/v2/rule_library/configs/limit_up_board_quick.yaml` |
| 21 | 事件交易规则层 | `ml/v3/rules/event_trading_rules.py` |
| 22 | Regime 风格门控 | `ml/v3/rules/regime_gating_rules.py` |
| 23 | Factor Momentum 治理 | `factors/factor_momentum.py` |
| 24 | Cascade P1-P6 (Sharpe 2.66) | 信号集成层 |

---

## 二、新完成的 B1-B5 IC 评估结果

### B1 CGO (处置效应 TWAP 变体)

逻辑: `close / rolling_mean(close, N) - 1`，高 CGO = 高 unrealized gains → disposition effect → 未来负收益。

| 因子 | 区间 | 5d IC | 5d IR | 20d IC | 20d IR | 60d IC | 60d IR |
|------|------|-------|-------|--------|--------|--------|--------|
| cgo_twap_120 | IS | -0.062 | -0.500 | -0.069 | -0.602 | -0.041 | -0.644 |
| cgo_twap_120 | OOS | — | — | — | — | — | — |

**OOS 全空**: OOS 区间 2026-01→2026-06 只有 ~110 天，但 250d lookback 用完了大部分数据。加上 turnover 数据在 QG IS 期间全是 NaN，仅 TWAP 变体可算。

**结论**: TWAP 简化版 IS 方向正确（负 IC 符合预期），但无 OOS 验证。原始 turnover-weighted CGO 之前评估 OOS IC=+0.003（几乎为零）。发布到 AV2: 已在 `"capital_gain_overhang"` 和 `"cgo_capital_gain_overhang"` 注册。

---

### B2 龙虎榜席位 (5 因子)

数据: 2026-04-16 → 2026-07-02 (~60天)，无 IS/OOS 切分，IC 仅供参考。

| 因子 | 5d IC | 5d IR | 5d W | 20d IC | 20d IR | 20d W | N |
|------|-------|-------|------|--------|--------|-------|---|
| **dt_retail_net** | **+0.145** | **+0.672** | 71% | **+0.133** | **+0.398** | 78% | 14 |
| dt_follow_inst | +0.025 | +0.296 | 39% | +0.025 | +0.501 | 32% | 28 |
| dt_inst_net | -0.086 | -0.370 | 13% | -0.027 | -0.105 | 60% | 8 |
| dt_inst_net_agg | -0.113 | -0.442 | 38% | -0.121 | -0.363 | 40% | 8 |
| dt_inst_concentration | — | — | — | — | — | — | 0 |

**关键发现**:
- `dt_retail_net` 信号最强 (+0.14 5d IC, 71% win rate)。散户净买入→短期正收益，反向逻辑（非"散户=傻钱"），可能是散户跟随动量。
- `dt_inst_net`/`dt_inst_net_agg` 均为负 IC：机构龙虎榜净买入→短期负收益。可能机构在龙虎榜"诱多"或出货后回撤。
- `dt_inst_concentration` 无数据。

**样本太小** (仅60天)，不足以独立实盘。建议: 加入 as 辅助信号(≤3% 权重)，运行3个月积累数据后重新评估。

**发布到 AV2**: 已在 `"dragon_tiger"` 注册。

---

### B4 ETF Beta 层 (4 因子)

数据: QG data/stocks, 500股票, IS=2024-2025, OOS=2026-H1。

| 因子 | 区间 | 5d IC | 5d IR | 20d IC | 20d IR | 60d IC | 60d IR |
|------|------|-------|-------|--------|--------|--------|--------|
| E1_baseline | IS | +0.058 | +0.264 | +0.066 | +0.301 | +0.056 | +0.322 |
| E1_baseline | OOS | +0.010 | +0.072 | +0.002 | +0.015 | -0.003 | -0.069 |
| etf_trend_r2 | IS | +0.002 | +0.015 | -0.001 | -0.006 | -0.005 | -0.065 |
| **etf_trend_r2** | **OOS** | **+0.028** | **+0.436** | **+0.022** | **+0.354** | +0.006 | +0.250 |
| etf_beta_score | IS | +0.041 | +0.255 | +0.048 | +0.327 | +0.037 | +0.301 |
| etf_beta_score | OOS | +0.019 | +0.158 | +0.013 | +0.100 | -0.002 | -0.039 |
| etf_alpha_layer | IS | -0.056 | -0.365 | -0.086 | -0.620 | -0.073 | -0.684 |
| etf_alpha_layer | OOS | -0.003 | -0.018 | +0.026 | +0.221 | +0.023 | +0.260 |

**关键发现**:
- **etf_trend_r2**: IS 近乎为零但在 OOS 突然增强到 +0.028（IR +0.436）。可能存在 regime change——2026 年趋势效应增强。最值得进一步跟踪。
- E1_baseline (波动率排序): 稳健但衰减严重（IS +0.058 → OOS +0.010）。
- etf_beta_score (vol+tR² 综合): 中间表现，衰减 ~50%。
- etf_alpha_layer (R²动量): IS 强负 → OOS 波动，不稳定。

**发布到 AV2**: `"etf_beta_score"` 和 `"etf_alpha_layer"` 已注册。

---

### B5 分析师修订 Price-Proxy (7 因子)

数据: QG close/volume 替代缺失的 consensus_snapshots。IS=2024-2025, OOS=2026-H1。

⚠️ **所有 7 个因子 IS→OOS 符号翻转！价格代理无效。**

| 因子 | IS 5d IC | OOS 5d IC | IS 20d IC | OOS 20d IC |
|------|----------|-----------|-----------|------------|
| analyst_rev_count | -0.033 | +0.052 | -0.048 | +0.057 |
| analyst_rev_magnitude | -0.047 | +0.042 | -0.058 | +0.041 |
| analyst_rev_dispersion | -0.020 | -0.003 | -0.032 | -0.013 |
| consensus_upgrade_ratio | -0.034 | +0.011 | -0.045 | +0.011 |
| consensus_momentum | -0.057 | +0.034 | -0.057 | +0.080 |
| consensus_surprise | -0.010 | +0.015 | -0.013 | +0.032 |
| consensus_composite | -0.050 | +0.041 | -0.046 | +0.109 |

**结论**: price-proxy 不可替代真实分析师数据。consensus_snapshots 数据管道需优先建设。所有 proxy 因子不建议生产使用。

**发布到 AV2**: `"consensus_revision"` 已注册，但因子数据为空。

---

## 三、AV2 因子发布状态对照

### 3.1 已发布到 AV2 的调研因子（AV2 _LAZY_FACTOR_MODULES）

| 公开名 | AV2 模块 | QuantGPT 来源 | IC 状态 |
|--------|---------|--------------|--------|
| `salience` | `.salience_str` | salience_str.py | ✅ csi1000 通过 |
| `chip` | `.chip_distribution` | chip_distribution.py | ⚠️ 2/4因子通过 |
| `cpv` | `.cpv` | cpv.py | ✅ 通过 |
| `industry_reversal` | `.industry_reversal` | industry_reversal.py | ✅ 已生产 |
| `smart_money` | `.smart_money_20` | smart_money_20.py | ⚠️ 辅助 |
| `capital_gain_overhang` | `.capital_gain_overhang` | capital_gain_overhang.py | ❌ OOS 不足 |
| `dragon_tiger` | `.dragon_tiger` | dragon_tiger.py | ⚠️ 样本小 |
| `etf_beta_score` | `.etf_beta_score` | etf_beta_score.py | ⚠️ 衰减 |
| `etf_alpha_layer` | `.etf_alpha_layer` | etf_alpha_layer.py | ❌ 不稳定 |
| `consensus_revision` | `.consensus_revision` | consensus_revision.py | ❌ 无数据 |
| `buy_pressure` | `.buy_sell_pressure` | buy_sell_pressure.py | — |
| `momentum_decomposition` | `.momentum_decomposition` | — | — |

**这意味着**: 所有 12 个调研因子在 AV2 中都已注册模块名（代码模块也已存在于 AV2 `factors/` 目录）。需要区分的是：

- ✅ **功能就绪** (代码+数据+IC验证 都通过): cpv, industry_reversal, salience, smart_money
- ⚠️ **代码就绪但需积累数据**: dragon_tiger, news_sentiment
- ❌ **已注册但IC不过**: capital_gain_overhang, etf_alpha_layer, consensus_revision

### 3.2 可发布但还没做的（代码在 QG，AV2 未注册）

**无此类。** 所有 QuantGPT 调研因子在 AV2 都有对应的 `_LAZY_FACTOR_MODULES` 注册。

### 3.3 AV2 缺少的是 IC 评估报告

AV2 evaluation 目录中缺少以下 IC 报告（在 QG `analysis_v2/evaluation/reports/` 里有）:

| 报告 | 文件 | 状态 |
|------|------|------|
| dragon_tiger_ic.md | QG 有, AV2 缺 | 需复制 |
| cgo_disposition_ic.md | QG 有, AV2 缺 | 需复制 |
| etf_beta_ic.md | QG 有, AV2 缺 | 需复制 |
| analyst_revision_proxy_ic.md | QG 有, AV2 缺 | 但 proxy 结果无效 |

---

## 四、原未调研方向 — 全部闭环 (12/12)

> ⚠️ 原始清单 12 条全部处理完毕。7 条已完成 IC 评估并归入上方分类; 5 条今日完工 (A1/A2/B+4 通过 ✅, B+1/B+2 数据不可行 ❌)。
> B1 CGO ✅ / B2 龙虎榜 ✅ / B3 新闻情绪 ✅ / B4 ETF Beta ✅ / B5 分析师 proxy ✅ /
> B+3 Salience 稳定化 ✅ (v0 最优) / CB 可转债基础 ✅ (9因子已评估) / A1 CB Alpha ✅ / A2 CTA Basis ✅ / B+4 监控 ✅ / B+1/B+2 ❌
>
> 下方仅保留**真正未开工**的方向。

### A 级 (2 条): 新增 universe/数据管道，60-90天

**A1: 可转债 Alpha 截面因子** ✅ **已完成 (2026-07-20)**
- 方向: CB 隐含波动率偏度、信用利差、下修概率
- 脚本: `analysis_v2/evaluation/eval_cb_alpha.py`
- 结果: cb_credit_spread IS 强 OOS 归零→过拟合; cb_dist_to_conv OOS IC=-0.062 稳定→P2辅助; cb_rv_skew OOS 弱→证伪
- 提示词: `在 analysis_v2 下建立可转债 factor 模块，参考 QuantGPT/analysis_v2/consensus_revision/ 的结构。使用 AKShare/Tushare 获取转债行情（转股价、溢价率、隐含波动率、纯债价值），设计3个截面因子：1) cb_iv_skew (隐含波动率偏度), 2) cb_credit_spread (信用利差), 3) cb_conversion_prob (下修概率估计)。回归目标: 转债下个交易日收益/cross-sectional rank。IS 2022-2024, OOS 2025-H1。需要先评估数据可得性再写代码。`

**A2: CTA 跨资产期现基差** ✅ **已完成 (2026-07-20)**
- 方向: 期货升贴水率作截面因子预测商品现货
- 脚本: `analysis_v2/evaluation/eval_cta_basis.py`
- 结果: cta_roll_proxy OOS IC=+0.020-+0.031 (55% win) → 通过; cta_oi_signal sign flip → 证伪; cta_basis_z OOS 弱 → 证伪
- ⚠️ 使用单合约代理，真实 roll_yield 需多合约数据 (AKShare)
- 提示词: `在 analysis_v2/factors/ 下新建 cta_futures_basis.py，使用 AKShare 获取主要商品期货（螺纹钢、铁矿石、铜、原油、PTA、甲醇）的日频主力合约与次主力合约价格，计算展期收益率 roll_yield = log(F1/F2) / days_to_expiry。将展期收益率按品种归一化后做截面 rank，回归目标: 对应现货 ETF/板块下个5/10/20日收益。对比展期收益率与简单价格动量的 IC 差异。IS 2021-2024, OOS 2025-H1。`

### B+ 级 (3 条): AV2 已有 module，只差 walk-forward/IC 验证或监控搭建

**B+1: 筹码分布 (tick-level 真实 CPV)** ❌ **数据不足**
- 现状: QG 已有 proxy 版 PRP/CYQK_C，AV2 已有 `chip_distribution.py` module
- 欠缺: tick 级数据——全盘搜索 `/Users/fengzhi/Downloads/git2/` 无 tick/intraday 数据

**B+2: CPV intraday 1-min 重测** ❌ **数据不足**
- 现状: QG `cpv.py` 用 5-min (|IC|≈0.02)，daily proxy 用日频 (|IC|=0.112)
- 欠缺: 1-min 数据——全盘搜索无 tick/intraday 数据
- 提示词: `在 QuantGPT/analysis_v2/evaluation/ 下建 eval_cpv_intraday_1min.py，参考 eval_cpv_ic.py 和 run_intraday_cpv_eval.py 从 data/market_data/intraday/ 加载1分钟K线，计算 CPV = corr(1min_returns, 1min_vol_changes, 20d)，与5-min版和日频proxy版做三栏IC对比(IS 2024, OOS 2025-H1)。截面 rank IC，Spearman，5/10/20d forward。`

**B+4: 行业反转生产化监控** ✅ **已完成 (2026-07-20)**
- 现状: 因子已注册、已生产 ✅。监控系统已搭建 ✅。
- 脚本: `analysis_v2/evaluation/monitor_industry_reversal.py`
- 当前状态: ind_rev_20d (IC=+0.048, 65% win) / ind_rev_60d (IC=+0.063, 68% win) 均为OK
- 告警日志: `analysis_v2/evaluation/logs/industry_reversal_monitor.json`
- 提示词: `在 analysis_v2 中配置 industry_reversal_20d 和 industry_reversal_60d 的每日监控。使用 analysis_v2 evaluation/quarterly_reeval.py 的 rolling OOS IC 框架，设置60天滚动窗口，当 OOS IC < 0.01 或 win_rate < 50% 持续2周时触发告警。将告警写入 logs/industry_reversal_monitor.json。`

### B 级 (1 条): 待上游稳定后对接

**B6 Factor Momentum** — 等上游 IC 稳定后对接。已注册 `factor_momentum.py` 模块。

> B6 不在原始 12 条未调研方向中，属于独立任务。

### 已完成但需持续积累 (5 条)

> 以下已跑完 IC 评估，归入上方 P0-P2，但需要 cron 积累数据或后续验证。

| # | 线条 | IC 结果 | 积累目标 | 当前天数 |
|---|------|--------|---------|---------|
| B1 | CGO 处置效应 | IS IC=-0.06 ✅ / OOS 全空 | 更长历史数据 | ~110天 |
| B2 | 龙虎榜 | dt_retail_net IC=+0.133 | cron 到 180 天 | 60 天 |
| B3 | 新闻情绪 | daily_sentiment IC=+0.044 | cron 到 180 天 | 42 天 |
| B4 | ETF Beta | etf_trend_r2 OOS=+0.028 | 跨池验证(csi500/csi1000) | ✅ IS+OOS |
| B5 | 分析师修订 | proxy 7因子全翻→证伪 | 建 consensus_snapshots AKShare 管道 | — |

**B5 补充提示词 (consensus_snapshots 管道)**:
```
在 analysis_v2 中建立 consensus_snapshots 数据管道的每日下载流程。
使用 AKShare 的 stock_analyst_detail_em 接口获取分析师评级数据。
写入 data_cache/market_data/daily/consensus_snapshots/date=YYYY-MM-DD/data.parquet。
参考 analysis_v2/data_download/consensus_snapshot.py 的现有框架。
下载完最近2年数据后重跑 eval_consensus_rev_ic.py。
```

---

## 四-B、已处理的原未调研方向汇总 (12 条)

> 以下全部 12 条已处理完毕。

| # | 原方向 | 完成物 | 归属 |
|---|--------|--------|------|
| B1 | CGO 处置效应 | eval_cgo_disposition.py + 报告 | §1.2 证伪 |
| B2 | 龙虎榜 | eval_dragon_tiger.py + 报告 | §1.1 P0 |
| B3 | 新闻情绪 LLM | eval_news_sentiment.py + 报告 | §1.1 P3 |
| B4 | ETF Beta 两层 | eval_etf_beta.py + 报告 | §1.1 P1 |
| B5 | 分析师修订 proxy | eval_analyst_revision_proxy.py + 报告 | §1.2 证伪 |
| B+3 | Salience 跨池稳定化 | eval_salience_stability.py + CSV | §1.1 P1 |
| — | CB 可转债基础 | eval_cb_factors_ic.py + 报告 | §1.4 过拟合 |
| A1 | 可转债 Alpha 新因子 | eval_cb_alpha.py + 报告 | §4 ✅ |
| A2 | CTA 跨资产期现基差 | eval_cta_basis.py + 报告 | §4 ✅ |
| B+1 | 筹码分布 tick-level | eval_chip_daily_vwap.py (attempted) | ❌ 数据不可行 |
| B+2 | CPV intraday 1-min | eval_cpv_intraday.py + 对比框架 | ❌ 数据不可行 |
| B+4 | 行业反转生产化监控 | monitor_industry_reversal.py | ✅ 监控运行中 |

---

## 五、实盘推荐 (更新版)

| 因子 | 推荐池 | 权重 | OOS IC(20d) | 风险 | 优先级 |
|------|--------|------|-------------|------|--------|
| daily_proxy_cpv | CSI500 | 12% | -0.112 | IC上升非典型 | P0 |
| dt_retail_net | 全A | 3%→5% | +0.133 | 仅60天样本 | P0 验证 |
| industry_reversal_20d | csi1000/csi500/hs300 | 8% | +0.055 | hs300弱 | P0 |
| industry_reversal_60d | csi1000/csi500 | 5% | +0.132 | 反向overfitting | P1 |
| salience_str | csi1000 | 8% | +0.035 | 仅csi1000 | P1 |
| etf_trend_r2 | hs300 | 5% | +0.022 | IS=0.002 | P1 验证 |
| PRP | CSI500+1000 | 5% | +0.031 | sign flip | P2 |
| smart_money | hs300/csi500 | 3% | -0.038 | 负向 | P2 |
| dt_inst_net_agg | 全A | 2% | -0.121 | 仅8天 | P2 观察 |
| daily_sentiment | hs300 | 2% | +0.044 | 42天样本 | P3 |

### 推荐组合 CLEAN_V2

| 组件 | 权重 | 说明 |
|------|------|------|
| 现有 CLEAN 10因子 | 50% | 基准 |
| daily_proxy_cpv | 12% | 最强单因子 |
| industry_reversal (20d+60d) | 10% | 行业层 |
| salience_str | 8% | 行为层 |
| etf_trend_r2 | 5% | 新发现 |
| PRP | 5% | 筹码层 |
| 龙虎榜 dt_retail_net | 3% | 事件层(观察期) |
| smart_money | 5% | 对冲 |
| news_sentiment | 2% | 情绪层(观察期) |

---

## 六、优先行动清单 (更新版)

### 立即 (本周)
1. ~~跑 B1 CGO IC~~ ✅ IS 通过, OOS 无数据
2. ~~跑 B2 龙虎榜 IC~~ ✅ dt_retail_net 信号最强
3. ~~跑 B4 ETF Beta IC~~ ✅ etf_trend_r2 OOS 意外强
4. ~~跑 B5 分析师 proxy IC~~ ✅ 全部符号翻转，证伪

### 短期 (2周)
5. 建 consensus_snapshots AKShare 每日下载管道（B5 提示词）
6. etf_trend_r2 跨池验证（csi500/csi1000）
7. 龙虎榜 cron 累积到180天
8. 将 IC 报告同步到 AV2 的 evaluation/reports/

### 中期 (1-2月)
9. 可转债 alpha 重建（A1 提示词）
10. CPV intraday 1-min 重测（B+2 提示词）
11. Salience STR 跨池稳定化（B+3 提示词）
12. CTA 跨资产期现基差研究（A2 提示词）

---

*基于 29+ 条调研线 / 73 因子变体 / 15 份 IC 评估报告生成。*
*B1-B5 IC 评估: 2026-07-20 完成。*
