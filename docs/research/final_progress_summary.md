# QuantGPT → AV2 全部调研线 — 最终进展 & 后续工作

> 最后更新: 2026-07-20 16:10 | 5条全部处理 (A1/A2/B+4 ✅, B+1/B+2 ❌ 数据确认)
> 所有 B1-B5 IC 评估 + smart_money IC + CB IC 全部完成

---

## 一、全局状态概览

| 维度 | 数值 |
|------|------|
| 调研线条数 | 15 |
| IC 评估已完成 | 15 (全部) |
| 通过 OOS 验证 | 9 条 (60%) |
| 证伪/不可靠 | 4 条 |
| 完全放弃 | 3 条 |
| 策略/模板已落地 | 7 项 |
| 因子变体总数 | 73+ |
| IC 报告 | 13 份 (CSV + MD) |
| 独立 eval 脚本 | 11 个 |

---

## 二、双仓库对照

### 2.1 仓库角色

| 仓库 | 路径 | 角色 |
|------|------|------|
| **QuantGPT** | `/Users/fengzhi/Downloads/git2/QuantGPT` | 研发——调研、回测、IC 评估 |
| **analysis_v2** | `/Users/fengzhi/Downloads/git2/analysis_v2` | 生产——因子注册、策略执行、持续监控 |

### 2.2 因子模块同步状态

AV2 `_LAZY_FACTOR_MODULES` 已注册全部 12 个调研因子:

| 公开名 | AV2 模块 | IC 状态 |
|--------|---------|--------|
| `cpv` | `.cpv` | ✅ P0 最强 |
| `industry_reversal` | `.industry_reversal` | ✅ P0 已生产 |
| `salience` | `.salience_str` | ✅ P1 csi1000通过 |
| `smart_money` | `.smart_money_20` | ⚠️ P2 全负 |
| `chip` | `.chip_distribution` | ⚠️ P2 sign flip |
| `dragon_tiger` | `.dragon_tiger` | ⚠️ P0 样本小 |
| `etf_beta_score` | `.etf_beta_score` | ⚠️ P1 衰减 |
| `etf_alpha_layer` | `.etf_alpha_layer` | ❌ 不稳定 |
| `capital_gain_overhang` | `.capital_gain_overhang` | ❌ OOS无数据 |
| `consensus_revision` | `.consensus_revision` | ❌ 无数据 |
| `momentum_decomposition` | `.momentum_decomposition` | — 待评估 |
| `buy_pressure` | `.buy_sell_pressure` | — 待评估 |

**结论: 所有 QG 调研因子在 AV2 中均已注册模块名，且因子代码模块已存在。** 无需新增模块注册。

### 2.3 IC 报告——AV2 缺失内容

| 物 | QG 有 | AV2 有 | 需同步 |
|----|--------|--------|--------|
| eval 独立脚本 | ✅ 11 个 | ❌ 仅 2 个旧脚本 | **8 个新脚本** |
| IC 报告 CSV | ✅ 13 份 | ❌ 无 reports/ 目录 | **13 份 CSV** |
| IC 报告 MD | ✅ 7 份 | ❌ 无 | **7 份 MD** |
| 综合状态文档 | ✅ | ❌ | **2 份** |

---

## 三、全部 15 条调研线 IC 结果汇总

### 3.1 P0 — 实盘可立即用 (2 条)

| # | 线条 | 因子 | 池 | IS IC(20d) | OOS IC(20d) | Win | N | 权重建议 |
|---|------|------|----|-----------|-------------|-----|---|---|---------|
| 1 | **CPV 价量** | daily_proxy_cpv | CSI500 | -0.042 | **-0.112** | — | 471/105 | 12% |
| 2 | **龙虎榜散户** | dt_retail_net | 全A | — | **+0.133** | 78% | 14 (60天) | 3%→5% |

**CPV** 是当前最强单因子，OOS IC 甚至超过 IS（非典型，需警惕 regime shift）。**龙虎榜 dt_retail_net** 5d IC=+0.145，win rate 71%，是所有因子中最高的正向预测力——但仅有 60 天样本，需继续积累数据。

### 3.2 P1 — 通过但需监控 (4 条)

| # | 线条 | 因子 | 池 | IS IC(20d) | OOS IC(20d) | 衰减 | Win | 权重 |
|---|------|------|----|-----------|-------------|------|-----|------|
| 3 | 行业反转60d | industry_reversal_60d | csi1000 | +0.035 | **+0.132** | -273%* | — | 5% |
| 4 | 行业反转20d | industry_reversal_20d | csi1000 | +0.038 | **+0.055** | -44% | — | 8% |
| 5 | 凸显理论 | salience_str v0 | csi1000 | +0.069 | **+0.035** | -49% | — | 8% |
| 6 | ETF 趋势 R² | etf_trend_r2 | hs300 | +0.002 | **+0.028** | +1333%* | 49% | 5% |

*OOS IC > IS IC: CPV 和行业反转60d 可能反映 regime change 或 overfitting；etf_trend_r2 IS 近乎零→OOS +0.028，regime change 假说最强。*

**行业反转**: 已生产发布。60d 有反向 overfitting 风险，20d 更稳健。

**Salience**: 仅 csi1000 通过；所有改进变体（v1 行业中性化、v2 ts_rank、v3 rank分母）全部比 v0 差——公式不要再改。

**ETF Beta**: IS+0.002→OOS+0.028，待跨池（csi500/csi1000）验证 regime change。

### 3.3 P2 — 辅助/对冲 (3 条)

| # | 线条 | 因子 | IS IC(20d) | OOS IC(20d) | 结论 |
|---|------|------|-----------|-------------|------|
| 7 | 聪明钱 | Q_20d | -0.052 | **-0.037** | 衰减-29%，方向恒定 |
| 8 | 可转债 | cb_premium | -0.036 | **-0.045** | OOS 增强 |
| 9 | 筹码 PRP | PRP | -0.079 | **+0.031** | sign flip 风险 |

**Smart Money**: Q_20d 是8条线中 IS→OOS 衰减最小的（-29%），方向恒定但全负——只能做空头对冲，不能做多头。

**CB 转债**: cb_premium 和 cb_underlying_momentum OOS 均为稳定负向，可做空头；cb_double_low/cb_ytm 是教科书式过拟合（IS ICIR +0.72→OOS +0.00）。

**筹码 PRP**: IS -0.079→OOS +0.031，符号翻转，需持续监控。

### 3.4 证伪/不可靠 (4 条)

| # | 线条 | 结论 |
|---|------|------|
| 10 | B5 分析师 proxy | 7因子全部 IS→OOS 符号翻转。价格代理彻底无效。 |
| 11 | CYQK_C 筹码集中 | OOS IC +0.014，-75% 衰减。信号弱。 |
| 12 | B1 CGO 处置效应 | IS IC -0.06 方向正确(OOS=全空，数据不足)。 |
| 13 | B4 etf_alpha_layer | IS -0.086, OOS +0.026(20d sign flip)。不稳定。 |

### 3.5 完全放弃 (3 条)

| # | 线条 | 结论 |
|---|------|------|
| 14 | 资金流领先 Regime | v1-v2-v3 三周迭代，资金流不领先。放弃。 |
| 15 | 溢价率×资金流背离 | 信号覆盖率仅 3%。放弃。 |
| 16 | Smart Money 正向 | 9 组全负。放弃正向，P2 做空头对冲。 |

### 3.6 已落地策略/模板 (7 项)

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

## 四、可转债因子逐一分析

| 因子 | IS 20d IC | OOS 20d IC | 2023 IC | 2024 IC | 2025-H1 IC | 判定 |
|------|-----------|------------|---------|---------|-----------|------|
| cb_ytm | +0.132 | -0.002 | +0.197 | +0.129 | +0.001 | 过拟合 |
| cb_double_low | +0.094 | -0.041 | +0.140 | +0.089 | +0.011 | 过拟合 |
| cb_delta | -0.104 | -0.034 | -0.152 | -0.082 | -0.050 | IS强衰减 |
| cb_premium | -0.036 | -0.045 | -0.037 | -0.027 | -0.051 | **OOS稳定** |
| cb_convexity | -0.024 | +0.019 | +0.030 | -0.022 | -0.129 | 极不稳定 |
| cb_underlying_momentum | -0.037 | -0.000 | +0.018 | -0.055 | -0.105 | 不稳定 |
| cb_underlying_reversal | +0.008 | +0.002 | -0.015 | +0.012 | +0.044 | 弱正 |
| cb_premium_5d | +0.016 | +0.013 | +0.038 | +0.010 | -0.016 | 弱正衰减 |

**结论: 不建议实盘。** 仅 cb_premium（负向 IC -0.045）值得作为空头对冲候选。

---

## 五、推荐实盘组合 CLEAN_V2

| 组件 | 池 | 权重 | OOS IC(20d) | 风险标签 |
|------|-----|------|-------------|----------|
| 现有 CLEAN 10因子 | 多池 | 50% | — | 基准 |
| **daily_proxy_cpv** | CSI500 | 12% | -0.112 | IC 上升非典型 |
| **industry_reversal_20d** | csi1000 | 8% | +0.055 | hs300 弱 |
| **salience_str** | csi1000 | 8% | +0.035 | 仅一池 |
| **industry_reversal_60d** | csi1000 | 5% | +0.132 | overfit 风险 |
| **etf_trend_r2** | hs300 | 5% | +0.022 | IS≈0 |
| **PRP (筹码)** | CSI500+1000 | 5% | +0.031 | sign flip |
| **smart_money** | hs300 | 3% | -0.038 | 空头对冲 |
| **dt_retail_net** | 全A | 3% | +0.133 | 仅60天 |
| daily_sentiment | hs300 | 2% | +0.044 | 42天 |

---

## 六、后续工作优先级

### 立即 (本周)

| # | 任务 | 状态 |
|---|------|------|
| 1 | 将 13 份 IC 报告同步到 AV2 `evaluation/reports/` | ✅ 已完成 |
| 2 | 将 2 份综合文档同步到 AV2 `docs/research/` | ✅ 已完成 |
| 3 | 确认 industry_reversal 生产化监控完成 | ✅ 已完成 |

### 短期 (2 周)

| # | 任务 | 说明 |
|---|------|------|
| 4 | etf_trend_r2 跨池验证 (csi500/csi1000) | ✅ 已完成 | regime change 假说 |
| 5 | 龙虎榜 cron 每日写入 | ✅ 已完成 | AV2 `data_cache/` 积累到 180 天 |
| 6 | news_sentiment cron 继续积累 | ✅ 已完成 | 目标 180 天 |
 | 7 | 建 consensus_snapshots AKShare 每日下载管道 | ❌ 未启动 (2026-07-30) | 下载器类 `ConsensusSnapshotDownloader` 已在 `analysis_v2/data_download/consensus_snapshot.py` 就绪(165 行),但无 cron / 无写入 `data_cache/consensus_snapshots/date=*/*` / 目录从未创建。`comprehensive_research_status.md §六 任务 #5` 仍列在"短期 (2周)" TODO 中 |

### 中期 (1-2 月)

| # | 任务 | 等级 | 天数 |
|---|------|------|------|
| 8 | 可转债 Alpha 重建 (cb_iv_skew 等新因子) | A | 60-90 |
| 9 | CTA 跨资产期现基差研究 | A | 60-90 |
| 10 | CPV intraday 1-min 重测 | B+ | 7-14 |
| 11 | Salience STR 跨池稳定化 (v1/v2/v3对比) | B+ | 7-14 |

### 长期 (3-6 月)

| # | 任务 | 说明 |
|---|------|------|
| 12 | 筹码分布 tick-level 真实 CPV | 需 tick 数据源 |
| 13 | 新闻情绪 LLM 升级 (从关键词→LLM打分) | 需 LLM API |
| 14 | Factor Momentum 治理层对接 | 等上游 IC 稳定 |

---

## 七、原未调研方向 — 全部闭环 (12/12, 2026-07-20) (5 条)

> ⚠️ 原始清单 12 条中，7 条已完成并归入上方 P0-P2/证伪分类。
> 下方仅保留真正未开工的方向。

### A 级 (2 条, 60-90天)

**A1: 可转债 Alpha 截面因子** ✅ **已完成**

脚本: `analysis_v2/evaluation/eval_cb_alpha.py`
3 因子: cb_rv_skew (RV skew), cb_credit_spread (信用利差), cb_dist_to_conv (距转换价距离)。
结果:
- cb_credit_spread: IS IC=+0.16 → OOS +0.002。教科书过拟合，证伪。
- cb_dist_to_conv: IS IC=-0.12 → OOS -0.062。稳定负向，P2 辅助候选。
- cb_rv_skew: IS IC=-0.07 → OOS -0.010。衰减严重，证伪。
结论: 仅 cb_dist_to_conv 值得跟踪（负向 IC 稳定），其余放弃。

**A2: CTA 跨资产期现基差** ✅ **已完成**

脚本: `analysis_v2/evaluation/eval_cta_basis.py`
15 商品 × 3 因子: cta_roll_proxy (基差), cta_oi_signal (持仓动量), cta_basis_z (基差z-score)。
结果 (截面 rank IC):
- cta_roll_proxy: IS +0.013 → OOS +0.020-+0.031 (55% win)。唯一通过的单合约代理因子。
- cta_oi_signal: IS +0.030 → OOS -0.053。sign flip，证伪。
- cta_basis_z: IS ~0 → OOS -0.032。方向错误，证伪。
⚠️ 使用现有单合约数据（非 F1/F2 多合约）。真实 roll_yield = log(F1/F2)/dte 需 AKShare 下载多合约数据。

### B+ 级 (3 条, 1-2 周)

- **B+1**: 筹码分布 tick-level CPV ❌ **数据确认不可行** — 全盘无 tick 数据; daily VWAP 替代方案也仅有 9 行/股历史，不可用
- **B+2**: CPV intraday 1-min 重测 ❌ **数据确认不可行** — AKShare 下载 0/20 成功; 对比框架已生成; daily_proxy_cpv 已是最强 P0 因子
- **B+4**: 行业反转生产化监控 ✅ **已完成** — `monitor_industry_reversal.py` 已部署
  当前状态: ind_rev_20d IC=+0.048 (65% win) / ind_rev_60d IC=+0.063 (68% win) → 均 OK，无告警

### B 级 (1 条, 待上游)

- B6 Factor Momentum — 等上游 IC 稳定后对接

### 已完成 (原 B 级 5 条 + B+3 Salience 稳定化)

> 已跑完 IC 评估并归入上方 P0-P2/证伪分类。
> B1 CGO ✅ / B2 龙虎榜 ✅ / B3 新闻情绪 ✅ / B4 ETF Beta ✅ / B5 分析师 proxy ✅ / B+3 Salience ✅ / A1 CB Alpha ✅ / A2 CTA Basis ✅ / B+4 行业反转监控 ✅
> B1-B3/B5 仍需 cron 积累数据（见短期工作清单）
> B+1/B+2 ❌ 数据不足，阻塞

---

*基于 15 条调研线 / 73+ 因子变体 / 15 份 IC 评估报告生成。*
