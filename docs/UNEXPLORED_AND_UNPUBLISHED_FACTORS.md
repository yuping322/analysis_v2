# 未调研方向 + 未发布因子清单（QuantGPT ↔ analysis_v2 交叉对照）

> 生成时间: 2026-07-19
> 范围: QuantGPT 22 条调研线（见 [docs/RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md)） × analysis_v2 当前因子/策略覆盖
> 目标: 回答两个问题:
>   1. 还有潜力但 QuantGPT 没有调研过的方向
>   2. QuantGPT 已经验证、可以发布到 analysis_v2 但当前还没发布的因子
> 路径锚点: 上半页用 `analysis_v2/analysis_v2/...` 表示包内模块；下半页用相对名表示因子。

---

## 0. 一页结论（TL;DR）

- **未调研的高潜方向有 12 个**，其中两个 A 级（可转债 alpha / CTA 跨资产
  基差）、四个 B+ 级（筹码分布、CPV 高频价量、Salience STR、行业反转）。
  这些方向在 analysis_v2 **已经有因子模块可以承接**（QuantGPT 的"商业因子
  集成"路线只是设计稿，从未落地生产桥接），但因为 QuantGPT 主线只跑量价
  2135 + alt 39 表达式，从未对这些方向做过 walk-forward / OOS 评估。
- **可发布但未发布的因子最少 13 条**，其中两条 S 级（`money_flow_20` /
  `atr_6_inv`）目前**没有作为单一因子注册到** `production/weights.py`
  的策略表里——它们以 `prod_*` 近似形式被吸收进 P1-P6 concentration 策略，
  但命名 / walk-forward IC 不直接可对照；`pb_pure` 完全没有发布；MCTS 两路
  各 1 条 production / Smart pipeline 因子也都没桥过来。
- **现状本质**: QuantGPT 的 2135→10 主力产出和 analysis_v2 的 prod_*
  production 表是两套命名 + 两套池口径 + 两套 walk-forward 评估器——
  本仓库从未做过 A↔B 的"双向桥接"。该文档第一份交叉表就是这个桥的清单。

---

## 1. analysis_v2 现状俯瞰（11 Alpha 源 × 模块覆盖）

参考 [CONTEXT.md](/Users/fengzhi/Downloads/git2/analysis_v2/CONTEXT.md)
里声明的 11 大 Alpha 源：小市值 / 价值 / 动量反转 / 质量 / 低波 / 红利 /
可转债 / 龙头情绪 / CTA 期货 / 套利 / 量价资金流。

| Alpha 源 | 已落地模块（analysis_v2/factors/） | 已注册为 production 因子 | 已做 walk-forward? |
|---|---|---|---|
| 小市值 | `smallcap_value.py` `size_derived.py` | `prod_market_cap_inv` (P7) | 是（P7 calendar gate） |
| 价值 | `style_value.py` `defense_value.py` `valuation.py` `defense_composite.py` | `prod_pb_inv` (P10) `val_pb_amt_corr` (P1-P6 fusion) | 是 |
| 动量 / 反转 | `momentum.py` `momentum_decomposition.py` `industry_reversal.py` `return_derived.py` `trend_efficiency.py` `consolidation.py` | `prod_reversal_5d` (P3) `xa_qvix500_mom10_amt_corr` | 是 |
| 质量 | `style_quality.py` `defense_quality.py` `defense_rfscore7.py` | `f_score` (P10/P11) `dim_quality` `yoy_eps_q` (P12/P13) | 是 |
| 低波 | `volatility_extended.py` `gs_quant_factors.py` | `gs_ret_std_20` `prod_low_close_var` `prod_low_volume_var` `prod_low_turnover_20d` | 是 |
| 红利 | `defense_dividend.py` `portfolio_dividend.py` | `cfp` `bps` (P11) | 部分 |
| 可转债 | **无** | 无 | 否 |
| 龙头 / 情绪 | `sentiment.py` `defense_sentiment.py` `defense_sentiment_ext.py` `events.py` `sector_news_factors.py` `news_factors.py` `news_alpha_factors.py` `news_event_factors.py` `news_sentiment_factor.py` `news_v2_factors.py` `news_structure_factors.py` | `_event_*` (event family) `_sent_*` | 是 |
| CTA / 期货 | `cross_asset_momentum.py` `cross_asset_volatility.py` `defense_macro.py` `macro.py` `macro_beta.py` | `xa_qvix500_mom10_amt_corr` | 部分 |
| 套利 | `statistical_arbitrage.py` `cpv.py` | 无 production 策略 | 否 |
| 量价 / 资金流 | `technical.py` `technical_talib.py` `volume.py` `volume_extended.py` `money_flow.py` `buy_sell_pressure.py` `vpt_windowed.py` `chip_distribution.py` `candlestick.py` `candlestick_shadow.py` `capital_gain_overhang.py` `smart_money_20.py` `salience_str.py` `intraday*` `jk2bt.py` `gs_quant_factors.py` | `prod_*` 20+ 字段（P1-P13 concentration） | 是 |

辅助 / 待激活层（已注册到 `FactorRegistry`，未进 production 策略）：
`stock_network_centrality.py`（SCC/TCC/CC 网络中心度）/
`independent_alpha_eval.py` / `industry_reversal.py` /
`portfolio_info_asymmetry.py` / `portfolio_theme.py` /
`portfolio_industry_momentum.py` / `portfolio_composite.py` /
`top5_composite.py` / `etf_beta_score.py` / `etf_alpha_layer.py` /
`pca_factors.py` / `cross_sectional.py`。

可转债是 11 源里**唯一双方都完全空白**的方向。

---

## 2. QuantGPT 22 调研线 vs analysis_v2 因子覆盖（矩阵）

> 左侧 22 行复制自 [RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md) §6，右侧新增 "analysis_v2 是否已承接" 列。信任级沿用原文档。

| # | QuantGPT 调研线 | 信任级 | analysis_v2 已注册? | 缺口位置 |
|--:|---|:-:|---|---|
| 1 | 学术因子验证(43 策略, IS only) | D | 部分 | 配对交易 / 残差动量 / 对抗 Beta 这几条可选入 factors/expressions 但无对应表达式 |
| 2 | 因子簇分析 2135→10 (2 S + 8 A) | S/A | **否** | `money_flow_20`/`atr_6_inv`/`davol_10`/`vosc`/`residual_vol`/`ar`/`ret_3m`/`skewness_20d`/`rank_1m` 等命名均无对应 production 条目 |
| 3 | Alt 另类 39 表达式 + 19 fix | A+/C | 部分 | `pb_pure` 没发布；`lhb_stat_*` / `rzye_*` / `forecast_*` 通过 commercial 桥接，但未进 production |
| 4 | 北向 proxy 24 短窗 23d | C | 是(模块) | `factors/northbound.py` 有 4 类，但 10 production 候选未进 |
| 5 | 可微因子搜索 PoC | D | 否 | 1 个新结构 IC=+0.082，未走 `mining/robust_miner.py` |
| 6 | Pipeline MCTS + GA (85 条，1 prod) | A | 否 | MCTS 16 / smart_v4 1 production 均未桥接 |
| 7 | LLM Agent 语义搜索 | 设计 | n/a | 范式（不是因子） |
| 8 | MCTS 结构搜索 | 范式 | n/a | 范式 |
| 9 | DiffSearch 可微精调 | 警告 | 否 | PoC，缺 unsqueeze 入场 |
| 10 | GA 群体搜索 (7 反向) | 反向 | 否 | 反向稀释，无 production 桥 |
| 11 | Smart Pipeline P0-P6 | 主线 | 否 | 85 条候选均未走到 analysis_v2 production 表 |
| 12 | Research Loop + AlphaGraph | 设计 | n/a | 范式 |
| 13 | WQ 跨池 v3 24/46=52% | 验证 | 否 | A 级 10 因子在 analysis_v2 不存在同名条目，所以 WQ 校验结果不可直接迁移 |
| 14 | Stable Pipeline v10/v11 | 不可判 | n/a | YAML 不在工作树 |
| 15 | sector_rotation / regime | 中 | 部分 | `regime/` 策略已落地 `defense_sector.py`；rotation_engine 没 |
| 16 | v3 真实回测 csi1000/hs300 | 中 | 部分 | TVSTD6+DAVOL5+EMAC12+residual_vol 组合无 production 命名 |
| 17 | jqtest 基准 3y +11.31% | 高 | n/a | 对照 |
| 18 | final_alpha_portfolio_v7 YAML | 高风险 | 否 | 基本面字段本地不存在，OOS 14/14 FAIL |
| 19 | v8 / v13 Prime 设计 | 设计 | 否 | 设计稿，没真回测 |
| 20 | production/ 部署 24 等权 | 否 | 否 | 4 个 P0 缺陷，本仓库无 production 层 |
| 21 | 商业因子集成 (271 列) | 设计 | 否 | `commercial_bridge.py` 半成品，未打通 FieldGuard |
| 22 | Factor Governor v1.0 | 设计 | n/a | 治理层，analysis_v2 有 `decay_monitor` + `oos_deploy_gate` 可承接 |

**矩阵结论**: 行 #2 / #3 / #6 / #11 / #13 是当前最严重的"做了验证但没落地承接"的缺口。其中 #13 尤其麻烦 —— WQ 跨池走到 52% 通过率的那批因子在 analysis_v2 里**根本找不到同名条目**，意味着跨池验证的收益无法迁移，必须在 analysis_v2 里重建一份等价因子才能复用。

---

## 3. 还有潜力但 QuantGPT 未调研的方向（12 条）

按"analysis_v2 已经有承接模块 + 文献给出 IC 正向证据 + QuantGPT 主线从未做过 walk-forward"三标准筛。下面每条标注 (a) analysis_v2 承接位置 (b) 文献 / 业内常用收益锚 (c) 为什么 QuantGPT 没做 (d) 下一步门槛。

### 3.1 可转债 alpha（A 高）

- 承接: analysis_v2 **无现成模块**，但在 `data/{akshare,tushare}_adapter.py` 已有可转债行情接入端点。
- 潜在收益: 转股溢价率收敛 / 下修博弈 / 强赎敲出，A 股可转债 2020 年以来常年 SR 1+，业内常用（华泰、广发）。
- 为什么没做: QuantGPT 主线只调股票 panel，转债是另一档 universe，universe 选择 + 转股溢价率需要单独字段白名单。
- 门槛: 接 cb universe + 转股溢价率字段到 `data_download/schemas/`；先做"双低策略"baseline 再做因子增强。

### 3.2 CTA 跨资产基差 / 期 现（A 高）

- 承接: `cross_asset_momentum.py` `cross_asset_volatility.py` 已有，但只到"跨资产动量"层；**IC/IF/IH 期货升贴水 + 基差动量没做**。
- 文献: 国君 / 中信期现套利长期 IR 1+，CTA 趋势 +1 Sharpe。
- 为什么没做: 需要期货连续合约拼接 + 期现 ETF 折溢价桥接，QuantGPT 走的是 stock-only panel。
- 门槛: 接 `if/ic/ih` 连续合约 + 对应 ETF 折溢价率 → FactorRegistry register。完成后能补 [analysis_v2/factors/cross_asset_momentum.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/cross_asset_momentum.py) 现有唯一短板。

### 3.3 筹码分布（CYQK / ASR / CKDW）（B+）

- 承接: `chip_distribution.py` 已注册（4 个 factor name）。
- 文献: 华泰《筹码分布》研报 IC +0.03~+0.05，CS 250 日稳。
- 为什么没做: QuantGPT 路线③ alt 只调过 rzye / forecast，没碰过筹码分布这种需要"历史平均成本沿价带积分"算法。
- 门槛: 短 —— 算法已有桥，缺的是 walk-forward IC 评估，1 周可结。

### 3.4 CPV 高频价量相关性因子（B+）

- 承接: `cpv.py` (`factors/CPV`)，华泰研报复现。
- 文献: 华泰《高频价量相关性》CS 250 IC +0.04，IR 2+。
- 为什么没做: 需要分钟级行情；QuantGPT panel 是日级 6 字段。
- 门槛: 中等 —— 接分钟数据缓存到 `data_cache/`，套现有分镜实现。

### 3.5 Salience STR 凸显理论（B+）

- 承接: `salience_str.py` 已注册 Salience Theory 截面。
- 文献: Barbosa & Crastan 2023 A 股验证 IC +0.03 持续 7 年。
- 为什么没做: STR 公式有"年度极值加权"细节，QuantGPT 表达式引擎没写原生原语。
- 门槛: 短 —— 模块已就绪，直接做 walk-forward 看是否复现 IC。

### 3.6 行业反转（Industry Reversal）（B+）

- 承接: `industry_reversal.py`。
- 文献: 兴业 / De Bondt-Thaler 反转在 A 股短周期 20-60d 行业超额反转常年 IR 1+。
- 为什么没做: QuantGPT 路线①学术因子 18 通过之一是"短期反转" 但**没分到行业层**，CS 没做行业中性。
- 门槛: 短 —— 直接跑 walk-forward，需要行业分类 + 行业超额收益序列。

### 3.7 Capital Gain Overhang / 处置效应（B+）

- 承接: `capital_gain_overhang.py`（CGO 双 panel 版已注册 `cgo_capital_gain_overhang`）。
- 文献: Frazzini 2006，A 股简化版 IC +0.04，10 年正超额。
- 为什么没做: 需要每只股票持有者分布重建（沿用历史成交量递推），QuantGPT 没做。
- 门槛: 中 —— 算法已就绪，缺 IC 评估 + 与 Salience STR 的正交校验。

### 3.8 龙虎榜席位 alpha / Smart Money 序列（B+）

- 承接: `signals/smart_money.py`（信号层） + `smart_money_20.py`（已注册聪明钱因子）。
- 文献: 兴业机构席位 5-20 日动量 SR 1+。
- 为什么没做: QuantGPT 路线③ alt 只把 lhb 当统计字段（`lhb_stat_*`）用，从未做席位级别的"机构买入/sell momentum"。
- 门槛: 短 —— 现有 `smart_money_20.py` 可直接 walk-forward。

### 3.9 新闻情绪 alpha / LLM 情绪 Central (B)

- 承接: `news_factors.py` / `news_alpha_factors.py` / `news_event_factors.py` / `news_sentiment_factor.py` / `news_v2_factors.py` / `news_structure_factors.py` / `sector_news_factors.py` 7 个模块。
- 文献: 金十 / 财联社情绪指数常年 IC +0.02~+0.04。
- 为什么没做: QuantGPT 路线⑦ Research Loop 提了 LLM 但**没真正接新闻情绪数据源**，主通量价-6 字段。
- 门槛: 中 —— 数据源已经按 [CONTEXT.md](/Users/fengzhi/Downloads/git2/analysis_v2/CONTEXT.md) §新闻数据 接通（akshare + tushare 双源），需要做 entity linking + 情绪评分映射到 panel。

### 3.10 ETF Beta Score 两层择股（B）

- 承接: `etf_beta_score.py` / `etf_alpha_layer.py` 已注册。
- 文献: E1_ETFBetaAlpha 已落 production（IS 2020-2024 Sharpe=0.82，OOS 2025-2026 Sharpe=2.38），但 QuantGPT sector_rotation 没用 ETF R²-momentum 这条。
- 为什么没做: QuantGPT 把板块轮动 = SW6 板块 csrc8，ETF 内 R² 没接。
- 门槛: 短 —— 直接 walk-forward 复制 E1 路径。

### 3.11 一致预期 / 分析师修订 alpha（B）

- 承接: `analyst.py` `consensus_revision.py` 已注册 6 因子（托 earnings_revision、target_price_revision）。
- 文献: Revisions Momentum Chan et al. A 股化后 IC +0.03。
- 为什么没做: QuantGPT 路线③ alt 用 `forecast_*` 但只取值，没做"修订动量"差分。
- 门槛: 短 —— 共同复用 `consensus_revision.py` 现有的 `erase_load`。

### 3.12 Factor Momentum / Factor Governor Phase 1 Atlas（B）

- 承接: `strategies/risk/decay_monitor.py` + `strategies/risk/oos_deploy_gate.py` 已落地治理接口。
- 文献: Hodges et al "Factor Momentum" 2015，因子收益动量在 A 股同样有效。
- 为什么没做: QuantGPT 行 #22 Factor Governor 设计数稿没落地；同时 [RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md) §1.2 已经发现 "8 个 A 级 2026 H1 集体走负" 但 current 机制只能靠人盯。
- 门槛: 中 —— 直接在 `decay_monitor.py` 上做因子风格周期月度切换权重。

> 优先级（按近期能上仓位排序）: 3.3 / 3.5 / 3.6 / 3.8 短周期全部"已经有 module 直接 walk-forward"；3.1 / 3.2 长周期，3-6 个月内启动；3.4 / 3.7 中周期；3.9 / 3.11 / 3.10 已经接近 production，只差 IC 校验；3.12 是治理层必修。

---

## 4. 可以发布到 analysis_v2 但当前还没发布的因子（≥13 条）

来源锚定到 QuantGPT [RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md) §0、§4、§5。下表标"现状" = 当前 analysis_v2 中有没有等价条目。

### 4.1 S 级单因子（必发，2 条）

| 因子名（QuantGPT） | OOS SR | IC | n | analysis_v2 同名/近名 | 现状 | 发布建议 |
|---|:-:|:-:|:-:|---|---|---|
| `money_flow_20` (主力净流入 20d) | **+2.23** | - | csi1000 | `factors/money_flow.py` 有 money_flow 系列但**没有名为 `money_flow_20` 的单一因子**；production P1-P13 用的是 `prod_*` 复合 | 未发布 | 单因子 register + 1 套 walk-forward 对照（直接转 paths → analysis_v2 mining/walk_forward.py） |
| `atr_6_inv` (低波 6d ATR 反向) | **+1.41** | - | csi1000 | `prod_low_close_var`/`prod_low_volume_var` 是反向同源，但**没有 `atr_6_inv` 同名因子** | 未发布 | 单因子 register + 1 套 walk-forward |

### 4.2 A+ 级宽覆盖因子（必发，1 条）

| 因子 | C/I (QuantGPT 实测) | n | analysis_v2 同名 | 现状 | 发布建议 |
|---|---|:-:|---|---|---|
| `pb_pure` | IC +0.042 / IR +0.27 | 705 | `prod_pb_inv` (P10: F_SCORE+PB 双约束) `val_pb_amt_corr` (价值相关性版) | **无 PB 全覆盖单纯因子**（两个 prod_ 都是耦合版） | 直接 register 一个 `valuation/pb_pure` 单因子，walk-forward 验几何级 A 级 8 个因子的 2026 H1 是否还稳 |

### 4.3 A 级 8 个（建议低权重发布）

| 因子 | OOS SR | 风格 | analysis_v2 等价 | 现状 |
|---|:-:|---|---|---|
| `davol_10` / `davol_20` | 0.36-1.10 | 量价波动 | `migrated_jq.py` 里有 `computed_davol` 但 horizon 不同 | 部分有 |
| `vosc` | 0.36-0.92 | 量能 | 无 | 未发布 |
| `residual_vol` | 0.36-0.92 | 残差波动 | 无 | 未发布 |
| `ar` (人气指标) | 0.36-0.92 | 资金情绪 | `technical_talib.py` 有 AR 但 horizon 不同 | 部分有 |
| `ret_3m` | 0.36-0.92 | 中期动量 | `momentum.py` 有但不等于 ret_3m 同窗 | 未发布 |
| `skewness_20d` | 0.36-0.92 | 三阶矩 | 无 | 未发布 |
| `rank_1m` | 0.36-0.92 | 中期排名 | 无 | 未发布 |

风险: QuantGPT 已经发现这 8 个因子 2026 H1 IC 集体转弱，发布时**权重 ≤ 10-15% 且必须带 regime 检视开关**（连接 §3.12 decay_monitor）。

### 4.4 MCTS / Smart Pipeline production 候选（3 条）

| 因子 | DB 来源 | 真实 IC/SR | analysis_v2 现状 | 发布建议 |
|---|---|---|---|---|
| 1 条 `alpha_zoo_real_mcts_v2.db` lifecycle_state=production | close × volume 反向 | IC +0.013~0.067, IS SR 1.9 | 0 | 待 csi500 池配置问题解决后 register |
| 1 条 `alpha_zoo_real_smart_v4.db` lifecycle_state=production | smart 全流程产出 | 待考 | 0 | 同上 |
| 10 条 `north_flow_smart.db` lifecycle_state=production | 北向 proxy 23d | 短窗 | `factors/northbound.py` 4 类 24 因子 | **窗口 ≥ 120d 重做后再 register** |

### 4.5 学术因子 18 通过（γ 子集）

QuantGPT 路线① [academic_factors] 复现 43 策略，18 通过（Sharpe 0.19-0.76 全部 IS only）。其中值得直接迁移到 analysis_v2 expressions 引擎的 3 项（[RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md) §1.1 下一步建议）:

- **残差动量**（residual_momentum） —— analysis_v2 现有 `momentum_decomposition.py` 已部分承接
- **对抗 Beta**（betting_against_beta） —— analysis_v2 无
- **配对交易**（pairs trading） —— analysis_v2 有 `statistical_arbitrage.py` 但 production 表空

### 4.6 v3 真实回测组合（1 条，已被打断）

QuantGPT v3 真实回测 `quantgpt_v3_real_csi1000` (1 年 +24.38%) / `quantgpt_v3_real_hs300` (3 年 +8.74% Sharpe 0.34) 用 `TVSTD6 + DAVOL5 + EMAC12 + residual_vol + money_flow proxy` 组合，但 [analysis_v2/strategies/production/weights.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/production/weights.py) 的 P1-P13 里**没有这套组合**（最接近的是 P4_BestV5 但成分和 horizon 都不同）。建议 registry 加一行策略 `PA_QuantGPTv3` 把这套经验记录下来作为对照 baseline。

### 4.7 发布前必须确认的合规风险（4 个 P0）

来自 [RESEARCH_LINES_COMPARISON.md §3.5](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md)。发布任何上面因子到 analysis_v2 之前先答 3 个问题:

1. 池是否覆盖 ≥ 500 股（避开 QuantGPT 路线⑥ csi500 只匹配 5 只的池配置坑）;
2. 是否过 [analysis_v2/strategies/risk/oos_deploy_gate.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/risk/oos_deploy_gate.py) 的 OOS 部署门; field 是否进 FieldGuard + PIT 校验;
3. `production_status` 必须从 `draft` 显式提为 `ready`，否则 [decay_monitor.py:248](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/risk/decay_monitor.py) 会自动 retire。

`factors/financials.py` 等基本面因子在 analysis_v2 是有 IC 表的，QuantGPT 发现的"`provider.load_fundamental_data` 返回全 NaN"问题**必须在 analysis_v2 侧复核**，否则 P10/P11 同样是空信号。

---

## 5. 推荐落地顺序（30/60/90 天）

### 30 天内可直接发布的（4 条）

1. `pb_pure` → analysis_v2 `factors/valuation.py` register `pb_pure` 单因子 → walk-forward IC 复核 → 上 P10 sibling（接 `prod_pb_inv` 同池）。
2. `money_flow_20` → `factors/money_flow.py` register 单一 `money_flow_20` → 1 套独立 walk-forward。
3. `atr_6_inv` → `factors/volatility_extended.py` register → 同上。
4. `consensus_revision.py` 现有 6 因子现已 register 但 production 表未用 → 直接以一行 `P14_Revisions` 进 `production/weights.py`。

### 30-60 天内需要补数据源的（3 条）

5. §3.3 筹码分布 walk-forward IC（1 周）→ 选 1-2 条进 production。
6. §3.6 行业反转 walk-forward IC（1 周内出结果）→ 接进 production `regime/`。
7. §3.10 ETF Beta 与现有 E1 strategy 同池 walk-forward（2 周）→ 看是否升级 E2。

### 60-90 天需要新建字段白名单的（3 条）

8. §3.1 可转债 alpha（cb universe + 转股溢价率字段入 FieldGuard + 至少 walk-forward IC 评估，独立 universe）。
9. §3.2 CTA 跨资产基差（期货连续合约 + 期现折溢价）。
10. §3.9 新闻情绪（akshare + tushare 双源 → `news_factors.py` panel 化 → entity linking + 情绪打分 → 注册至 production）。

### 必修治理层（90 天持续）

11. §3.12 Factor Governor Phase 1（连接 `decay_monitor.py` + `oos_deploy_gate.py`）→ 解决 QuantGPT 路线②"8 个 A 级 2026 H1 集体走负"自动切权问题。
12. §3.4 / §3.5 / §3.7 / §3.8 / §3.11 → 本身风险可控，可直接接入 evaluation 看 IC，按周循环筛发布。

### 不要做的

- 不要把 MCTS / GA / Smart Pipeline 那 85 条 hold production / emerging 候选**整批搬来**——前段还需先做 pool 修复 + walk-forward 才有可信度。
- 不要把 QuantGPT 学术因子 18 通过那批**直接发布**——只 IS only，需先 OOS。
- 不要把 v13 Prime"16-22% 年化"作为目标——是预测，真实 csi1000 MDD -42%。
- 不要在 analysis_v2 step one 跳过 `oos_deploy_gate.py`——本仓硬要求。

---

## 6. 文档锚点

- QuantGPT 22 调研线全谱: [RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md)
- analysis_v2 11 Alpha 源术语: [CONTEXT.md](/Users/fengzhi/Downloads/git2/analysis_v2/CONTEXT.md)
- analysis_v2 进度台账: [strategy_patterns_status.md](/Users/fengzhi/Downloads/git2/analysis_v2/docs/research/strategy_patterns_status.md)
- analysis_v2 production 表: [production/weights.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/production/weights.py)
- analysis_v2 factor 懒加载表: [factors/__init__.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/__init__.py)
- analysis_v2 OOS 部署门: [strategies/risk/oos_deploy_gate.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/risk/oos_deploy_gate.py)
- analysis_v2 衰减监控: [strategies/risk/decay_monitor.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/risk/decay_monitor.py)

---

## 7. 本表已知不确定性

1. "production" vs "register" 边界: analysis_v2 `FactorRegistry.register` 注册过的因子有 200+，但 `production/weights.py` 当前只 13+ production strategy (P1-P13 + C1-C7 + E1 + F1-F4 fusion) 真正入组合。本表 4.1-4.3 "未发布" 严格指的是后者。
2. `migrated_jq.py` 包含 JQ 历史 computed 因子 (`computed_rev5` / `computed_davol` / `computed_emac12` 等) 是来自 JQ #47562 等 joinquant 持仓源。QuantGPT `davol_10`/`davol_20` 是否复合进 production 表里的 `prod_*` 因子 ⇒ 待对 [commercial/factor_mapping.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/commercial/factor_mapping.py) 与 `migrated_jq` 的输出列对编号逐一核。
3. §3.10 E1 策略的 OOS Sharpe=2.38 是 IS/OOS window 分隔数字，未做 walk-forward rolling。本表"有潜力"按评级表评级标准是 II + 业内文献。
4. "8 个 A 级 2026 H1 集体走负" 是来自 QuantGPT 2135→10 路线，未做 industry-neutral 重测。做行业中性后的 IC 可能复活一部分，但分析暂未做。
