# 情绪因子调研报告（gap audit）

> **创建**: 2026-07-29
> **目的**: 盘清 `analysis_v2` 现有的情绪因子实现，列出业内常见的情绪因子全图，得出"系统未覆盖"清单（不落地任何代码）
> **范围**: factors/、signals/、timing_engine/、scoring/、ml/、data/news/，以及事件表与适配器层
> **方法**: `rg` / `grep` + `analysis-v2 factor list --json` 实测（库内 2821 因子，按 category 聚合）

---

## 一、"情绪因子"语义对齐（含集中度 / 主题 / AI-Gen 情绪族）

本报告把以下 8 类统称"情绪因子"（与价格/量价/基本面/成长并列）：

1. **市场层情绪周期**（GISI / FED / 拥挤度 / 新高新低 / 破净等）
2. **涨停 / 打板 / 连板 / 封板质量**（短期情绪溢价）
3. **资金流 / 主力动向 / 聪明钱**（北向、龙虎榜机构、大宗、融资融券、大单）
4. **行为金融 / 处置 / 微观结构**（CGO、STR、买压、量价相关、SmartMoney）
5. **投资者关注度 / 个股热度**（新闻量、搜索、股东户数、评论快照、热榜）
6. **舆情 / 新闻 / 公告事件**（NLP 情感、LLM 情感、政策、监管、重组）
7. **分析师预期 / 评级 / 目标价**（一致预期、EPS 修订、评级变动、覆盖度）
8. **集中度 / 筹码 / 主题共振 / AI-Gen 情绪**（持股集中度、HHI、筹码、主题突破、AI 情绪/资金/状态分类）

衍生品情绪（期权 PCR / QVIX / 期货基差）作为第 9 类补充考察。

---

## 二、当前系统已覆盖（28 类 / 直接 sentiment-tagged 约 282 因子 / 全库 2821 因子）

### 1. 市场层情绪指数（`factors/sentiment.py` + `signals/sentiment.py`，共 9 个）

`crowding_ratio / gisi / fed_model / graham_index / below_net_ratio / new_high_ratio / premium_timing / seal_quality / dragon_tiger_sentiment`

### 2. 个股情绪类技术指标（`factors/sentiment.py`，13 个）

`ar / arbr / br / average_turnover_20d/60d/120d / turnover_volatility / psy / vr / wvad / mawvad / vdiff / vdea / vmacd` + `analyst_consensus_strength / analyst_coverage_count / analyst_eps_dispersion / analyst_eps_growth / ...`

### 3. 情绪扩展族（`factors/defense_sentiment.py` + `defense_sentiment_ext.py`，16 个）

- `defense_vol_abnormality / vol_deviation / amount_abnormality / amount_trend / turnover_change`
- `defense_streak_up_{3,5,10} / streak_down_{3,5,10}`（连续涨跌天数）
- `defense_turnover / turnover_ma5 / turnover_ma20 / turnover_price_corr / amihud / amihud_ma20`
- `sent_vol_ratio / sent_adv_ratio / sent_adv_ma5 / sent_limit_proximity / sent_composite`

### 4. 资金流因子（`factors/defense_fund_flow.py`，10 个）

`flow_super / flow_large / flow_small / flow_net / flow_net_pct / flow_net_mom_5 / flow_retail_dominance / flow_super_ratio / flow_composite`

### 5. 涨停 / 打板 / 连板事件（`factors/defense_event.py`，23 个）

- `limit_up_flag / limit_down_flag / limit_up_times / limit_down_times / limit_up_20d_count / limit_down_20d_count / dt_net_amount_rank / mt_balance_chg_1d / mt_buy_ratio / mt_net_buy_ratio`
- `block_premium_rate / block_amount / block_volume / block_count / block_volume_ratio / block_signal`
- `dt_buy_amount / dt_sell_amount / dt_net_amount / dt_appearances / dt_buy_sell_ratio / dt_strength / dt_appearances_20d`
- 涨停短线信号：`signals/first_board_low_open.py` / `second_board.py` / `fake_weak_high_open.py` / `w_pattern.py` / `dragon_tiger_timing.py`

### 6. 龙虎榜截面因子（`factors/dragon_tiger.py`，5 个）

`dt_inst_net / dt_inst_net_agg / dt_retail_net / dt_follow_inst / dt_inst_concentration`
`signals/smart_money.py` 上层信号：`DragonTigerSignal / BlockDealSignal / MarginBalanceSignal / NorthFlowStockSignal / InstitutionalHoldingSignal / InsiderTradeSignal / DragonTigerAlphaSignal`

### 7. 北向资金（`factors/northbound.py`，4 个）

`north_net_inflow / north_flow_ratio / north_momentum / north_stock_flow`

### 8. 分析师预期（`factors/analyst.py` + `consensus_revision.py` + `news_factors.py` + `news_v2_factors.py` + `news_structure_factors.py`，~25 个）

- `analyst_eps_growth / analyst_consensus_strength / analyst_eps_dispersion / analyst_coverage_count`
- `consensus_eps_revision_5d / consensus_eps_revision_20d / consensus_coverage_change_20d / consensus_dispersion_change_20d`
- `analyst_rating_score / analyst_rating_change / analyst_attention`
- `analyst_target_upside / analyst_target_dispersion / analyst_target_revision`

### 9. 行为金融 / 微观结构（`factors/capital_gain_overhang.py` + `salience_str.py` + `money_flow.py` + `cpv.py` + `buy_sell_pressure.py` + `smart_money_20.py`，~16 个）

- `capital_gain_overhang / str_salience / cgo_capital_gain_overhang / cgo_120 / cgo_250 / cgo_twap`
- `salience_str / salience_str_5d / salience_str_20d`
- `cmf_20 / force_index / force_index_ma / vwma_20 / price_vwma_ratio / obv_slope`
- `pv_corr_5d / pv_corr_10d / pv_corr_ret_20d / pv_corr_trend / cpv_composite`
- `buy_pressure_5d / buy_pressure_20d / apb_indicator`
- `smart_money_q / smart_money_5d / smart_money_20d / smart_money_60d`

### 10. 股东事件（`factors/events.py`，8 个）

`shareholder_count_change / dividend_yield_trailing / pledge_risk_score / restricted_unlock_impact / performance_surprise / repurchase_intensity / audit_opinion_score / sue`

### 11. 投资者关注度（`factors/investor_attention.py` + `news_factors.py`，3 个）

- `institution_participation_degree / stock_attention_index`（基于 `stock_comment_snapshot`，静态广播）
- `news_heat_rank`（基于 `stock_hot_rank`）

### 12. 新闻舆情因子矩阵（约 100 个，6 个文件）

- `factors/news_factors.py`（22 个）：`news_sentiment_trend / news_volume / news_burst_intensity / news_heat_rank / analyst_rating_* / insider_* / contract_amount_impact / announcement_count / qa_sentiment / policy_exposure / concept_heat / concept_sentiment`
- `factors/news_v2_factors.py`（57 个）：9 类事件 `evt_*`（earnings / restructuring / dividend / contract / rating / insider / regulatory / policy / capital_raising）+ `evt_negative_composite` + 公告 3 类（pos_trend / neg_burst / good_bad_ratio）+ 5 类情感动态（dispersion / consensus / acceleration / reversal_5d / extreme）+ 4 类量价情感（vol_decay / vol_accel / src_cnt_trend / skew_proxy）+ 5 类情感-价量背离（np_sent_divergence / np_vol_mismatch / np_heat_mismatch / np_good_priced / np_bad_priced）+ 5 类事件复合（evt_drift_5d / evt_drift_20d / evt_decay / trail_evt_30d / trail_evt_60d）+ `mcomposite_score`
- `factors/news_alpha_factors.py`（27 个）：`news_sentiment_dispersion / news_sentiment_consensus / news_sentiment_acceleration_10d / news_sentiment_reversal_5d / news_sentiment_extreme / news_volume_decay / news_volume_acceleration / news_source_count_trend / news_sentiment_skew / news_price_sent_divergence / news_price_vol_mismatch / news_price_heat_mismatch / news_analyst_up_lag / news_good_news_priced / news_bad_news_priced / event_drift_5d / event_drift_20d / event_decay_factor / trailing_event_composite_30d / trailing_event_composite_60d / event_freshness_50d / multi_event_signal_density / multi_event_composite / news_breakout_signal / news_opportunity_score / news_risk_score / news_quality_score`
- `factors/news_event_factors.py`（13 个）：`news_alert_count / news_positive_strength / news_negative_strength / news_sentiment_volatility_extreme / news_volume_anomaly / news_source_diversity / news_consensus_break / news_regulatory_warning / news_positive_ratio_trend / news_volume_momentum / news_sentiment_reversal / news_composite_attention / news_sentiment_decay_accel`
- `factors/news_structure_factors.py`（16 个）：`policy_industry_beneficiary / policy_industry_momentum / policy_industry_first_mention / policy_ind_breadth_momentum / concept_heat_trend / concept_sentiment_trend / analyst_target_* / announcement_* / industry_event_density / industry_leading_signal / industry_heat_rank_change / industry_concept_cross / industry_positive_heat`
- `factors/sector_news_factors.py`（8 个）：`industry_sentiment_mean / industry_news_coverage / industry_news_breadth / industry_news_momentum / industry_composite_score / concept_heat / concept_sentiment / industry_rank`
- `factors/news_sentiment_factor.py`：`news_sentiment_score / news_sentiment_raw`

### 13. LLM 情感因子（`factors/llm_factors.py` + `signals/llm_signals.py`，5+4 个）

`llm_qa_sentiment / llm_qa_evasion / llm_announcement_impact / llm_forecast_impact / llm_news_sentiment_v2`
信号：`LLMAnnouncementAlert / LLMQAEvasionAlert / LLMForecastBeatSignal / LLMNewsSentimentBreakSignal`

### 14. 板块 / 行业情绪（`factors/portfolio_theme.py` + `portfolio_industry_momentum.py` + `defense_sector.py`，~15 个）

行业 20 日收益分位、概念板块 rank、`limit_up_ratio`（行业内涨停家数比）、`industry_rotation_score`
板块动量/广度：`ind_breadth_20/60 / ind_momentum_5/20 / ind_adjusted_mom_5/20/60`

### 15. 期权隐含波动率（`factors/cb_factors.py` + 数据源）

- 数据源：`akshare` 暴露 `index_option_{50etf|300etf|500etf|1000index|cyb}_qvix`（即 QVIX 系列）
- 因子：`cb_implied_vol_skew`（转债 IV skew）

### 16. ETF 情绪（`factors/etf_timing/sentiment/` + etf_timing 整体）

- `compute_dragon_tiger_activity`（龙虎活跃度 5d/60d）
- `compute_limit_up_ratio`（涨停占比）
- `etf_dt_activity_5_60 / etf_ah_premium_z_60d / etf_volume_premium / etf_dispersion_20d`
- `etf_div_yield_premium / etf_adx_trend / etf_donchian_breakout`

### 17. 情绪周期状态机（`signals/` + `timing_engine/`）

- `signals/regime.py::SentimentCycleRegimeSignal`（5 状态：ice / cold / neutral / hot / overheat）
- `timing_engine/limit_regime.py::LimitRegimeDetector`（涨停家数驱动的情绪周期）
- `timing_engine/sentiment_gate.py::SentimentGate`（情绪开关）
- `timing_engine/market_drawback.py::MarketDrawbackDetector`（5 信号情绪退潮）
- `signals/sentiment_cycle_pipeline.py::SentimentCyclePipeline`（封板质量 + 溢价择时合成）
- `signals/sentiment_cycle_akshare.py` / `sentiment_cycle_tushare.py`（双源 `SealQualityReal / PremiumTimingReal`）
- `signals/regime_composite.py`：`CompositeRegimeSignal / GMMRegimeClassifier / QuantileRegimeClassifier`
- `signals/market_event_density.py::MarketEventDensitySignal`

### 18. 短线 / 打板信号（`signals/`）

`FirstBoardLowOpenSignal / SecondBoardSignal / FakeWeakHighOpenSignal / WPatternSignal / DragonTigerTimingSignal`
`IntradayOpeningGapSignal / IntradayBreakoutSignal / IntradayVolumeSpikeSignal / IntradayTimePatternSignal`
`IntradayVWAPSignal / IntradayMomentumSignal / VolumeProfileSignal / IntradayMTFSignal / IntradayPullbackSignal / IntradayAmihudLiquiditySignal`

### 19. 新闻 / 公告信号（`signals/news_signals.py` + `realtime_news_signals.py`，~16 个）

- 突发类：`NewsBurstSignal / NewsDroughtSignal / SentimentSurgeSignal / SentimentCrashSignal / SentimentReversalSignal / HotStockEntrySignal / HotStockExitSignal`
- 分析师：`AnalystUpgradeSignal / AnalystDowngradeSignal / AnalystCoverInitSignal`
- 内部人：`InsiderClusterBuySignal / InsiderLargeSellSignal`
- 事件：`MajorContractSignal / PerformanceWarningSignal / AnnouncementBurstSignal / PolicyBenefitSignal / PolicyRiskSignal`
- 实时：`NewsFlashRateSignal / SourceAnomalySignal / NewsConsensusSignal / RealtimeHotRankSignal / StockNewsBurstSignal / MarketNewsIntensitySignal / NewsFlashSentimentSignal`

### 20. 拥挤度（系统层，`scoring/crowding/`）

`weight_concentration / style_exposure_concentration / correlation_inflation / volatility_expansion / liquidity_crowding` + 告警引擎 `CrowdingAlertEngine` + 小盘 `SmallCapCrowdingReport` + 仪表盘

### 21. 筹码分布 / 持股集中度族（`factors/chip_distribution.py` + `shareholder_structure.py` + `defense_sector.py`）

- `chip_asr / chip_cyqk_c / chip_ckdw / chip_prp`（活跃筹码 / 获利比例 / 成本重心 / 价格相对位置）
- `chip_cost_depth / chip_vwap_gap_20d / chip_vwap_gap_60d / chip_turnover_z`（VWAP 成本深度 / 量价偏离 / 换手率 Z）
- `top3_shareholder_concentration / shareholder_herfindahl / shareholder_avg_holding_ratio / institution_ownership_ratio / institution_holder_count`（前 3 / HHI / 户均 / 机构占比 / 机构家数）
- `sector_hhi_20 / sector_hhi_60`（行业集中度 HHI）

### 22. 市场宽度（`signals/market_breadth.py` + `factors/market_breadth.py`）

`AdvanceDeclineSignal / McClellanOscSignal / StocksAboveMASignal / NewHighLowRatioSignal / MarketBreadthThrust / TRINSignal / IndustryNewHighLowSignal`
`AdvDeclRatio / AdvDeclLine / Trin / McClellanOscillator / McClellanSummation / ZtCountFullA`

### 23. 主题共振族（`factors/synergy_factor.py`，4 个）

- `theme_resonance_5d / theme_resonance_20d`（主题篮子内触发突破信号的比例）
- `theme_coherence`（主题内动量一致性）
- `theme_leader_score`（主题内龙头相对强度）

### 24. AI-Gen 情绪 / 资金流 / 状态族（`factors/ai_gen_factors.py` + `champion_factors.py`，28+10 个）

- `ai_earn_continuation / ai_earn_surprise / ai_earn_undertraded / ai_earn_grade_id`（业绩类，含情绪极性）
- `ai_flow_crowding_risk / ai_flow_fragility_risk / ai_flow_quality / ai_flow_regime_id / ai_flow_source_quality / ai_flow_stability / ai_flow_structure_health`（资金流 7 项）
- `ai_foren_fragility / ai_foren_pledge_risk / ai_foren_receivables_risk / ai_foren_goodwill_risk / ai_foren_ocf_risk / ai_foren_fq / ai_foren_gv / ai_foren_band_id`（财务脆弱性 8 项）
- `ai_reg_state_id / ai_reg_state_confidence / ai_reg_riskoff_prob / ai_reg_earnings_prob / ai_reg_liquidity_prob / ai_reg_policy_prob / ai_reg_shock_prob`（市场状态 7 项）
- `ai_val_confidence / ai_val_upside_pct`（估值 2 项）
- `champion_gen_1..10`（GA 挖掘冠军因子，10 项中含情绪/资金流/价量类）

### 25. 信号聚合族（`factors/signal_factors.py` + `signals/*signal*`，25+ 个）

- `signal_adx_trend / signal_aroon / signal_bias_extreme / signal_boll_break / signal_breakout / signal_cci_ob_os` 等 25 个信号类因子
- `signals/quant_lab/` 量化实验室信号
- `signals/composite.py` 复合信号

---

## 三、系统未覆盖（gap）按优先级分级

### P0 — 数据已可用 / 已有元数据，缺因子化封装

| # | 因子 | 数据源 | 现状 |
|---|---|---|---|
| G1 | **ETF 份额变动 / 申赎流** | `etf_basic`（akshare/tushare） | `factors/etf_timing/sentiment/` 有龙虎/涨停派生，未见份额变化因子 |
| G2 | **融资融券余额变动率 / 余额 / 占比 / 标的扩容** | `margin` (mt_balance) | 仅 `mt_balance_chg_1d`，缺 5d/20d 变动率、余额、自由流通占比 |
| G3 | **McClellan Oscillator 全套** | 全市场涨跌家数 | 仅 `McClellanOscillator / McClellanSummation`，缺 EMA-19%/EMA-39% 完整 McClellan + 累计 |
| G4 | **北向资金细颗粒**（持股比例 / 增减持 / 持续天数 / 重仓变化） | `hk_hold`（tushare） | 仅 4 个净额/动量因子，未做持仓占比 |
| G5 | **AH 溢价因子** | `ah_premium`（daily） | 信号层 `PremiumTimingSignal` 已用；`statistical_arbitrage.py` 有 `ah_premium_spread` 但仅股票端 |
| G6 | **基金仓位 / 重仓变化** | `fund_portfolio`（tushare event_live） | 已加为 event 表，但**无任何因子**（仅 raw） |
| G7 | **新发基金规模 / 募集倍数** | tushare `fund_share` | 无 |
| G8 | **ETF 折溢价率** | `etf_basic`/`fund_share` | 无 |
| G9 | **龙虎榜按营业部类型分类**（机构专用席位 / 知名游资 / 敢死队） | `dragon_tiger_detail` | `dt_inst_net` 不区分席类型 |
| G10 | **户均持股变化 / 户均市值变化** | `shareholders`（external_meta） | 已有 `shareholder_count_change`，缺户均派生 |
| G11 | **限售解禁窗口前的资金/情绪行为** | `restricted_unlock_impact` 已有 | 仅一击，未做解禁前 5/10/20 日行为因子 |
| G12 | **大宗交易溢价率分布**（中位数 / 25/75 分位 / 折价占比） | `block_trade` | 已有 `block_premium_rate` 均值，缺分布统计 |
| G13 | **热点板块 / 概念板块情绪排名** | `concept_sentiment` + `concept_heat` | 已有 2 个，但**无截面排序 / rank** |
| G14 | **新闻情绪横截面聚合因子** | 已有 ~80 个新闻因子 | 大多**只是个股级时序**，缺横截面 rank / percentile / 中性化变体 |
| G15 | **行业情绪复合**（情绪 + 价格 + 资金流 + 新闻） | 已有各分项 | 无标准化合成 |
| G16 | **PE / PB / 成交量联合异常**（行为金融 cross-section） | 已有各分项 | 无 |
| G17 | **ST / 退市风险情绪指数**（ST 股群体情绪） | 已有 ST filter | 无情绪类因子 |
| G39 | **集中度族截面聚合** | `chip_*` + `shareholder_*` + `sector_hhi_*` | 无"行业内集中度分位 / 截面 rank / 中位数" |
| G40 | **主题共振截面排序** | `theme_resonance_*` + `concept_heat` | 无"主题强度截面排名 / 个股所属主题强度分位" |
| G41 | **AI-Gen 情绪族接入主路** | `ai_flow_*` / `ai_reg_*` / `ai_foren_*` / `ai_earn_*` | 已注册为 `ai_gen` category，但 evaluation pipeline 是否覆盖需验证 |

### P1 — 需新数据源接入或扩展适配器

| # | 因子 | 数据源 | 现状 |
|---|---|---|---|
| G18 | **期权 PCR（看跌看涨比）** | `opt_basic` / `opt_daily`（tushare）/ akshare `option_*` | 数据源层 QVIX 已有，**没有 PCR** |
| G19 | **期权持仓变动率**（看涨 / 看跌持仓日变） | `opt_daily` | 无 |
| G20 | **股指期货基差 / 升贴水率**（IH/IF/IC/IM） | `fut_basic` + `fut_daily`（tushare）/ akshare | 无任何因子 |
| G21 | **国债期货价格 / 隐含波动率** | `fut_basic` + `fut_daily` | 无 |
| G22 | **可转债情绪指标族**（双低 / 转股溢价率 / 余额变化） | `cb_basic`（tushare）/ akshare | 仅有 `cb_implied_vol_skew`，缺整体情绪 |
| G23 | **大宗交易 - 买方身份分类**（高管 / 员工持股计划 / 私募 / 公募） | `block_trade_detail`（部分字段） | 仅金额 |
| G24 | **个股百度/微信搜索指数** | 第三方爬虫 | 无 |
| G25 | **股吧 / 雪球 / 同花顺问董秘舆情指数** | 爬虫 + LLM | 仅 `stock_comment_snapshot`（静态、AkShare E 财富） |
| G26 | **微博 / 微信公众号情感极性** | 爬虫 + LLM | 无 |
| G27 | **龙虎榜净买入 / 流通市值占比**（截面分位） | 已有 `dt_net_amount` | 缺占比 |
| G28 | **北向资金 5 日 / 20 日累计 / 持续天数** | `north_fund_flow` | 仅有 4 个基础因子 |
| G29 | **ETF 行业板块资金流向**（板块角度） | 部分派生 | 无 |
| G30 | **AH 溢价历史分位 / 波动率** | `ah_premium` 已有 | 无 |

### P2 — 研究类 / 低优先级 / 偏学术

| # | 因子 | 说明 |
|---|---|---|
| G31 | 行为金融偏差族（本土偏差 / 保守偏差 / 过度自信） | 与 CGO/STR 互补 |
| G32 | 一级市场情绪（PE/VC 募资规模 / IPO 排队数 / 退出回报） | 需万得 / IT 桔子 |
| G33 | 美股 / 港股隔夜情绪传导（A50 期货、ADR、纳指金龙） | 跨市场溢出 |
| G34 | 衍生品 IV / RV 差（波动率风险溢价） | 已可派生但缺工程实现 |
| G35 | 信用利差情绪（产业债 / 城投 / 地产） | 与股票市场情绪互补 |
| G36 | ETF 期权隐含波动率曲面 skew | 需期权数据 |
| G37 | 投资者调查问卷（中证登月度新增 / 银证转账） | 数据有但缺因子 |
| G38 | ESG 社交维度的舆情极性 | `esg_social_score` 已有打分，但无横截面新闻 |

---

## 四、聚宽 558 情绪簇对照（与上一轮聚宽梳理对齐）

| 聚宽情绪簇代表策略 | 系统对应因子 / 信号 | 缺口 |
|---|---|---|
| 07 追首板涨停年化 304% | `limit_up_flag / limit_up_times + FirstBoardLowOpenSignal` | 弱转强竞价因子（高开/低开分型） |
| 13 首板高开-低开-弱转强混合 1138% | `FakeWeakHighOpenSignal` | 集合竞价 9:25 量比变化 |
| 16 集合竞价三合一年化 198% | `limit_up_flag` | 竞价量比、竞价异动因子 |
| 96 首版 + 2 版龙虎榜挖掘 1400 | `dt_inst_net / dt_retail_net` | **G9 龙虎榜席位类型分类** |
| 21 北向 + 20 日涨幅创业板 | `north_net_inflow` + 动量 | **G4/G28 北向细颗粒** |
| 47 板块反转效应 32% / 92 行业宽度轮动 | `IndustryRank / industry_event_density` | **G13 概念板块情绪排名 / G15 行业情绪复合** |
| 93 国信投资者情绪指数择时 | **G33 国信 GISI 复现**（已有自研 GISI，但国信口径不一致） | 对照口径 |
| 64 C-VIX 中国版 VIX | **G18/G19 PCR + QVIX** | 期权 PCR（tushare opt_basic 已对接 akshare） |
| 82 拥挤率择时 | `scoring/crowding/`（实现齐全） | 已覆盖 |
| 56 行业轮动 + 强势个股 | `industry_rotation_score` + 动量 | 已覆盖 |
| 59 北向 RSRS + 布林 | `north_momentum` + `RegimeVolatilitySignal` | 已覆盖 |
| 47 多策略整合 | scoring 复合 | 已覆盖 |
| 集中度类（持仓 / 筹码 / 行业 HHI） | §21 集中度族（已实现但缺截面聚合） | **G39** |
| 主题共振（`theme_resonance` 5/20d） | §23 主题共振族 | **G40** |
| AI-Gen 情绪 / 资金流 / 状态 | §24 AI-Gen 族 | **G41**（注册但需验证主路） |

---

## 五、实施优先级建议（不落地，仅排序）

```
P0（直接可做，2-3 周可交付一批）
  ├─ G2  融资融券余额变动率（5d/20d）  →  defense_event.py
  ├─ G10 户均持股 / 户均市值变动        →  events.py
  ├─ G12 大宗交易溢价率分位             →  defense_event.py
  ├─ G4  北向持股比例 / 持续天数       →  northbound.py
  ├─ G13 概念板块情绪 rank              →  sector_news_factors.py
  ├─ G14 新闻情绪横截面 rank/分位       →  news_alpha_factors.py
  ├─ G39 集中度族截面聚合               →  chip + shareholder + sector HHI
  ├─ G40 主题共振截面排序               →  synergy_factor + sector_news
  └─ G41 AI-Gen 情绪族接入主路验证      →  ai_gen_factors.py

P1（需数据源 / 适配器扩展，2-4 周）
  ├─ G18 期权 PCR（看跌看涨成交量比 + 持仓量比）
  ├─ G20 股指期货基差（IH/IF/IC/IM 主连 + 季连）
  ├─ G22 可转债双低 / 转股溢价率族
  ├─ G11 解禁前 5/10/20 日行为因子
  ├─ G27 龙虎榜净买入占比 / 席位类型分类
  └─ G5  AH 溢价历史分位 / 波动率

P2（研究类，1-2 月或暂缓）
  ├─ G24-G26 搜索指数 / 股吧 / 微博舆情（爬虫 + LLM，运维成本高）
  ├─ G31 行为金融偏差族
  └─ G33 美股 / 港股隔夜传导
```

---

## 六、几点观察（仅调研结论）

1. **新闻情绪因子数量多但"截面排序因子"少**：news_v2/news_alpha/news_event 三层 80+ 个因子，主体是**个股级时序**；用于横截面选股的 rank / percentile / 中性化版本几乎没有。这是当前最直接的"实现已就绪但用法受限"的缺口（G14）。

2. **资金流维度细到极致，缺失在于** **"占比 / 持续性 / 分位"**（G2/G4/G12/G27）—— 因子本身多以净额出现，没有"占流通市值比 / 占行业比 / 排名分位 / 持续天数"的统一派生。

3. **集中度族三处实现（chip / shareholder / sector HHI）但缺截面聚合**（G39）：三类底层因子很全，但都是个股级时序；行业内集中度的中位数 / std / 截面 rank 没做。

4. **AI-Gen 情绪族（28 个）和 Champion（10 个）已注册为 `ai_gen` / `champion` category**，但需要验证是否进入 `evaluation full_scan` 主路（G41）。如果只在 `factor list` 里、不在 IC 评估里，**等于没有**。

5. **衍生品情绪仅 QVIX / IV skew**，未做 PCR / 期货基差 / 跨市场联动（G18/G20/G33）—— 私募对冲常用工具，但股票选股 alpha 较弱，建议作为市场级择时指标而非选股因子。

6. **舆情数据的"真深度"问题已部分解决**（详见 `docs/research/news_sentiment_kill_gate_20260729.md`），但**纯文本之外的搜索/股吧/微博**仍需爬虫基建（G24-G26），运维成本高，建议 P2。

7. **行为金融偏差族**虽然只有 CGO/STR/注意力偏差三者实现，但覆盖了最重要的"处置 / 凸显 / 注意力"，其余（本土偏差 / 保守偏差）偏学术，做不做都行（G31 P2）。

### 全库因子分布（`analysis-v2 factor list --json` 实测，按 category 计数，总数 2821）

```
technical                      677   ← 主战场
valuation                      324
talib                          238
financial                      212
alpha191                       194
alpha101                       101
volume                         101
qlib                            94
quality                         89
news_v2                         57   ← ★ 事件/情感综合
guosheng                        55
macro                           53
momentum                        45
sentiment                       32   ← ★ 市场情绪指数
production                      31
ai_gen                          28   ← ★ AI-Gen 情绪/资金流/状态
industry                        28
gs_quant                        25
signal                          25   ← ★ 信号聚合
defense_event                   23   ← ★ 涨停/龙虎/大宗/融资
etf_timing                      23   ← ★ ETF 情绪（部分）
news                            22   ← ★ 新闻情感
barra                           20
defense_sector                  19   ← ★ 板块情绪
defense_liquidity               18
fundamental                     17
defense_sentiment               16   ← ★ 量额异常
risk_factors                    14
volatility                      14
defense                         12
expression                      12
champion                        10   ← ★ GA 挖掘（部分情绪）
fund_flow                       10   ← ★ 大/超/小单
convertible_bond                 9
chip                             8   ← ★ 筹码分布
... 共 75 个 category
```

### 直接 sentiment-tagged category（按 `factor list` 实测计数）

| category | 因子数 | 备注 |
|---|---:|---|
| sentiment | 32 | 含 9 个市场情绪指数 + 个股情绪技术指标 |
| news_v2 | 57 | 36 个事件 + 情感动态 + 量价情感背离 |
| news | 22 | 14 个 + 2 个 concept_heat/sentiment |
| defense_event | 23 | 涨停/龙虎榜/大宗/融资融券/北向 |
| defense_sentiment | 16 | 量额异常/连续涨跌/Amihud |
| defense_sector | 19 | 板块动量/广度/调整动量（含情绪相关 6 项） |
| fund_flow | 10 | 大/超/小单净额 + 散户主导度 |
| chip | 8 | 筹码分布全族 |
| signal | 25 | 信号类（含 break / bias / boll / 25 个） |
| etf_timing | 23 | 情绪相关 ~10（AH 溢价 / 龙虎活跃 / 涨停占比） |
| ai_gen | 28 | 情绪相关 ~22（flow / earnings / forensics / regime） |
| champion | 10 | GA 挖掘冠军（情绪/资金流混合） |
| shareholder_structure | 5 | 集中度族 |
| theme_resonance | 4 | synergy_factor |
| **小计（直接 sentiment-tagged）** | **~282** | 占比 ~10% |

---

## 七、相关已有设计/调研文档

- `docs/research/news_sentiment_kill_gate_20260729.md` — 新闻情感 Kill-Gate（PASS）
- `docs/research/news_sentiment_alpha_design_20260727.md` — 新闻情感 alpha 设计
- `docs/research/news_sentiment_integration_summary_20260729.md` — 新闻情感集成总结
- `docs/research/news_sentiment_ops_20260728.md` — 新闻情感运维
- `docs/research/behavioral_factors_ic_report.md` — 行为因子 IC 评估
- `docs/research/cpv_ic_report.md` — CPV IC 报告
- `docs/research/smart_money_ic.md` — SmartMoney IC
- `docs/research/consensus_revision_ic.md` — 共识修订 IC
- `docs/research/salience_str_production_registration.md` — STR 上线登记
- `docs/research/short_alpha_admission_feasibility_20260722.md` — 短线入场可行性（含情绪因子）

（无任何代码改动）
