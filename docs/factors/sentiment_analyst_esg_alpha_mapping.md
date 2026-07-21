# 情绪/资金流 · 分析师 · ESG · Alpha 因子 — 系统存量对照

> 分析日期: 2026-07-21
> 覆盖来源清单：
> - `factor_list1.md`：情绪/资金流(145)、Alpha101(101)、Alpha191(188)
> - `factor_list2.md`：分析师预期(11)、ESG(8)、Alpha191(189-191)、Alpha95(2)
> 对照对象：`FactorRegistry` 1320 因子。重点类目：`volume`(39)、`sentiment`(22)、`fund_flow`(10)、
> `smart_money`(4)、`northbound`(4)、`news`(22)、`defense_event`(23)、`defense_sentiment`(16)、
> `buy_pressure`(3)、`salience`(3)、`behavioral`(6)、`network`(3)、`price_volume`(6)、
> `alpha101`(101)、`alpha191`(194)。

## 标记：✅已有 / ⚠️部分 / ❌缺失 / 🔧可组合

---

## 一页结论

- **Alpha101(101) 全部命中** → `alpha101_001..101`；**Alpha191(191) 全部命中** → `alpha191_001..191`
  （另有 3 个 `jk2bt_alpha191_*` 变体）。**Alpha95(2)** 为成交额波动，🔧 可由 `a_vstd_*`/`tvstd_*` 组合。
  → **Alpha 三族合计 294 个，系统覆盖率≈99%（仅 Alpha95 两个需组合）。**
- **情绪/资金流(145)**：量能/资金流/聪明钱/北向/CMF/PVT/量价相关/新闻情感 覆盖好，直接可用 ~55；
  缺口集中在 **(a) 市场广度类**（Arms/McClellan/ADR/STIX/涨跌家数摆动，135-145 整块缺）、
  **(b) 逐笔/委托微观结构**（单笔成交、委买委卖、集合竞价）、**(c) 股权发行/员工/股东户数另类数据**、
  **(d) DDX 大单动向系列**。
- **分析师预期(11)**：`consensus_*`+`analyst_*`+`news` 覆盖修订/分歧/覆盖/评级，直接可用 ~6；
  境内外预期差、聪明钱调整 ROE 缺。完整一致预期财务体系在旁挂 `commercial/` 层（未默认注册）。
- **ESG(8)**：**整块缺失**，系统无 ESG 数据源（仅 `audit_opinion_score`/`pledge_risk_score` 为治理旁证）。

---

## 1. Alpha 因子族 — 覆盖总表

| 来源 | 数量 | 状态 | 系统对应 |
|------|:---:|:---:|----------|
| Alpha101（list1 1-101） | 101 | ✅ 全覆盖 | `alpha101_001` … `alpha101_101` |
| Alpha191（list1 1-188 + list2 189-191） | 191 | ✅ 全覆盖 | `alpha191_001` … `alpha191_191`；+`jk2bt_alpha191_006/015/026` 变体 |
| Alpha95（list2 293-294） | 2 | 🔧 可组合 | V1 成交额CV = `STD(amt,5)/MEAN(amt,5)`；V2 = `STD5×STD10×STD20`；由 `a_vstd_*`/`tvstd_*`/`tvma_*` 组合 |

> Alpha191 系统注册了 194 个（191 主体 + 3 个 jk2bt 变体），与来源清单一一对应。
> Alpha101/191 是本次三份清单中**覆盖最彻底**的板块，无需任何新建工作。

---

## 2. 情绪/资金流因子（factor_list1.md，145）

### 2.1 量能/资金流主干（1-45）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 大单动向 | ✅ | `flow_large`、`flow_net`、`smart_money_*` |
| 2 | DDX短长比 | ❌ | DDX 大单动向系列，无 |
| 3 | DDX超阈值次数 | ❌ | 同上 |
| 4 | 大单抛压 | ⚠️ | `flow_large`、`flow_super_ratio` |
| 5 | n日平均换手率 | ✅ | `average_turnover_20/60/120d`、`turnover_mean_1m`(gs) |
| 6 | 换手率比 | ✅ | `vol_ratio`、`davol_5/10/20` |
| 7 | 量变动速率 | ✅ | `vroc_12`、`a_vroc_6` |
| 8 | 成交量EMA | ✅ | `vema_5/10/12/26` |
| 9 | 成交量MACD(资金流) | ✅ | `vmacd`、`vdiff`、`vdea` |
| 10 | 成交量震荡 | ✅ | `vosc` |
| 11 | 威廉变异离散量 | ✅ | `wvad`、`mawvad` |
| 12 | 成交量比率(VR) | ✅ | `vr` |
| 13 | 蔡金资金流量 | ✅ | `cmf_20` |
| 14 | 收盘价位置值 | ✅ | `close_location_value` |
| 15 | 力量指标 | ✅ | `force_index`、`force_index_ma` |
| 16 | 强力 | ✅ | `force_index` |
| 17 | 价量趋势(PVT) | ✅ | `single_day_vpt`、`vpt_windowed_*` |
| 18 | 肯通纳振荡 | ❌ | Keltner 振荡，无 |
| 19 | 量价振荡 | ⚠️ | `vosc`、`mawvad` |
| 20 | 涨跌幅比率 | ⚠️ | `vr` 相关 |
| 21 | 动态买卖气 | ❌ | DTM/DBM，无 |
| 22 | 量价相关 | ✅ | `pv_corr_5d/10d`、`cpv_pv_corr`、`corr_close_turnover` |
| 23 | 资金流位置因子 | ✅ | `money_flow_20` |
| 24 | 20日资金流量 | ✅ | `money_flow_20`、`money_flow_20_trend` |
| 25 | 成交量变化率因子 | ✅ | `vroc_12` |
| 26 | 上行量比/下行量比 | ⚠️ | `vr`、`vol_ratio` |
| 27 | 成交量布林 | ⚠️ | `volume_zscore_20` 相关 |
| 28 | 低位缩量吸筹 | ❌ | 四现象乘积，需新建 |
| 29 | 加权盈利率 | ❌ | 超基准天数占比，需新建 |
| 30 | 知情资金因子 | ✅ | `apb_indicator`(APB)、`smart_money_*` |
| 31 | 方向性指标 | ⚠️ | `order_flow_imbalance_20`、`flow_net_pct` |
| 32 | 内在动量 | ⚠️ | `qlib_alpha158_SUMP/SUMN*` 相关 |
| 33 | 波动率RSI | ❌ | 对波动率序列算 RSI，需新建 |
| 34 | 聪明钱因子 | ✅ | `smart_money_5d/20d/60d/q`、`apb_indicator` |
| 35 | 异常价格动量 | ⚠️ | 动量残差，需组合 |
| 36 | 成交笔数自相关 | ⚠️ | `intraday_autocorr.py`(intraday 模块) |
| 37 | 单笔成交回归截距 | ❌ | 需逐笔成交 |
| 38 | 量价空间欧氏距离 | ❌ | 需逐笔笔数+金额 |
| 39 | 趋势强度因子 | ✅ | `efficiency_ratio_20`(trend efficiency) |
| 40 | 尾盘成交量占比 | ⚠️ | intraday 模块 |
| 41 | 早盘成交量占比 | ⚠️ | intraday 模块 |
| 42 | 理想振幅因子 | ❌ | 理想K线振幅偏离，需新建 |
| 43 | 融资比率 | ⚠️ | `mt_buy_ratio`、`mt_balance_chg_1d`(融资融券, defense_event) |
| 44 | 融券比率 | ⚠️ | `mt_*` 融资融券系列 |
| 45 | 融资净买入占比 | ⚠️ | `mt_net_buy_ratio` |

### 2.2 北向/筹码/发行/新闻/网络（46-115）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 46 | 北向资金净买入占比 | ✅ | `north_flow_ratio`、`north_net_inflow` |
| 47 | 筹码集中度 | ⚠️ | `chip_*`（见 `chip_structure_factors_analysis.md`；HHI 版缺） |
| 48 | 筹码成本偏离 | ✅ | `chip_prp`、`chip_ckdw` |
| 49 | 机构散户筹码成本差 | ❌ | 见筹码分析 #6/7（需大/小单 PDF） |
| 50 | 盈利筹码占比 | ✅ | `chip_cyqk_c` |
| 51 | 开盘后知情主买占比 | ❌ | 日内回归残差，需高频 |
| 52 | 净股票发行量 | ❌ | 无股票发行变动表（见 MGMT 缺口） |
| 53 | 复合股权发行 | ❌ | 同上 |
| 54 | 滴水穿石因子 | ❌ | 分钟量能 FFT 功率谱，需高频 |
| 55 | 随波逐流因子 | ⚠️ | `network_cc/scc/tcc`、champions 类 |
| 56 | 孤雁出群因子 | ⚠️ | 同上 |
| 57 | 水中行舟因子 | ⚠️ | 55/56 等权，同上 |
| 58 | 高位成交因子 | ⚠️ | `chip_vwap_gap_*`、high-position 成交需组合 |
| 59 | 开盘净买入比率 | ⚠️ | `buy_pressure_5d/20d`、`order_flow_imbalance_*` |
| 60 | 特大单净买入比率 | ✅ | `flow_super`、`flow_super_ratio` |
| 61 | 非预期换手 | ⚠️ | `turnover_volatility`、`defense_turnover_change` |
| 62 | 核密度尾部不对称 | ❌ | KDE 上下尾差，需新建 |
| 63 | 分析师共识覆盖加权动量 | ⚠️ | `consensus_coverage_change_20d` |
| 64 | 分析师预期偏差 | ⚠️ | `consensus_dispersion_change_20d` |
| 65 | 分析师盈利预测修订动量 | ✅ | `consensus_eps_revision_5d/20d` |
| 66 | 日均负向成交额占比相对强度 | ⚠️ | `neg_amount_ratio` |
| 67 | 主动买入冲击 | ⚠️ | `defense_price_impact_20/60`、`buy_pressure_*` |
| 68 | 已实现资本盈余比率 | ✅ | `capital_gain_overhang`、`cgo_120/250/twap` |
| 69 | 年度股权发行调整市值增长率 | ❌ | 需股权发行数据 |
| 70 | 一致预期收益率 | ⚠️ | commercial 层 analyst 预期 |
| 71 | 系统偏度风险溢价 | ❌ | 需组合协偏度 |
| 72 | 投资者关注度占比 | ⚠️ | `analyst_attention`、`concept_heat`、`news_heat_rank` |
| 73 | 多层客户关系加权动量 | ⚠️ | `network_*`(供应链网络动量) |
| 74 | 中心性加权客户动量 | ⚠️ | `network_cc/scc/tcc` |
| 75 | 盈余公告超额收益率 | ⚠️ | `performance_surprise`(events) |
| 76 | 盈余公告次日跳空 | ❌ | 公告×次日开盘跳空，需事件对齐 |
| 77 | 集合竞价成交量占比 | ❌ | 需集合竞价明细 |
| 78 | 净员工流失率 | ❌ | 无员工数据 |
| 79 | 分析师一致预期EPS修正比率 | ✅ | `consensus_eps_revision_*` |
| 80 | 分析师预期EPS调整幅度 | ✅ | `consensus_eps_revision_*`、`analyst_eps_growth` |
| 81 | 尾部风险厚度(GPD) | ❌ | 极值理论尾参，需新建 |
| 82 | 财务相似度加权收益动量 | ⚠️ | `network_*` 相似度网络 |
| 83 | 关注度校正预期收益 | ⚠️ | `analyst_attention`+预期组合 |
| 84 | 散户同步性因子 | ⚠️ | `dt_retail_net`、`pin_20`、`order_flow_imbalance_*` |
| 85 | 行业领头羊动量溢价 | ⚠️ | `theme_leader_score`、`industry_relative_momentum_*` |
| 86 | 机构投资者持股比例 | ⚠️ | `dt_inst_net`、`dt_inst_concentration` |
| 87 | 开盘时段大单净额占比 | ⚠️ | `order_flow_imbalance_*`、`flow_large` |
| 88 | 超大单-小单资金流同步 | ⚠️ | `flow_super`、`flow_small`、`flow_retail_dominance` |
| 89 | 中期反转 | ✅ | `reversal_10`、`reverse_1m`(gs)、`reversal_1y` |
| 90 | 主力成交额-价格相关 | ✅ | `corr_close_turnover`、`pv_corr_*` |
| 91 | 月度相对换手率溢出 | ✅ | `turnover_mean_1m`、`amt_1m_3m`(gs) |
| 92 | 负收益成交额加权非流动性 | ⚠️ | `neg_amount_ratio`、`illiq` |
| 93 | 负收益偏度系数(NCSKEW) | ⚠️ | `skewness_*`(下行)、`gs_skewness` |
| 94 | 开盘时段主动净买额占比 | ⚠️ | `order_flow_imbalance_*`、`buy_pressure_*` |
| 95 | 陆股通资金净流入强度 | ✅ | `north_flow_ratio`、`north_net_inflow`、`north_stock_flow` |
| 96 | 新闻事件驱动动量 | ✅ | `news_burst_intensity`、`news_sentiment_trend` |
| 97 | 新闻文本行业共现变动 | ⚠️ | `industry_news_momentum`、`industry_news_breadth` |
| 98 | 历史新闻提及量 | ✅ | `news_volume`、`announcement_count` |
| 99 | 北向资金持股比例 | ✅ | `north_stock_flow`、`north_flow_ratio` |
| 100 | 北向资金交易行为量化 | ⚠️ | `north_momentum` |
| 101 | 机构持仓家数 | ⚠️ | `dt_inst_concentration` |
| 102 | 开盘时段主动买入意愿 | ⚠️ | `buy_pressure_*`、`order_flow_imbalance_*` |
| 103 | 隔夜新闻情感偏向 | ✅ | `news_sentiment_raw/score`、`qa_sentiment` |
| 104 | 相对新闻点击量 | ⚠️ | `news_heat_rank`、`concept_heat` |
| 105 | 散户交易流量不平衡 | ⚠️ | `order_flow_imbalance_*`、`flow_retail_dominance` |
| 106 | 月度收益季节性动量 | ⚠️ | `reversal_2y` |
| 107 | 卖方冲击成本 | ⚠️ | `defense_price_impact_*` |
| 108 | Sentiment Beta | ⚠️ | `baker_wurgler_sentiment` |
| 109 | 流通股东户数 | ⚠️ | `shareholder_count_change`(events) |
| 110 | 单笔成交金额分位偏离 | ❌ | 需逐笔成交 |
| 111 | 小单错位自相关 | ⚠️ | `intraday_autocorr.py` |
| 112 | 特异性收益波动 | ✅ | `gs_ivr_60`、`gs_ivol_60`(1-R²_FF3) |
| 113 | 标准化季度营收意外 | ⚠️ | `sue`(EPS版)；营收版需组合 |
| 114 | 个股相对点击量 | ⚠️ | `news_heat_rank` |
| 115 | 尾部非对称概率差 | ❌ | 需新建 |

### 2.3 尾部风险/指标/市场广度（116-145）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 116 | 系统性尾部风险 | ❌ | 需新建 |
| 117 | 分析师目标价隐含收益率 | ⚠️ | commercial 层目标价 |
| 118 | 十大股东持股分散度 | ❌ | 需股东明细 |
| 119 | 分析师覆盖率 | ✅ | `analyst_attention`、`consensus_coverage_change_20d` |
| 120 | 分析师预测加权盈余修正 | ✅ | `consensus_eps_revision_*` |
| 121 | 分析师预期收益率加权 | ⚠️ | commercial 层 |
| 122 | 成交额移动平均(MAAMT) | ✅ | `tvma_20`、`tvma_6`、`amt_1m_3m` |
| 123 | 成交量平滑变动速率(SROCVOL) | ⚠️ | `vroc_12` |
| 124 | 成交量震荡百分比(PVO) | ✅ | `vosc` |
| 125 | 成交量乖离率(BIASVOL) | 🔧 | `davol_*`、`volume_ma_ratio` 组合 |
| 126 | 成交量变动速率(ROCVOL) | ✅ | `vroc_12`、`a_vroc_6` |
| 127 | 成交量加权平均价(VWAP) | ✅ | `vwap`、`vwma_20`、`price_vwma_ratio` |
| 128 | 负成交量指标(NVI) | ❌ | 缩量日累乘，需新建 |
| 129 | 成交量加权均价(AMV) | ✅ | `vwma_20`、`mawvad` |
| 130 | 量价相对强度(VRAMT) | ⚠️ | `vr` 成交额版 |
| 131 | 正成交量指标(PVI) | ❌ | 放量日累计，需新建 |
| 132 | 真实资金流量(TMF) | ⚠️ | `money_flow_20`、`cmf_20` |
| 133 | 聚散震荡指标(ADOSC) | ⚠️ | `talib_ADOSC`（TA-Lib 开启时） |
| 134 | 成交量累积震荡(VAO) | ⚠️ | `obv_slope`、`money_flow_20` |
| 135 | 短期交易指数(STIX) | ❌ | 市场广度类，无 |
| 136 | 麦氏综合摆动(MIO) | ❌ | McClellan，无 |
| 137 | 涨跌股票摆动(ADIO) | ❌ | 广度，无 |
| 138 | 麦氏升降线(MCL) | ❌ | McClellan Summation，无 |
| 139 | 涨跌价差摆动(ADIPO) | ❌ | 广度，无 |
| 140 | 涨跌成交量比(ADVR) | ⚠️ | `sent_vol_ratio`、`market_breadth.py` |
| 141 | 涨跌家数摆动(ADVPO) | ❌ | 广度，无 |
| 142 | 涨跌比率(ADR) | ⚠️ | `sent_adv_ratio`、`ind_breadth_20/60`、`sector_breadth_*` |
| 143 | 累计成交量指数(CVI) | ❌ | 广度，无 |
| 144 | 广度推进指标(BT) | ⚠️ | `sector_breadth_*`、`ind_breadth_*` |
| 145 | 短期交易指数TRIN(Arms) | ❌ | Arms Index，无 |

**情绪/资金流 145 小结**：直接可用 ~55，部分 ~50，缺失 ~40。
两个显著整块缺口：**市场广度指标**（135-145 的 McClellan/Arms/ADR 摆动系列，系统只有
`sector_breadth`/`ind_breadth`/`sent_adv_ratio` 三类基础广度）与**逐笔/委托微观结构**
（单笔成交、委买委卖、集合竞价、DDX）。

---

## 3. 分析师预期因子（factor_list2.md，11）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 分析师覆盖度 | ✅ | `analyst_attention`、`consensus_coverage_change_20d` |
| 2 | 一致预期EPS变化 | ✅ | `consensus_eps_revision_5d/20d`、`analyst_eps_growth` |
| 3 | 分析师上调比例 | ⚠️ | `analyst_rating_change`、`analyst_rating_score` |
| 4 | 目标价上行空间 | ⚠️ | commercial 层目标价（未默认注册） |
| 5 | 预期分歧度 | ✅ | `consensus_dispersion_change_20d` |
| 6 | 盈利预期修正动量 | ✅ | `consensus_eps_revision_*` |
| 7 | 分析师评级改善 | ✅ | `analyst_rating_change`、`analyst_rating_score` |
| 8 | SUE分析师预期差 | ⚠️ | `sue`、`performance_surprise`、`analyst_consensus_strength` |
| 9 | 境内外预期差异 | ❌ | 需 Bloomberg vs 朝阳永续双源 |
| 10 | 预期ROE修正(聪明钱调整) | ❌ | 无 |
| 11 | 分析师上下调比例差 | ⚠️ | `analyst_rating_change` |

**小结**：直接可用 ~6，部分 ~4，缺失 1（境内外差异、聪明钱 ROE）。
完整一致预期财务体系（PE 倒数/BM/ROE/目标价）在旁挂 `analysis_v2/factors/commercial/`，
未默认进主 Registry，需要时桥接。

---

## 4. ESG 因子（factor_list2.md，8）— 整块缺失

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | ESG综合评分 | ❌ | 无 ESG 数据源 |
| 2 | 环境E评分 | ❌ | 无 |
| 3 | 社会S评分 | ❌ | 无 |
| 4 | 治理G评分 | ⚠️ | `audit_opinion_score`、`pledge_risk_score`(events) 为治理旁证，非 G 评分 |
| 5 | ESG分歧度 | ❌ | 无 |
| 6 | 碳排放强度 | ❌ | 无 |
| 7 | ESG评级变动 | ❌ | 无 |
| 8 | MSCI CSR评级 | ❌ | 无 |

**小结**：8 个全缺，根因是**无第三方 ESG 评级数据接入**。若要落地需先接 ESG 数据源
（Wind ESG / 商道融绿 / MSCI），系统侧仅需按 `events` 类模式新增一个 ESG 因子文件。

---

## 附录：数据来源

- ✅ 项数据齐备：`stock_daily`(量额)、`money_flow`(资金分档)、北向/融资融券/龙虎榜/大宗
  （`northbound`/`defense_event`）、`news`(新闻情感/热度)、分析师(`consensus_*`/`analyst_*`)、
  Alpha 全族(仅 OHLCV)。
- 缺口数据源：**市场广度**（需全市场涨跌家数/成交量聚合，可自建）、**逐笔/委托 level-2**、
  **股权发行/员工/股东明细**、**ESG 第三方评级**。
