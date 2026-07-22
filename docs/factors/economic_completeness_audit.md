# 因子体系经济学完备性盘点

> 生成时间: 2026-07-22
> 对照对象：`FactorRegistry` **1346** 个已注册因子 + 系统现有数据边界
> 视角：**只要不需要新数据，当前因子体系就应做到经济学完备**。本文从资产定价/
> 行为金融的经济学分类（而非代码 category）自顶向下盘点，识别"经济逻辑上还缺、
> 但用现有数据即可构建"的因子，防止遗漏。

## 判定口径

| 标记 | 含义 |
|------|------|
| ✅ | 该经济学概念已被现有因子覆盖 |
| 🟢 | **缺失，但现有数据即可构建（本轮应补齐的目标）** |
| 🔴 | 缺失且必须引入新数据源（按"现有因子够用"原则，本轮不做） |

每条"缺失"判定均已对 1346 因子清单做关键词 grep 核实，避免误报。

---

## 0. 数据边界（"够不够用"的前提）

现有可用数据资产（决定哪些因子"无需新数据"）：

| 数据域 | 字段/内容 | 可支撑的因子类型 |
|--------|-----------|------------------|
| 日线 OHLCV | open/high/low/close/volume/amount/turnover/pre_close/high_limit | 技术/动量/反转/波动/流动性/高阶矩/季节性 |
| 财务三表 | 利润表/资产负债表/现金流量表（规范化字段，见 `core/fin_normalize.py`） | 价值/质量/成长/杠杆/应计/投资 |
| 估值快照 | PE/PB/PS/PCF/总市值/流通市值/股息率 | 价值/规模 |
| 资金流分档 | 超大/大/中/小单买卖额 | 微观结构/情绪 |
| 陆股通 | 持股/净流入 | 情绪/外资 |
| 龙虎榜/大宗/融资融券 | 席位/成交/融资融券余额 | 事件/情绪 |
| 涨跌停池 | 涨停/跌停/连板 | 情绪/事件 |
| 分析师一致预期 | EPS/评级/目标价/覆盖/分歧（`commercial/` + `consensus_*`） | 预期/修正 |
| 新闻情感 | 情感分/热度/共现 | 情绪/关注度 |
| 行业分类 + 行业指数 | 申万行业 + 行业日线 | 行业动量/中性化 |
| 宏观时序 | CPI/PPI/M1M2/利率/汇率/金油/Shibor/国债 | 宏观 beta/周期 |
| 指数日线 | 沪深300/中证500 等 | 市场 beta/协动 |
| ESG 快照 | 综合/E/S/G（本轮已接入 akshare，低频） | ESG |
| 分钟线 | 未同步到本地（`ANALYSIS_SKIP_INTRADAY=1` 默认关闭日内因子） | 日内高频（**受数据限制，视为需新数据**） |

> 结论前提：**日频 OHLC + 财务 + 估值 + 指数** 覆盖了绝大多数经济学因子的数据需求。
> 下面 🟢 项全部落在这个边界内；🔴 项才真正需要新数据。

---

## 一、按经济学分类的覆盖盘点

### 1. 价值 (Value) — 便宜度
- ✅ 已有：`pe_ratio`/`pb_ratio`/`ps_ratio`/`pcf_ratio`、`ep`/`bp`/`sp`/`cfp`/`ocfp`/`fcffp`、
  `ebit_to_ev`、`dividend_yield_ttm`、`tobin_q`、`value_composite`、`PEG`、`cs_value_residual`（行业/规模中性残差）
- 🟢 缺口（现有数据可建）：
  - **EV/Sales (S/EV)** —— 分子营收(`operating_revenue_ttm`)、EV=市值+`net_debt` 全部现成
    → **已实现 `sales_to_ev`**
  - **净股东收益率 / 总回报率 (Net Payout Yield)** = (现金分红+回购-增发)/市值 —— 
    分红/回购/增发原料已齐，但需合成（含增发的美元口径近似）；**待设计确认**（见 §二）
- ⚠️ **EV/EBITDA 更正**：EV/EBIT 已由现有 `ebit_to_ev` 覆盖；EV/EBITDA 需折旧摊销(D&A)，
  经核实 `core/fin_normalize.py` **未暴露 D&A 字段**，向量化 `ebitda` 因子在批量路径下实为
  EBIT——故 EV/EBITDA **实际需要新字段映射**，从 🟢 下调为 🔴（本轮不做，避免误标）
- 🔴 无（除上述 EV/EBITDA 的字段限制外，价值维度完备）

### 2. 质量/盈利 (Quality/Profitability)
- ✅ 已有：`roe_ttm`/`roa_ttm`/`roic_ttm`/`rnoa_ttm`、`gross_profitability`(GP/A)、各类利润率、
  `F_SCORE`/`M_SCORE`/`altman_z`/Beneish 全套、`dim_quality`/`rfscore7`、`margin_stability`
- 🟢 缺口（现有数据可建）：
  - **QMJ 质量减垃圾复合因子** —— 盈利/成长/安全/派息四维原料齐（smart_beta 文档已确认），缺合成
  - **现金流口径经营盈利能力 (Cash-based Operating Profitability, Ball 2016)** = 
    (经营利润-应计)/资产 —— 经营利润、应计、资产均有
  - **可持续增长率 g\*** = ROE×(1-股利支付率) —— `roe`、`dividend_payout_ratio` 均有
- 🔴 无

### 3. 投资/资产扩张 (Investment)
- ✅ 已有：`total_asset_growth_rate`/`net_asset_growth_rate`、`investment_to_assets`（新）、
  `net_operating_assets`(NOA，新)、`composite_equity_issuance`（新）
- 🟢 缺口：基本补齐（本轮 equity_issuance 已封口）
- 🔴 无

### 4. 动量 (Momentum)
- ✅ 已有：`price_1m/3m/1y`、`momentum`(UMD)、`mom_1y`(TSMOM)、`cs_rank_1m`(CSMOM)、
  行业动量(`ind_momentum_*`)、`factor_momentum`、`fifty_two_week_close_rank`、`sue`(盈余动量)
- 🟢 缺口（现有数据可建）：
  - **残差动量 (Residual Momentum, Blitz-Huij-Martens 2011)** —— FF3 回归框架(`gs_ivol_60`)已有，
    残差累计动量是其自然扩展
  - **信息离散度 / 路径形状动量 (Information Discreteness, Da-Gurun-Warachka 2014)** = 
    sign(过去收益)×(%负天数-%正天数) —— 纯价格构造
  - **中间期动量 (Novy-Marx 12-7)** —— 纯价格，可选
- 🔴 无（分析师盈利修正动量已由 `consensus_eps_revision_*` 覆盖）

### 5. 反转 (Reversal)
- ✅ 已有：短期 `reversal_10`/`reverse_1m`/`computed_rev5`、长期 `reversal_1y`/`reversal_2y`、
  显著性 `salience_str`、处置效应 `capital_gain_overhang`(CGO)
- 🟢 缺口：**残差反转**（去 FF3 系统性后的短期反转）—— gs_ivol 框架可扩展（优先级低，反转已充分）
- 🔴 无

### 6. 规模 (Size) — ✅ 完全覆盖
`market_cap`/`natural_log_of_market_cap`/`non_linear_size`/`circulating_market_cap`

### 7. 低风险异象 (Low Risk / Low Beta / Low Vol)
- ✅ 已有：`beta`/`beta_raw`、`bab`(BAB)、`volatility_20/60/120/250`、`residual_volatility`、
  `gs_ivol_60`(IVOL)、`downside_risk`、`yang_zhang_vol_20`(新)、`garman_klass`/`parkinson`
- 🟢 缺口：见 §9 高阶矩（下行 beta 属此类）
- 🔴 无

### 8. 流动性 (Liquidity)
- ✅ 已有：Amihud 全套(`illiq`/`defense_amihud*`)、换手率族、`liquidity`(Barra)、
  `liquidity_liq_beta`(Pastor-Stambaugh 类)、VPIN/PIN、`turnover_volatility`
- 🟢 缺口（现有数据可建，且是流动性经典估计量）：
  - **Corwin-Schultz 高低价价差估计 (2012)** —— 仅需 high/low
  - **Roll 有效价差 (1984)** —— 仅需日收益自协方差（注：`cta_roll_proxy` 是期货基差因子，非此）
  - **零收益天数比率 (Lesmond-Ogden-Trzcinka LOT 代理)** —— 仅需日收益
- 🔴 无（这三个都不需要 level-2）

### 9. 高阶矩 / 彩票 / 尾部 (Higher Moments / Lottery / Tail)
- ✅ 已有：`skewness_20/60/120`/`kurtosis_*`、`return_max_1m`(MAX 彩票)、`var_95_20`/`gs_es_historical`(CVaR)
- 🟢 缺口（**现有数据可建，经济学上重要且系统性空白**）：
  - **协偏度 (Coskewness, Harvey-Siddique 2000)** —— 个股收益 × 市场收益² 协动，需个股+指数收益
  - **下行 beta (Downside Beta, Ang-Chen-Xing 2006)** —— 市场下跌时的条件 beta
  - **特质偏度 (Idiosyncratic Skewness, Boyer-Mitton-Vorkink 2010)** —— FF3 残差三阶矩（框架已有）
  - 协峰度 (Cokurtosis) —— 可选
- 🔴 无

### 10. 季节性 (Seasonality)
- ✅ 已有：长期反转含跨年成分；`signals/calendar.py` 有日历事件信号
- 🟢 缺口（**现有数据可建，经典异象**）：
  - **同月历史收益季节性 (Return Seasonality, Heston-Sadka 2008)** —— 
    过去若干年"同一日历月"的平均收益，纯价格历史可算
- 🔴 无

### 11. 应计/盈余质量 (Accruals) — ✅ 充分
`ACCRUAL`/`ACCA`/`TATA`/`defense_accrual_proxy`、`net_operating_assets`(新)、现金流利润比

### 12. 成长 (Growth) — ✅ 充分
YoY 全套(`yoy_*`)、`growth_composite`；可持续增长率见 §2 🟢

### 13. 情绪/关注度 (Sentiment/Attention)
- ✅ 已有：新闻情感、`analyst_attention`、`baker_wurgler_sentiment`、涨停接近度、`smart_money_*`、
  `chip_turnover_z`、换手率异常
- 🟢 缺口：**隔夜收益异象 (Overnight Return Premium)** = open/pre_close-1 的时序特征 —— 
  日频 open+pre_close 即可（区别于需分钟数据的日内已实现因子）
- 🔴 市场广度的 McClellan/TRIN 已在本轮 `market_breadth` 补齐

### 14. 微观结构 (Microstructure)
- ✅ 已有：资金流分档、`order_flow_imbalance`、VPIN/PIN、`buy_pressure`、大单动向
- 🔴 缺口：逐笔/委托 level-2 类（单笔成交、委买委卖、集合竞价、DDX）—— **需新数据，不做**
- 🔴 日内已实现波动/偏度/路径（`intraday_*` 代码已存在但被 gate 且需同步 `stock_minute`）—— **需数据同步，不做**

### 15. 分析师/预期 (Analyst/Expectation) — ✅ 充分
`consensus_eps_revision_*`/`consensus_dispersion_*`/`analyst_rating_change`/`sue`/目标价(commercial 层)

### 16. 宏观/跨资产 (Macro/Cross-asset) — ✅ 充分
`macro.py`(52) + `macro_rate_beta`/`shibor_beta`/`gold_beta`/`oil_beta`/`fx_beta` + 跨资产动量/波动 + `qvix_300etf`(新)

### 17. 技术指标完备性 (Technical) — 大体充分
Alpha101/191 全量、qlib158、70+ 技术因子。
- 🟢 低优先缺口：Ichimoku/Donchian/Keltner 通道等（见 `100_technical_factors_mapping.md`，
  纯 OHLC 可建，但经济学信息增量有限，列为可选）

---

## 二、🟢 现有数据可建的经济学缺口 —— 实施状态

按经济学重要性排序（全部无需新数据）。状态：✔已实现 / ⏸待设计确认 / ⏳后续。

| 优先级 | 因子 | 经济学依据 | 状态 |
|:---:|------|-----------|:---:|
| P0 | 协偏度 `coskewness_60` | Harvey-Siddique(2000) 三阶矩定价 | ✔ |
| P0 | 下行 beta `downside_beta_252` | Ang-Chen-Xing(2006) 下行风险溢价 | ✔ |
| P0 | 特质偏度 `idiosyncratic_skewness_60` | Boyer-Mitton-Vorkink(2010) | ✔ |
| P0 | Corwin-Schultz 价差 `corwin_schultz_spread` | Corwin-Schultz(2012) 流动性 | ✔ |
| P0 | Roll 有效价差 `roll_spread` | Roll(1984) 流动性 | ✔ |
| P0 | 零收益比率 `zero_return_ratio` | LOT(1999) 流动性 | ✔ |
| P1 | 同月收益季节性 `return_seasonality` | Heston-Sadka(2008) | ✔ |
| P1 | 隔夜收益 `overnight_return_20` | 隔夜/日内收益分解异象 | ✔ |
| P1 | 残差动量 `residual_momentum_12_1` | Blitz(2011) 单因子版 | ✔ |
| P1 | 信息离散度 `info_discreteness_12_1` | Da-Gurun-Warachka(2014) | ✔ |
| P1 | 营收企业价值比 `sales_to_ev` | 企业价值倍数 | ✔ |
| P1 | 净股东收益率 net_payout_yield | 总回报价值 | ⏸ 需确认口径(见下) |
| P2 | QMJ 质量减垃圾 | Asness-Frazzini-Pedersen | ⏸ 需确认加权 |
| P2 | 可持续增长率 sustainable_growth | ROE×留存率 | ⏳ 需接分红字段(payout 未向量化) |
| P2 | 现金流经营盈利 cash_based_op_profit | Ball(2016) | ⏳ 简版≈已有 `net_operate_cash_flow_to_asset`，完整版需营运资本明细 |
| P3(可选) | Ichimoku/Donchian/Keltner 通道 | 技术完备 | ⏳ 纯 OHLC，信息增量有限 |

**⏸ 待设计确认的两个复合因子**（涉及构造选择，不宜默认硬编码）：
- **net_payout_yield**：`dividend_yield_ttm` 未向量化、增发无美元金额（仅有 `net_stock_issuance`
  对数股本变化代理）。需确认：(a) 是否接受"分红收益率 + 回购强度 − 净股本增发比例代理"
  的合成口径；(b) 三分量权重
- **QMJ**：需确认盈利/成长/安全/派息四维的具体分量与合成方式（等权 z-score vs 排名均值），
  且派息维依赖上面的 payout 口径

---

## 三、🔴 需新数据的缺口（按"现有因子够用"原则，本轮不做）

| 缺口 | 需要的数据 | 现状 |
|------|-----------|------|
| 日内已实现波动/偏度/路径 | `stock_minute` 分钟线（未同步） | 代码已存在(`intraday_*`)，被 gate |
| 逐笔/委托 level-2 微观结构 | 逐笔成交、委买委卖、集合竞价、DDX | 无数据源 |
| ESG 评级变动/碳排放强度 | ESG 历史快照 / 碳排放明细 | 仅有当期快照 |
| 专利 / 员工 / 公司治理评分 | 另类数据 | 上游库(akshare/tushare)本身无 |
| 银行/保险/券商专用财报 | 分行业报表科目 | 上游无 |
| 个股期权隐含波动率 | 个股期权链 | 仅有指数级 QVIX(已接入) |

---

## 四、结论

1. **数据充分的经济学维度已高度完备**：价值/质量/成长/动量/反转/规模/低风险/杠杆困境/
   应计/宏观/分析师/微观(日频)——覆盖率经济学意义上接近饱和。
2. **系统性空白集中在三类"用现有数据却一直没建"的经典异象**：
   **(a) 高阶矩定价**（协偏度/下行beta/特质偏度）、
   **(b) 流动性价差估计量**（Corwin-Schultz/Roll/零收益）、
   **(c) 收益季节性**（Heston-Sadka）。
   这三类是本轮最应补齐的经济学缺口——理论成熟、数据现成、系统零覆盖。
3. **其余 🟢 项**（EV倍数/净回报率/残差动量/信息离散度/隔夜收益/QMJ/现金盈利/可持续增长）
   均为已有维度的合理补全，一并补齐可让"无需新数据"的因子空间达到经济学完备。
4. **🔴 项确需新数据**，在"现有因子够用"的原则下不纳入本轮——它们不是逻辑遗漏，而是数据边界。
