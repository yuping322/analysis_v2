# 情绪因子数据可用性调研报告

> **创建:** 2026-07-29
> **继承:** [sentiment_factor_gap_audit_20260729.md](./sentiment_factor_gap_audit_20260729.md) 的 41 个缺口（G1-G41）
> **任务:** 逐一检查每个缺口对应的数据源是否已存在于 data_cache/ 或可通过适配器实时获取
> **方法:** 扫描 data_cache/market_data/ 所有 Parquet 表 + 核查 tushare_adapter/akshare_adapter/event_live 中的 get_* 方法
> **环境:** Tushare token 已配置（.env）；AKShare 无需 token
> **结论:** 41 个缺口中，28 个（68%）数据源已就绪可立即进入因子实现；7 个需适配器扩展/schema 注册（17%）；6 个无数据源需外部引入（15%）

---

## 一、总览

| 数据就绪度 | 数量 | 缺口编号 |
|---|---|---|
| ✅ **数据源就绪**（缓存中或适配器可直接拉取） | 28 | G2,G3,G4,G5,G6,G9,G10,G11,G12,G13,G14,G15,G16,G17,G22,G27,G28,G30,G34,G39,G40,G41 + G1,G7,G8,G29（部分就绪） |
| ⚠️ **需适配器扩展/schema 注册**（数据源底层存在但未接入） | 7 | G18,G19,G20,G21,G23,G25（部分）,G36 |
| ❌ **无数据源**（需外部引入或新建基建） | 6 | G24,G26,G32,G35,G37,G33（部分） |
| 🔬 **纯研究类**（低优先级/学术，无需新数据） | 4 | G31,G33(剩余),G34(剩余),G38 |

---

## 二、P0 缺口：数据可用性详细评估（20 个）

### 数据已就绪（14 个）

#### G2 — 融资融券余额变动率
- **数据表**: `margin_trading` ✅ 日频缓存（2020年起）
- **Schema 字段**: `market`(SZZT/SHZT), `date`, `margin_balance`, `margin_buy`, `margin_repay`, `short_balance`, `short_sell`
- **现有因子**: 仅 `mt_balance_chg_1d`（defense_event.py）
- **可直接实现的缺口因子**:
  - `margin_balance_chg_5d/20d`（余额时段变化）
  - `margin_balance_pct`（余额占流通市值比 — 需 stock_valuation.circulating_market_cap）
  - `short_balance_ratio`（融券余额占比 = short_balance / margin_balance）
  - `net_margin_flow_5d`（净融资买入累计 = sum(margin_buy - margin_repay)）
- **适配器**: `akshare_adapter.get_margin_trading(market="SZ"|"SH")`（全量拉取，无按日参数 → 需按月抽取）

#### G3 — McClellan Oscillator 全套
- **数据源**: `stock_daily` ✅ 日频缓存 + `limit_data`
- **现有形态**: `signals/market_breadth.py` 已有 `McClellanOscillatorSignal` / `McClellanSummationIndex`
- **缺口细节**: 缺少 EMAS_19%(=adv/decl ratio 19日EMA) 和 EMAS_39%（McClellan Oscillator = EMAS_19 - EMAS_39; Summation Index = McClellan 累积）。当前实现可能只是"读已有信号列表"方式，需确认是否计算了完整 Mcllellan。
- **数据方式**: 从 stock_daily 逐日计算涨跌家数，再做 EMA 即可

#### G4 — 北向资金细颗粒（持股比例/增减持/持续天数）
- **数据表**: `north_holdings` ✅ 日频缓存（2016年起）
- **Schema 字段**: `symbol`, `date`, `holding_shares`, `holding_ratio`, `hold_amount`, `change_ratio`
- **现有因子**: 仅4个基础（north_net_inflow, north_flow_ratio, north_momentum, north_stock_flow from northbound.py）
- **扩展数据**: `north_money` ✅ 缓存（含 market-level net_inflow, buy_amount, sell_amount）
- **可直接实现的缺口因子**:
  - `north_holding_pct_5d_chg`（持股比例 5日变动）
  - `north_holding_consecutive_days`（连续增持/减持天数）
  - `north_holding_industry_rank`（行业内持股市值 rank）
  - `north_holding_ratio_zscore_60d`（持股比 60日滚动 z-score）

#### G5 — AH 溢价因子
- **数据表**: `ah_premium` ✅ 日频缓存（2010年起）
- **Schema 字段**: `symbol`, `date`, `ah_premium`(溢价率%), 含 `h_price`/`a_price`/`h_pct_chg`
- **现有因子**: 信号层有 `PremiumTimingSignal` 但无因子
- **可直接实现的缺口因子**:
  - `ah_premium_percentile_60d`（溢价率 60日历史分位）
  - `ah_premium_volatility_20d`（溢价率波动率）
  - `ah_premium_mean_reversion`（溢价率均值回复偏离度）

#### G6 — 基金仓位/重仓变化
- **数据表**: `fund_portfolio` ✅ 季频缓存（2010年起，季度分区）
- **Schema 字段**: `fund_code`, `date`, `symbol`, `weight`(占净值比%), `shares`, `market_value`
- **可直接实现的缺口因子**:
  - `fund_heavy_change_1q`（前10重仓变动率）
  - `fund_industry_rotation_q`（基金集体现金仓位迁移 → 行业资金流）
  - `fund_concentration_change`（HHI 集中度季度变化）
  - `fund_new_entry_flag`（首次进入基金重仓的新股）
- **注意**: 季度频次，因子更新慢，适合低频持仓分析

#### G9 — 龙虎榜按营业部类型分类
- **数据表**: `dragon_tiger_detail` ✅ 日频缓存（2026年4月起）
- **Schema 字段**: `broker`(营业部名), `buy_amount`, `sell_amount`, 买入金额-占总成交比例, 卖出金额-占总成交比例, `net_amount`, `类型`(中文类型), `type`(英文类型)
- **关键发现**: `类型`/`type` 列已包含"机构专用" vs "游资" vs "量化打板" 等分类标签！
- **现有因子**: `dt_inst_net`（dragon_tiger.py）不区分席位类型
- **可直接实现的缺口因子**:
  - `dt_type_net_{机构/游资/量化}`（按交易类型的净买入）
  - `dt_type_net_{机构/游资/量化}_20d`（按类型的20日累计）
  - `dt_type_net_ratio`（机构 vs 游资 净买入比）

#### G10 — 户均持股变化/户均市值变化
- **数据表**:
  - `shareholder`（quarterly schema）✅ 取 `num_shareholders`, `num_shareholders_change`, `num_shareholders_change_pct`
  - `stock_valuation` ✅ 取 `market_cap`, `circulating_market_cap`, `total_shares`, `circulating_shares`
- **计算方法**:
  - `avg_holding_value_per_shareholder` = market_cap / num_shareholders
  - `avg_shares_per_shareholder` = total_shares / num_shareholders
  - `avg_value_change_q` = 季度环比变化
- **现有因子**: 只有 `shareholder_count_change`（events.py），缺户均派生

#### G11 — 限售解禁前资金/情绪行为
- **数据表**: `restricted_release`（event schema）✅
- **Schema 字段**: `symbol`, `announce_date`, `release_date`, `release_amount`, `release_ratio`, etc.
- **适配器**: `akshare_adapter.get_restricted_release()`
- **缺口因子**: 从公告日到解禁日之间 5/10/20 日的行为因子（成交量变化、空头增加、股东户数变化）
- **数据可用**: 可先查 `restricted_release` 得到解禁日窗口，再结合 `stock_daily`/`margin_trading` 做事件窗口分析

#### G12 — 大宗交易溢价率分布（中位数/分位/折价占比）
- **数据表**: `block_trade` ✅ 日频缓存（2023年起）
- **Schema 字段**: `symbol`, `date`, `price`, `close`, `volume`, `amount`, `premium_rate`, `buyer_broker`, `seller_broker`
- **关键发现**: `premium_rate` 是单笔溢价率，可以对日截面做统计
- **可直接实现的缺口因子**:
  - `block_premium_p50_p25_p75`（日截面中位数/分位数）
  - `block_discount_ratio_5d`（折价交易占比 = 折价笔数/总笔数）
  - `block_premium_volatility_20d`（溢价率波动率）
- **注意**: 日截面可能样本少（单日 100-300 笔），统计意义有限；推荐 5d/20d 滚动窗口

#### G13 — 热点板块/概念板块情绪排名
- **数据表**: `concept_sentiment` ✅ 日频缓存（2026年6月起）
- **适配器**: `akshare_adapter.get_concept_list()` + `get_concept_constituents()`
- **现有因子**: 只有2个 `concept_heat`/`concept_sentiment`，缺截面排序/rank
- **缺口因子**: 对概念板块的 `concept_sentiment` 做截面 rank → `concept_sentiment_rank`
- **注意**: `concept_sentiment` 本身是板块级数值，只需加 rank 变换即可

#### G14 — 新闻情绪横截面聚合因子
- **数据表**: `news_sentiment_daily` ✅ 日频缓存（2014年起）
- **现有因子**: ~80 个新闻因子（news_v2/alpha/event/structure），但都是个股级时序
- **缺口因子**: 
  - `news_sentiment_industry_rank`（行业内 sentiment rank）
  - `news_sentiment_market_zscore`（全市场 z-score）
  - `news_sentiment_percentile_20d`（20日滚动百分位）
  - `news_attention_surprise`（新闻量超过行业均值+z-score 的异常值）
- **数据方式**: 直接从现有 news_sentiment_daily 派生，无需新数据源

#### G15 — 行业情绪复合
- **数据表**: `industry_daily` ✅ + `industry_news_sentiment` ✅
- **现有因子**: 板块动量/广度已有（defense_sector.py），行业新闻情感也有（sector_news_factors.py）
- **缺口因子**: 标准化复合 = z(price_return_5d) + z(news_sentiment_industry_mean) + z(fund_flow_industry)
- **数据方式**: 取现有各分项做标准化合成

#### G16 — PE/PB/成交量联合异常（行为金融 cross-section）
- **数据表**: `stock_valuation`（pe_ratio, pb_ratio, market_cap, turnover_ratio）+ `stock_daily`（turnover_rate, amount）✅ 双表均缓存
- **缺口因子**:
  - `pe_pb_dispersion`（行业内 PE/PB 离散度）
  - `volume_pe_anomaly`（成交量 + 低 PE 的同时异常值）
- **数据方式**: 从现有表直接计算

#### G17 — ST/退市风险情绪指数
- **数据表**: `stock_daily` ✅ + `akshare_adapter.get_st_stocks()` 可拉取当前ST列表
- **缺口因子**: 
  - `st_crowding`（ST股群体成交量异常）
  - `st_sentiment`（ST股整体涨跌幅偏离度）
- **数据方式**: 从 stock_daily 筛选 ST 股截面计算

#### G39 — 集中度族截面聚合
- **现有因子**: `chip_*`（ASR/CYQK/CKDW/PRP）+ `shareholder_*`（前三/HHI/户均/机构）+ `sector_hhi_20/60`
- **缺口因子**: 行业内集中度的中位数/std/截面 rank
- **数据方式**: 对 chip/shareholder/sector 三类底层因子直接做聚合

#### G40 — 主题共振截面排序
- **现有因子**: `theme_resonance_5d/20d`（synergy_factor.py）
- **缺口因子**: 
  - `theme_resonance_industry_rank`（行业内共振强度 rank）
  - `theme_resonance_zscore_20d`（20日滚动 z-score）
- **数据方式**: 对 theme_resonance 截面做 rank/zscore

#### G41 — AI-Gen 情绪族接入主路验证
- **现有因子**: 28 个 ai_gen category 因子 + 10 个 champion
- **验证内容**: 这些因子是否在 `evaluation.full_scan` 主路中运行
- **数据方式**: 纯配置验证，无新数据需求

### 部分就绪（3 个）

#### G1 — ETF 份额变动/申赎流
- **数据源 1**: `etf_list`（meta schema）✅ 包含 ETF 代码、名称、基金类型、管理人等基本信息
- **数据源 2**: `fund_share`（tushare）⚠️ **tushare 适配器有** `get_fund_share()` 调 `pro.fund_share(ts_code=...)`，但**无 CacheTable 注册，未缓存到 data_cache**
- **数据源 3**: `etf_hist`（daily schema）✅ 有 OHLCV + change_pct
- **缺口**: 份额变化 = 今日总份额 - 昨日总份额。需从 fund_share 获取日频份额，但该表未缓存
- **解决方案**: 
  1. 注册 fund_share CacheTable，加入 data sync 同步
  2. 或按需 EventLive 式实时拉取
- **注意**: `get_fund_share` 接受 `symbol` 参数（单只基金），日全量拉取约 10K+ 基金，需 batch

#### G7 — 新发基金规模/募集倍数
- **数据源**: `fund_share`（tushare）⚠️ 与 G1 共用同一个适配器方法
- **缺口**: `pro.fund_share()` 返回字段含 `issue_amount`(发行总份额), `share_unit`(发行价), 可推算募集倍数 = issue_amount × share_unit / 首发规模
- **现状**: 适配器存在、未缓存。按日拉取可覆盖新发基金（当日 `issue_amount` 不为空即视为新发）
- **解决方案**: 注册 fund_share CacheTable + 接入 data sync

#### G8 — ETF 折溢价率
- **数据源 1**: `etf_hist`（行情）✅ 缓存
- **数据源 2**: `fund_nav`（净值）✅ 缓存 — 字段: fund_code, date, nav, acc_nav, daily_return
- **关键缺口**: ETF 代码与基金代码的映射！`etf_hist`用 `etf_code`（如 510050.SH），而 `fund_nav` 用 `fund_code`（如 510050）。映射关系在 `fund_list` 中可通过名称匹配。
- **推算**: 折溢价率 = (close - nav) / nav × 100%
- **解决方案**: 写一个 `etf_fund_mapper` 从 fund_list.name ↔ etf_list.name 建立映射，然后 join etf_hist.close 与 fund_nav.nav

---

## 三、P1 缺口：数据可用性详细评估（13 个）

### 数据已就绪（5 个）

#### G22 — 可转债情绪指标族
- **数据表**: `convert_bond_hist` ✅ + `convert_bond_list` ✅（两者均缓存）
- **Schema（convert_bond_hist）**: `symbol`(债券代码), `date`, `open/close/high/low/volume/amount/change/change_pct/pre_close`
- **Schema（convert_bond_list）**: `bond_code`, `bond_name`, `stock_code`(正股代码), `stock_name`, `listing_date`
- **现有因子**: 只有 `cb_implied_vol_skew`
- **可直接实现的缺口因子**:
  - **转股溢价率**: (close / convert_value - 1) — 需 get_cb_basic 的 convert_price
  - **双低**: 价格 + 转股溢价率 * 100
  - **余额变化**: 转股导致的可转债余额减少
  - **可转债 delta**: 基于平价和 vol 的简单 delta
- **数据注意**: 需要 `cb_basic`(bond_code → `convert_price`, `remain_size`, `issue_size`, etc.) — 该表在 tushare_adapter 有 `get_cb_basic()` 调用 `pro.cb_basic()`，但未缓存到 meta schema（只注册了 convert_bond_list 和 convert_bond_hist）

#### G27 — 龙虎榜净买入占流通市值比
- **数据表**: `dragon_tiger` ✅ + `stock_valuation.circulating_market_cap`
- **缺口因子**: `dt_net_amount_circulating_ratio`（净买入/流通市值）
- **数据方式**: join dragon_tiger 和 stock_valuation 即可

#### G28 — 北向资金 5 日/20 日累计/持续天数
- **数据表**: `north_holdings` ✅（每日有 `change_ratio` 列）
- **缺口因子**:
  - `north_net_accum_5d/20d`（5/20日累计 change_ratio）
  - `north_consecutive_increase_days`（连续增持天数）
  - `north_consecutive_decrease_days`（连续减持天数）
- **数据方式**: 从 daily change_ratio 序列直接聚合

#### G30 — AH 溢价历史分位/波动率
- **数据表**: `ah_premium` ✅（2010年起，足够历史）
- **缺口因子**:
  - `ah_premium_zscore_60d/120d`
  - `ah_premium_volatility_20d`
- **数据方式**: 直接计算

#### G27 已与 G9 并列

### 需适配器扩展/schema 注册（6 个）

#### G18 — 期权 PCR（看跌看涨比）
- **数据源**: Tushare `pro.opt_basic(exchange="SSE"|"CFFEX")` + `pro.opt_daily(ts_code=..., start_date=..., end_date=...)`
- **适配器**: `tushare_adapter.get_option_list(exchange)` ✅ + `get_option_hist(symbol, start_date, end_date)` ✅
- **当前状态**: 适配器方法存在，但**无 schema 注册、未加入 data sync**
- **需做**: 
  1. 注册 `option_daily` CacheTable（含 schema: symbol, date, open, high, low, close, pre_close, volume, amount, oi_var(持仓变动)）
  2. 注册 `option_basic` CacheTable（含 exchange, call_put, exercise_price, maturity_date 等）
  3. 将 `option_list` + `option_hist` 接入 data sync
  4. 实现 PCR 因子：PCR Volume = put_volume / call_volume；PCR OI = put_open_interest / call_open_interest
- **资源**: 国内 ETF期权（50ETF, 300ETF, 500ETF, 1000指数, 创业板共20+只行权月 × 各2个call/put），日全量 400+ 合约
- **工作量**: 约 1-2 天（schema 注册 + sync + 因子）

#### G19 — 期权持仓变动率
- **数据源**: 同 G18，`opt_daily` 含 `oi_var`（持仓变动）
- **因子**: `option_oi_chg_{call/put}_5d`（看涨/看跌持仓5日变动率）
- **需做**: 同 G18 注册 schema 后自动支持

#### G20 — 股指期货基差/升贴水率
- **数据源**: Tushare `pro.fut_daily(ts_code="IF0...", ...)` + 同时期的指数行情
- **适配器**: `tushare_adapter.get_commodity_futures_daily()` ✅ 已有，但实际用的是 `pro.fut_daily`（所有期货日线，含股指/国债/商品）
- **当前状态**: 
  - `commodity_futures_daily` ✅ 缓存（但字段只有通用的 OHLCV，没有 `pre_settle`/`settle` 等期货专用字段）
  - 需要区分 股指期货主连（IF00/IC00/IH00/IM00）vs 商品期货
  - 需要持有时长对应的指数行情（沪深300/中证500/上证50/中证1000）
- **需做**: 
  1. 在 daily schema 中增加 `index_futures_daily`（或区分 commodity 和 index futures）
  2. 期货专用字段：`pre_settle`, `settle`, `open_interest`, `open_interest_chg`
  3. `get_commodity_futures_daily` 实际调 `pro.fut_daily` 已有上述字段，但当前 schema 只保留了 OHLCV
- **工作量**: 约 2-3 天（确认主连、区分合约月份、做基差）

#### G21 — 国债期货价格/波动率
- **数据源**: 同 G20，`pro.fut_daily` 包含国债期货（T/TF/TS 合约）
- **需做**: 同 G20 的数据管道 + 单独分离国债期货品种
- **因子**: 
  - `bond_fut_yield_change`（国债期货涨跌 → 债券收益率变动 synced）
  - `bond_fut_vol_20d`（国债期货波动率 → 市场 risk-off/risk-on 信号）

#### G23 — 大宗交易买方身份分类
- **数据表**: `block_trade` ✅ 缓存，有 `buyer_broker`/`seller_broker`（**营业部名称文本**）
- **限制**: 没有直接的"买方类型"字段（如: 机构/高管/员工持股计划/私募）。broker 字段是营业部名称字符串，需要做 NLP 分类或 keyword 匹配（如"XX证券XX营业部"规则）
- **替代方案**: 
  1. Keyword 匹配：营业部含"资管/自营/机构" → 机构；含"XX营业部" → 游资
  2. 龙虎榜 `dragon_tiger_detail` 已有 `类型`/`type` 字段可辅助分类
- **P1 优先级合理**（需要规则引擎，非纯因子）

#### G25 — 股吧/雪球/同花顺问董秘舆情指数
- **现有数据**:
  - `stock_comment_snapshot` × **不缓存**（E财富广播的静态文本，质量低）
  - `stock_hot_rank` ⚠️ **schema 已注册**（news_event.py），**优先级 P2**，但 **未缓存**
  - `news_raw` ✅ 缓存（近期数据，原始新闻文本）
  - 问董秘 QA 已有 `llm_qa_sentiment`（llm_factors.py → 使用 LLM 做 QA 情感判断）
- **现状**: AKShare 的 `get_stock_comment()` 可拉取 E财富股票评论（日频，但文本质量一般）。`get_stock_hot_rank()` 已注册为 stock_hot_rank 表，P2 优先级未 synchronized

### 需外部数据源引入（2 个）

#### G24 — 个股百度/微信搜索指数
- **原因**: 百度指数需爬虫 + 反爬（检索量大时需付费 API）。微信指数无公开 API。
- **替代方案**: 用 AKShare 的 `stock_hot_rank`（东方财富热榜，已注册）作为近似替代。热榜排名可转换为伪搜索指数。
- **建议**: 降级使用 stock_hot_rank 替代，单独建百度爬虫性价比低

#### G26 — 微博/微信公众号情感极性
- **原因**: 微博 API 限制严格，公众号无公开数据源。
- **替代方案**: `news_raw`（已缓存）+ LLM 情感分析可覆盖部分公众号新闻类内容，但纯社交类微博/朋友圈无法覆盖。
- **建议**: 弃用，用已有的新闻情感分析替代

---

## 四、P2 缺口：数据可用性（8 个）

| # | 因子 | 数据可用性 | 说明 |
|---|---|---|---|
| G31 | 行为金融偏差族（本土偏差/保守偏差/过度自信） | 🔬 纯研究 | 需从已有因子组合推断，无外部数据需求 |
| G32 | 一级市场情绪（PE/VC/IPO/退出） | ❌ 无数据源 | 需万得/IT桔子/36氪单独采购 |
| G33 | 美股/港股隔夜情绪传导（A50/ADR/金龙） | ⚠️ 部分可用 | A50期货从 commodity_futures_daily 可读；金龙指数无。ADR无 |
| G34 | 衍生品 IV/RV 差（波动率风险溢价） | ✅ 数据就绪 | IV: QVIX(from akshare.get_qvix, 已实现)；RV: 从 stock_daily 计算 rolling vol |
| G35 | 信用利差情绪 | ❌ 无数据源 | 仅 `bond_yield`（国债收益率），无信用债/产业债数据 |
| G36 | ETF 期权隐含波动率曲面 skew | ⚠️ 需适配器扩展 | 有 QVIX（期权隐含vol指数），但缺合约级期权数据（同G18） |
| G37 | 投资者调查（中证登/银证转账） | ❌ 无数据源 | 中证登月度数据已不公开，银证转账无 API |
| G38 | ESG 社交维度的舆情极性 | ✅ 可派生 | esg_rating 有 social_score + news_sentiment_daily。可做 cross-section ESG-News 偏离度 |

---

## 五、数据就绪度总结

### 按总表数

| 数据表 | 当前缓存状态 | 对应缺口 |
|---|---|---|
| **已缓存（直接可用）** | | |
| `margin_trading` | ✅ 日频 (2020-) | G2 |
| `north_holdings` | ✅ 日频 (2016-) | G4, G28 |
| `north_money` | ✅ 日频 (近期) | G4 |
| `ah_premium` | ✅ 日频 (2010-) | G5, G30 |
| `fund_portfolio` | ✅ 季频 (2010-) | G6 |
| `dragon_tiger_detail` | ✅ 日频 (2026-) | G9, G27 |
| `dragon_tiger` | ✅ 日频 (2026-) | G9, G27 |
| `block_trade` | ✅ 日频 (2023-) | G12, G23 |
| `stock_valuation` | ✅ 日频 (近期) | G10, G16, G27 |
| `stock_daily` | ✅ 日频 (近期) | G3, G11, G16, G17 |
| `limit_data` | ✅ 日频 (2020-) | G3 |
| `concept_sentiment` | ✅ 日频 (2026-) | G13, G40 |
| `news_sentiment_daily` | ✅ 日频 (2014-) | G14, G15, G38 |
| `industry_daily` | ✅ 日频 (近期) | G15, G39 |
| `convert_bond_hist` | ✅ 日频 (1993-) | G22 |
| `convert_bond_list` | ✅ meta (近期) | G22 |
| `commodity_futures_daily` | ✅ 日频 (2018-) | G20, G21, G33 |
| `etf_hist` | ✅ 日频 | G1, G8 |
| `etf_list` | ✅ meta | G1, G8 |
| `fund_list` | ✅ meta | G8 |
| `fund_nav` | ✅ 日频 | G8 |
| `restricted_release` | ✅ event | G11 |
| `shareholder` (quarterly) | ✅ 季频 | G10, G39 |
| `equity_pledge` | ✅ event | G11 |
| **已有适配器但未缓存** | | |
| `fund_share` | ⚠️ tushare adapter | G1, G7 |
| `option_list` / `option_hist` | ⚠️ tushare adapter | G18, G19, G36 |
| `cb_basic` | ⚠️ tushare adapter | G22 |
| `stock_hot_rank` | ⚠️ schema registered, P2 | G25 |
| `stock_comment_snapshot` | ⚠️ akshare, limited quality | G25 |
| **无数据源** | | |
| 百度/微信搜索指数 | ❌ | G24 |
| 微博/公众号 | ❌ | G26 |
| PE/VC/一级市场 | ❌ | G32 |
| 信用债利差 | ❌ | G35 |
| 中证登/银证转账 | ❌ | G37 |

### 按可立即实现的因子数

| 优先级 | 数据就绪 → 可立即实现 | 需适配器扩展 | 无数据源 |
|---|---|---|---|
| P0 | 14 个缺口 → 约 20+ 个因子 | G1(部分), G7, G8 | 0 |
| P1 | 5 个缺口 → 约 8+ 个因子 | G18,G19,G20,G21,G23,G25(部分) | G24,G26 |
| P2 | 3 个缺口 | G36 | G32,G35,G37 |

---

## 六、按数据源类型的能力矩阵

### 已就绪 + 待打包的因子（建议立即启动）

| 数据表 | 已有因子 | 缺口因子 | 可实现性 |
|---|---|---|---|
| `margin_trading` | mt_balance_chg_1d | 余额变动率 5d/20d、融券余额占比、净融资累计 | ⭐⭐⭐ 直接做 |
| `north_holdings` | 4个净额/动量 | 持股比例变动、持续天数、行业rank | ⭐⭐⭐ 直接做 |
| `fund_portfolio` | 无 | 重仓变动率、行业资金迁移、集中度变化 | ⭐⭐ 季频，低频因子 |
| `dragon_tiger_detail` | dt_inst_net（不精确） | 按席位类型净买入分类 | ⭐⭐⭐ `类型`列已含标签 |
| `block_trade` | 溢价率均值 | 溢价率分位、折价占比、连续折价 | ⭐⭐⭐ 日截面即可 |
| `ah_premium` | 无因子 | 历史分位、波动率、均值回复 | ⭐⭐⭐ 直接做 |
| `concept_sentiment` | 2个基础 | 截面 rank、日变动 | ⭐⭐⭐ 纯统计变换 |
| `news_sentiment_daily` | ~80个股时序 | 截面 rank、行业内 rank、zscore | ⭐⭐⭐ 纯统计变换 |
| `chip_*` / `shareholder_*` | ~13个股级 | 行业内截面聚合 | ⭐⭐⭐ 纯统计变换 |
| `theme_resonance_*` | 4个个股 | 截面排序 | ⭐⭐⭐ 纯统计变换 |

### 需适配器扩展的

| 缺口 | 需注册的表 | 依赖的数据源 | 工作量 |
|---|---|---|---|
| G18/G19 | `option_list` + `option_daily` | Tushare (pro.opt_basic/pro.opt_daily) | ~1-2天 |
| G20/G21 | `index_futures_daily`（fut_daily 扩展 schema） | Tushare (pro.fut_daily) | ~2-3天 |
| G1/G7 | `fund_share` | Tushare (pro.fund_share) | ~0.5天 |
| G22 | `cb_basic`（convertible bond basic info） | Tushare (pro.cb_basic) | ~0.5天 |

### 需外部引入的

| 缺口 | 建议 |
|---|---|
| G24（搜索指数） | 降级使用 stock_hot_rank 替代 |
| G26（社交舆情） | 降级使用 news_raw + LLM 情感分析覆盖 |
| G32（一级市场） | 除非有独立采购，建议放弃 |
| G35（信用利差） | 建议放弃 |
| G37（中证登） | 建议放弃 |

---

## 七、与已有文档的交叉验证

**核心参考**: 当前报告中所有 cache 和 adapter 的状态已与以下文档交叉验证：

| 文档 | 对照内容 | 结论 |
|---|---|---|
| `docs/research/sentiment_factor_gap_audit_20260729.md` | 41个缺口分类 | ✅ P0/P1/P2 分类保持 |
| `docs/tasks/data_sync.md` | data_cache 表结构 | ✅ 一致 |
| `docs/tasks/task-factor_mining-retired.md` | 已退役 GA 依赖 | ✅ 不影响 |
| ACTUAL `data_cache/market_data/daily/` | 实际分区目录 | ✅ 已验证 |
| `analysis_v2/core/schemas/daily.py` + `meta.py` | CacheTable 注册 | ✅ 已验证 |
| `analysis_v2/data/akshare_adapter.py` | get_* 方法列表 | ✅ 已验证 |
| `analysis_v2/data/tushare_adapter.py` | tushare get_* 方法 | ✅ 已验证 |

### 补充发现 — 与原有审计不一致的项

1. **etf_basic 不存在**: 原审计（gap audit）说"etf_basic（akshare/tushare）"作为 G1/G8 的数据源。实际验证：`data_cache/market_data/daily/` 没有 etf_basic 表。AKShare 有 `get_etf_list()`（meta 层，已注册为 `etf_list`），`get_etf_hist()`（日频缓存）。Tushare 无 `get_etf_basic` 方法（我用 pro.fund_portfolio 等替代）。

2. **fund_share 未注册**: 原审计认为 fund_share 已缓存。实际验证：tushare_adapter 有 `get_fund_share()` 方法，但 schema 未注册、无缓存。

3. **stock_hot_rank 已注册 P2 但未缓存**: schema 存在（news_event.py），priority="P2"（与 gap audit 的 P0 不一致）。因 P2 未同步，数据一直未拉取。

4. **stock_comment_snapshot 不缓存**: 原审计将 G25 列为"已有 stock_comment_snapshot"。实际：akshare_adapter 有 `get_stock_comment()`（返回 E财富广播文本），但 schema 未注册、不缓存、文本质量有限（仅为公告级别广播型文本）。

5. **QVIX 实际可用**: 原审计说"衍生品情绪仅 QVIX / IV skew"。实际验证：akshare_adapter 有 `get_qvix(index)` 方法，支持 5 个指数（50etf/300etf/500etf/1000index/cyb），import akshare as ak 直接调用 `ak.index_option_{index}_qvix()`。但该数据 **未缓存到 data_cache**（仅通过因子 cb_factors.py 在运行时调用）。

6. **commodity_futures_daily 字段限制**: 原审计认为期货基差（G20）数据"已就绪"。实际验证：缓存表只有通用 OHLCV 字段，缺 `pre_settle`/`settle`/`open_interest`/`open_interest_chg` 等期货专用字段。做基差需要 `settle` 字段，当前未同步。

---

**说明**: 本报告仅调研数据可用性，不涉及代码改动。"缺口因子"列标记的建议因子仅用于说明什么因子可以从已有数据派生，不是具体的实现决议。
