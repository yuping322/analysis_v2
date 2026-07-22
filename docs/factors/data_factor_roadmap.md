# 数据与因子落地设计大全（Roadmap）

> 生成时间: 2026-07-22
> 数据源基准：akshare **1.18.64**（1095 函数，源码 fork: yuping322/akshare）
> 系统基准：`FactorRegistry` **1357** 因子 + 现有 `analysis_v2/data/` 适配器
>
> **两个角度**：
> - **数据角度**：akshare 提供哪些数据 → 能新建哪些因子
> - **因子角度**：系统缺哪些因子 → 数据可得性三分类（现有数据可建 / akshare有数据待接入 /
>   akshare也无数据）
> **原则**：无数据的因子沉淀成文档（后续补数据）或写样例占位；akshare 有数据的优先补
> adapter+sync 再建因子。

---

## 0. 一页速览

| 分类 | 含义 | 规模 | 动作 |
|------|------|:---:|------|
| **A** | 无需新数据，现有系统数据即可建 | ~6 项 | 直接写因子（部分待口径确认） |
| **B** | **akshare 有数据，但系统适配器未接入** | **~40 因子 / 9 数据域** | 补 adapter 方法 + sync 计划 → 再写因子 |
| **C** | akshare 也没有数据 | 4 类 | 沉淀文档 / 占位 stub / 换专业数据源 |

**核心结论**：此前多处标注"🔴 无数据源"的因子，**根因是系统适配器没接，而非 akshare 没有**。
akshare 的股东/分析师/关注度/股本变动/机构持股等数据域远比系统当前接入的丰富。
真正 akshare 也拿不到的只有：**专利、银行/保险/券商专用财报科目、个股期权IV（市场无此品种）、
ESG历史序列**。

---

## 1. akshare 数据资产 × 系统接入状态

> ✅=系统已接入并落盘；🟡=adapter 有封装但未纳入 sync 计划；⬜=akshare 有、系统完全未接入

### 1.1 已充分接入 ✅
| 数据域 | akshare 代表函数 | 系统落点 |
|--------|-----------------|----------|
| 日线行情/估值 | `stock_zh_a_hist`, `stock_a_pe_and_pb`(等) | `stock_daily`/`stock_valuation` |
| 个股资金流(净额) | `stock_individual_fund_flow` | `money_flow` |
| 龙虎榜/大宗 | `stock_lhb_stock_detail_em`, `stock_dzjy_*` | `dragon_tiger`/`block_trade` |
| 融资融券明细 | `stock_margin_detail_sse/szse` | margin（`mt_*` 因子） |
| 涨跌停池 | `stock_zt_pool_em`(等) | `limit_up/down_pool` |
| 千股千评/人气榜 | `stock_comment_em`, `stock_hot_rank_em` | news/sentiment |
| 高管增减持 | `stock_ggcg_em` | events |
| 行业/概念成分 | `stock_board_concept_cons_em` | industry |
| ESG 快照 | `stock_esg_*_sina`（5源） | 本轮已接（未 sync） |
| 指数期权 QVIX | `index_option_*_qvix` | 本轮已接（`qvix_300etf`） |

### 1.2 akshare 有、系统未接入 ⬜（**最大机会**）
| # | 数据域 | akshare 关键函数 | 可支撑因子（见 §3-B） |
|---|--------|-----------------|----------------------|
| B1 | **分析师一致预期** | `stock_profit_forecast_em`/`_ths`、`stock_rank_forecast_cninfo`、`stock_analyst_rank_em`、`stock_research_report_em`、`stock_institute_recommend` | 预期ROE/营收修正、一致预期PEG/PE/BM、目标价空间、覆盖/上调比例 |
| B2 | **股本变动** | `stock_share_change_cninfo`、`stock_zh_a_gbjg_em` | 净股票发行(金额)、复合股权发行、发行股本增长率、净回报率增发项 |
| B3 | **股东户数** | `stock_zh_a_gdhs`（明细 `_detail_em` 已部分用） | 流通股东户数、户均持股、户数变化、散户占比代理 |
| B4 | **十大(流通)股东** | `stock_gdfx_free_holding_*_em`、`stock_gdfx_holding_*_em` | Top3集中度、自由流通集中度、持股分散度、大股东增减 |
| B5 | **机构/基金持股** | `stock_institute_hold`、`stock_report_fund_hold`、`stock_fund_stock_holder` | 机构持股比例、机构持仓家数、基金持仓网络牵引 |
| B6 | **大单/主力资金** ✅已实现 | 修复 `get_money_flow` 的 `*_pct` 列过滤 bug（已有数据未生效） | 主动成交额净额比率、大单动向、DDX 系列 |
| B7 | **投资者关注/情绪明细** ⚠️部分实现 | 修复 `get_stock_comment` 的 symbol 参数 TypeError bug；`stock_hot_keyword_em` 等其余接口未核实暂不做 | 机构参与度、投资者关注指数（快照广播，非真实历史） |
| B8 | **行业估值** ✅已实现 | 改走 A 类：复用 `pe_ratio` + `get_industry_classification` | 行业相对估值、行业PE分位 |
| B9 | **北向个股持股明细** ❌不推进 | `stock_hsgt_hold_stock_em`、`stock_hsgt_individual_detail_em`（同类接口 `stock_hsgt_individual_em` 已确认 2024-08-16 停更，风险未消除前搁置） | 北向持股比例、北向交易行为、陆股通强度（增强现有 northbound） |

### 1.3 akshare 也没有 🔴（→ §4-C）
- **专利**（数量/权利要求/审查周期/寿命）：akshare 无任何 stock 专利函数
- **员工人数**：⚠️ 可能藏在 `stock_profile_cninfo`/`stock_ipo_summary_cninfo` 公司概况里，**需联网核实字段**
- **个股期权 IV**：中国无单只股票期权（仅 ETF/指数期权），非数据缺口而是市场结构；指数 QVIX 已接
- **银行/保险/券商专用财报**（NIM/综合成本率/赔付率等）：akshare 通用财报模板无这些行业科目
- **ESG 历史/碳排放明细**：仅当期快照

---

## 2. 数据角度：现有系统数据 → 还能建什么（A 类，无需新数据）

来自 `economic_completeness_audit.md`，本轮已实现 11 个；剩余待办：

| 因子 | 状态 | 说明 |
|------|:---:|------|
| net_payout_yield | ⏸ 待确认口径 | 分红收益率+回购强度−净股本增发比例代理 |
| QMJ（三分量经典版） | ⏸ 待确认加权 | 盈利/成长/安全，等权截面 z-score |
| sustainable_growth | ⏳ | ROE×留存率（留存率由现有分红因子近似） |
| Ichimoku/Donchian/Keltner 等技术通道 | ⏳ 可选 | 纯 OHLC，信息增量有限 |

---

## 3. 因子角度（B 类）：akshare 有数据、补接入后可建的因子

> 每项格式：**因子** ← 来源清单编号 | akshare 数据 | 需补的 adapter 方法

### B1 分析师一致预期（**信息增量最高，优先级最高**）
补 `get_analyst_forecast()` 真实落地（当前 `StorageDataSource` 是空桩，`commercial/` 层因子因此取不到值）：
- 预期ROE成长 / 预期ROE调整 / 预期营收修正 ← 预期成长 1-3
- 一致预期PEG / 一致预期ROE / 一致预期PE倒数 / 一致预期账面市值比 ← 基本面 36,64-66
- 分析师目标价隐含收益率 / 目标价上行空间 / 目标价调整动量 ← 情绪117 / 分析师4 / 技术105
- 分析师覆盖度 / 上调比例 / 评级改善 / 上下调比例差 ← 分析师 1,3,7,11
- 分析师预测加权盈余修正 / 覆盖率 ← 情绪 119,120
- **数据**：`stock_profit_forecast_em`(预期净利/EPS/评级)、`stock_rank_forecast_cninfo`(评级预测)、
  `stock_analyst_rank_em`(分析师排名)、`stock_research_report_em`(研报/目标价)、`stock_institute_recommend`(评级)
- **adapter**：实现 `get_analyst_forecast(symbol)` 返回 `eps_mean/roe_mean/target_price/num_analysts/rating`

### B2 股本变动
- 净股票发行(金额版) / 复合股权发行(精确) / 发行股本增长率 / 年度股权发行调整市值增长 ← 情绪52,53,69 / 基本面95,144
- 让 `mgmt_mispricing` 用真实增发金额替代对数股本代理；补 `net_payout_yield` 的增发项
- **数据**：`stock_share_change_cninfo`(股本变动明细)、`stock_zh_a_gbjg_em`(股本结构，已封装 `get_share_structure`)
- **adapter**：扩展 `get_share_structure` 或新增 `get_share_change()`；纳入 BULK sync

### B3 股东户数
- 流通股东户数 / 股东户均持股比例 / 股东户数变化率 ← 情绪109 / 基本面120
- **数据**：`stock_zh_a_gdhs`(全市场户数)、`stock_zh_a_gdhs_detail_em`(个股，已部分用)
- **adapter**：`get_shareholder_count()`；纳入 EVENT/BULK sync

### B4 十大(流通)股东集中度
- 流通股股权集中度Top3 / 前三大自由流通集中度 / 十大股东持股分散度std ← 基本面82,83 / 情绪118
- **数据**：`stock_gdfx_free_holding_detail_em`、`stock_gdfx_holding_detail_em`
- **adapter**：`get_top_holders(symbol)`

### B5 机构/基金持股
- 机构投资者持股比例 / 机构持仓家数 / 基金持仓网络牵引强度 ← 情绪86,101 / 技术126
- **数据**：`stock_institute_hold`、`stock_report_fund_hold`、`stock_fund_stock_holder`
- **adapter**：`get_institution_holdings(symbol)`

### B6 大单/主力资金 ✅ 已实现（发现是 adapter bug 而非缺数据）
- 主动成交额净额比率 / 大单动向 / 超大单占比 / 散户主导度 / 资金流综合得分
  ← 技术104 / 情绪1-4
- **复核发现**：`stock_individual_fund_flow`（已接入，`get_money_flow`）本身就返回
  `大单/超大单净流入-净占比` 等 DDX 风格分档比率字段，且
  `core/schemas/daily.py::MONEY_FLOW` 的 schema 也已声明这些 `*_pct` 列，
  `defense_fund_flow.py` 也已基于这些列注册了 `flow_net_pct`/`flow_super_ratio`/
  `flow_retail_dominance`/`flow_composite` 等因子 —— 但 `get_money_flow` 内部的
  `standard_cols` 列过滤在 `_to_numeric_cols` 之前就把所有 `*_pct` 列丢弃了，
  导致这些因子长期恒为 NaN。**未新增 adapter 方法**，只修复了这一处列过滤 bug
  （见 `akshare_adapter.py::get_money_flow`），即让已注册的 DDX 类因子重新生效。
  未再引入新 akshare 函数（`stock_fund_flow_big_deal` 等未联网核实的接口不再需要）。

### B7 投资者关注/情绪明细 ⚠️ 部分实现（机构参与度/关注指数已接，快照广播非真实历史）
- 机构参与度 / 投资者关注指数 ← 情绪72,104,114,83,86,101
- **复核发现**：`get_stock_comment()`（千股千评，已接入）本身就直接返回
  `机构参与度`/`关注指数`/`综合得分`/`目前排名`/`上升` 等字段，且发现
  `ak.stock_comment_em()` 真实签名**不接受 symbol 参数**——原 adapter 代码
  `ak.stock_comment_em(symbol=sym)` 每次带 symbol 调用都因 TypeError 被静默吞掉、
  恒返回空表（经本地 akshare 1.18.64 源码静态核实，非网络请求）。
  已修复：改为不带参数拉取全市场快照后本地按 symbol 过滤/规范列名。
- **限制**：`stock_comment_em()` 只返回"当前最新交易日"的全市场快照，无
  symbol/date 查询参数，无法回溯历史。已实现的
  `institution_participation_degree`/`stock_attention_index` 两个因子沿用
  `esg.py` 建立的"快照广播"模式（拉取一次最新截面值，广播到请求日期区间）——
  **不是真实历史时间序列**，仅可用于截面排序，不能用于时序回测。见
  `analysis_v2/factors/investor_attention.py` 模块 docstring。
  要变成真实可回测因子，需要新增一个不依赖 per-symbol 循环的全市场快照落盘
  handler（每日 sync 跑一次、逐日积累历史），当前未做（标准 CacheTable
  provider_method 模式假设 per-symbol 拉取，这里不适用，需要专门 handler，
  可参考 `fetcher.py::_fetch_north_money` 的单次调用写法）。
- **未接入**：相对新闻点击量 / 个股相对点击量 / 关注度校正预期收益
  （`stock_hot_keyword_em`、`stock_hot_search_baidu`、`stock_zh_vote_baidu`
  等接口本次未联网核实真实 schema，风险与 B9 类似，暂不实现，留待后续核实）

### B8 行业估值 ✅ 已实现（改走 A 类路径）
- 行业相对估值 / 行业PE分位 ← 派生
- 原计划数据：`stock_industry_pe_ratio_cninfo`（新 akshare 函数，未经网络验证 schema）
- **实际实现**：未新增 adapter，直接复用已注册且已验证的 `pe_ratio` 因子 +
  `get_industry_classification()`（申万一级），按日期×行业分组做中位数比值/
  截面分位排名 —— 规避新数据源 schema 无法在本沙箱联网核实的风险。
  见 `analysis_v2/factors/industry_relative_valuation.py`
  （`industry_relative_pe`、`industry_pe_percentile`）

### B9 北向个股持股明细（增强）—— ❌ 不再推进，已确认数据源停更
- 原计划：北向持股比例(个股) / 北向交易行为量化 / 陆股通净流入强度 ← 情绪95,99,100
- **数据**：`stock_hsgt_hold_stock_em`、`stock_hsgt_individual_detail_em`
- **结论（本次复核确认）**：`analysis_v2/data/*northbound*` 现有代码注释已注明
  akshare 个股层面北向持股接口 `stock_hsgt_individual_em` 自 2024-08-16 起
  停止更新（数据源侧停更，非本仓库 bug）。`stock_hsgt_hold_stock_em` /
  `stock_hsgt_individual_detail_em` 与其同属一类个股粒度北向持仓接口，
  未联网核实前不能排除同样受影响。在此数据源换源（如改用东方财富官方
  陆股通持股页或 Wind）之前，继续在此接口上扩展个股级北向因子价值有限——
  **不再纳入本轮实现范围**。若后续切换数据源，可重新评估此项。

---

## 4. 因子角度（C 类）：akshare 也无数据 → 沉淀 / 占位 / 换源

| 缺口因子 | 来源 | akshare 现状 | 建议 |
|----------|------|-------------|------|
| 创新研发强度及产出、专利寿命/权利要求/审查周期 | 成长39 / 基本面46,60,98,119 | **无** | 换 incoPat/智慧芽/国家知识产权局；先写 stub 占位 |
| 年度员工总数增长率、净员工流失率、人力资本效率 | 成长38 / 情绪78 / 效率21 | ⚠️ 或藏于公司概况 | **先联网核实 `stock_profile_cninfo` 是否含员工数**；有则升级为 B 类 |
| 银行NIM/存贷比/资本充足率、保险综合成本率/赔付率、券商经纪占比 | 基本面12-26 | **无行业科目** | 换 Wind/年报附注 NLP；先 stub |
| 公司治理评分、股东权利指数 | 基本面62,68 | 无直接评分 | 可用 B4/B5 股东数据 **自建代理**（董事会/集中度） |
| ESG 评级变动、碳排放强度 | ESG7,6 | 仅当期快照 | 需积累历史快照落盘；碳排放换专业源 |
| 日内已实现波动/偏度/路径、逐笔委托 | 波动19-22 / 情绪逐笔类 | 需分钟/level-2 | 同步 `stock_minute`（代码已存在 `intraday_*`） |

**占位 stub 策略**（对 C 类）：新建 `analysis_v2/factors/_stubs_pending_data.py`，每个无数据因子写成
返回空 Series 的骨架 + `detail` 注明"待 XX 数据源"，`category="pending_data"`，
**默认不注册**（gate 变量控制），仅作占位与文档索引，避免污染主 Registry。

---

## 5. 落地大全（分批执行）

### 批次 1（P0，信息增量最高）— 分析师一致预期
1. **数据**：`akshare_adapter.get_analyst_forecast()` 实现（`stock_profit_forecast_em` +
   `stock_research_report_em` 目标价 + `stock_rank_forecast_cninfo` 评级）→ router 注册 →
   BULK sync 计划新增 `analyst_forecast` 表（schema: symbol/eps_mean/roe_mean/target_price/
   num_analysts/rating/report_date）
2. **因子**：激活 `commercial/` 层已有的预期因子（`predicted_earnings_to_price_ratio` 等已注册但取不到值），
   补 目标价空间/覆盖/上调比例/评级改善（~12 因子）

### 批次 2（P1）— 股东/股本结构
1. **数据**：`get_share_change()`、`get_shareholder_count()`、`get_top_holders()`、
   `get_institution_holdings()` 四个 adapter + BULK sync
2. **因子**：净发行金额版/复合股权发行精确版、股东户数三因子、Top3集中度、机构持股比例/家数、
   治理集中度代理（~12 因子），并把 `mgmt_mispricing`/`net_payout_yield` 升级为真实金额口径

### 批次 3（P1）— 主力资金 & 关注度
1. **数据**：扩展 `get_money_flow` 大单分档、`get_stock_attention()`、`get_industry_valuation()`
2. **因子**：主动成交额净额比率、DDX 系列、关注度占比/相对点击、机构参与度、行业相对估值（~10 因子）

### 批次 4（P2）— A 类无需新数据的收尾
- net_payout_yield / QMJ（三分量）/ sustainable_growth（待你确认口径）
- 可选技术通道（Ichimoku/Donchian/Keltner）

### 批次 5（C 类）— 占位与换源
- 新建 `_stubs_pending_data.py` 占位专利/员工/行业专用财报/ESG变动因子
- 联网核实 `stock_profile_cninfo` 员工字段（若有则员工类因子升 B 类）

---

## 6. 优先级总结

| 优先级 | 内容 | 因子增量 | 前置工作 |
|:---:|------|:---:|------|
| **P0** | 分析师一致预期（批次1） | ~12 | 1 个 adapter + 1 sync 表 |
| **P1** | 股东/股本结构（批次2）+ 主力资金/关注度（批次3） | ~22 | 6-7 个 adapter + sync |
| **P2** | A 类收尾 + 技术通道（批次4） | ~5-8 | 无（现有数据） |
| **C** | 占位 stub + 换源调研（批次5） | 占位 | 文档 + 未来数据源 |

> 累计"眼前可做"（P0-P2）新增因子约 **40+**，其中 ~34 需先补 akshare adapter+sync，
> ~6-8 无需新数据可直接写。C 类沉淀为文档 + 可选占位 stub，等数据到位再激活。

---

## 附：akshare 未接入函数速查（供补 adapter 时对照）

```
分析师：stock_profit_forecast_em / stock_profit_forecast_ths / stock_rank_forecast_cninfo
        stock_analyst_rank_em / stock_analyst_detail_em / stock_research_report_em
        stock_institute_recommend / stock_institute_recommend_detail
股本  ：stock_share_change_cninfo / stock_zh_a_gbjg_em
户数  ：stock_zh_a_gdhs / stock_zh_a_gdhs_detail_em
股东  ：stock_gdfx_free_holding_detail_em / stock_gdfx_holding_detail_em
        stock_gdfx_free_holding_statistics_em / stock_circulate_stock_holder / stock_main_stock_holder
机构  ：stock_institute_hold / stock_institute_hold_detail / stock_report_fund_hold
        stock_report_fund_hold_detail / stock_fund_stock_holder
大单  ：stock_fund_flow_big_deal / stock_individual_fund_flow_rank / stock_main_fund_flow
关注  ：stock_hot_keyword_em / stock_hot_search_baidu / stock_zh_vote_baidu
        stock_comment_detail_scrd_desire_em / stock_comment_detail_zlkp_jgcyd_em / stock_comment_detail_zhpj_lspf_em
行业估值：stock_industry_pe_ratio_cninfo
北向  ：stock_hsgt_hold_stock_em / stock_hsgt_individual_detail_em / stock_hsgt_individual_em
公司  ：stock_profile_cninfo / stock_ipo_summary_cninfo（核实员工字段）
```
