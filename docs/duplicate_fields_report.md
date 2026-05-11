# 字段重复与无价值数据报告

## 目录
- [A. 跨表重复字段](#a-跨表重复字段)
- [B. 无价值字段（永远为空）](#b-无价值字段永远为空)
- [C. 类型不一致](#c-类型不一致)
- [D. 列名别名不统一](#d-列名别名不统一)
- [E. 处理建议](#e-处理建议)

---

## A. 跨表重复字段

### A1. OHLCV 基础行情字段（正常重复）

| 字段 | 出现表数 | 出现表 |
|------|---------|--------|
| **open** | 12 | stock_daily, index_daily, industry_daily, stock_minute, index_minute, etf_hist, convert_bond_hist, stock_weekly, stock_monthly, index_weekly, index_monthly, index_spot |
| **high** | 12 | 同上 |
| **low** | 12 | 同上 |
| **close** | 14 | 同上 + market_spot, below_net_asset_stat |
| **volume** | 15 | 同上 + market_spot, call_auction, block_trade |
| **amount** | 16 | 同上 + block_deal_summary |

**判定**: ✅ 正常，按不同的标的（个股/指数/行业/ETF）和频率（日/周/月/分钟）自然出现。

### A2. 估值/市值字段（跨表冗余）

| 字段 | 出现表 | 判定 |
|------|--------|------|
| **pe_ratio** | stock_valuation, market_spot | ✅ 不同场景 |
| **pb_ratio** | stock_valuation, market_spot, below_net_asset_stat | ✅ 不同场景 |
| **market_cap** | stock_valuation, market_spot, shareholder_data | ✅ 不同场景 |
| **circulating_market_cap** | stock_valuation, market_spot | ✅ 不同场景 |
| **turnover_rate** | stock_daily, market_spot, limit_data, limit_up_pool, limit_down_pool | ✅ 不同场景 |
| **change_pct** | industry_daily, market_spot, stock_hot_rank, below_net_asset_stat, market_anomalies, technical_ranking, index_spot | ✅ 不同场景 |
| **float_mkt_cap** | limit_data, limit_up_pool | ⚠️ 同一件事，建议统一 |

### A3. 财务字段同名不同口径（⚠️ 需注意）

| 字段 | 表1 | 表2 | 表3 | 问题 |
|------|-----|-----|-----|------|
| **eps** | performance_express(报告期) | finance_indicators(TTM/加权) | financial_income(基本EPS) | 口径不同，不能直接比较 |
| **net_profit** | performance_express | finance_indicators | financial_income, goodwill | 同上 |
| **roe** | performance_express(加权) | finance_indicators(摊薄/ROEJQ) | — | 同上 |
| **revenue** | finance_indicators | financial_income(operating_revenue) | — | 口径不同 |

### A4. 字段命名不一致（❌ 需要对齐）

| 问题 | 详情 | 建议 |
|------|------|------|
| `_source` vs `source` | 8 张表用 `_source`，esg_rating 用 `source` | 统一为 `_source` |
| `first_time/last_time` vs `first_limit_time/last_limit_time` | limit_data 用 `first_time`，limit_up_pool 用 `first_limit_time` | 统一为 `first_limit_time` |
| `net_inflow_super` vs `super_large_net_inflow` | JQ adapter 映射列名为 `net_inflow_super`，但 schema 定义 `super_large_net_inflow` | JQ 输出端需要转换 |
| `net_profit_parent` vs `adjuested_net_profit` | TS 的 `deduct_parent_netprofit` 映射到 `adjusted_net_profit`，而 AK 的 `PARENT_NETPROFIT` 映射到 `net_profit_parent` | 两个字段不同 |

### A5. 相同字段名、不同实体含义（⚠️ 使用时注意）

| 字段 | 含义1 | 含义2 | 含义3 |
|------|-------|-------|-------|
| **name** | stock_info.name（股票名） | etf_list.name（ETF名） | limit_up_pool.name（个股名） |
| **change** | index_spot.change（指数涨跌点） | top_shareholders.change（持股变动） | — |
| **holding_shares** | top_shareholders（绝对股数） | fund_portfolio（基金持仓股数） | — |
| **premium_rate** | block_trade（大宗折溢价） | ah_premium（AH溢价率） | convert_bond_hist（转债溢价率） |

---

## B. 无价值字段（永远为空）

### B1. 整表无数据源（14 张表）

以下表在 schema 中完整定义，但**所有 adapter 实现均为空 DataFrame**：

| # | 表名 | 字段数 | 定义位置 | 影响 |
|---|------|--------|---------|------|
| 1 | **stock_hot_rank** | 5 | daily.py | 热度排名 |
| 2 | **stock_comment** | 6 | daily.py | 个股点评 |
| 3 | **new_high_low_stat** | 4 | daily.py | 创新高新低 |
| 4 | **below_net_asset_stat** | 5 | daily.py | 破净统计 |
| 5 | **market_anomalies** | 6 | daily.py | 市场异动 |
| 6 | **technical_ranking** | 5 | daily.py | 技术排名 |
| 7 | **peer_comparison** | 7 | daily.py | 同业对比 |
| 8 | **esg_rating** | 6 | daily.py | ESG 评级 |
| 9 | **dividend_plan** | 7 | event.py | 分红预案 |
| 10 | **management_holdings** | 5 | event.py | 管理层持股 |
| 11 | **share_structure** | 4 | event.py | 股本结构 |
| 12 | **fund_portfolio** | 5 | meta.py | 基金持仓 |
| 13 | **lof_list** | 5 | meta.py | LOF列表 |
| 14 | **news_sources / news_data** | 8+5 | meta.py | 新闻数据 |

**合计**: 14 张表，约 **78 个字段** 全部为空。

### B2. 特定数据源返回空的字段

| 表 | 字段 | 缺失源 | 原因 |
|----|------|--------|------|
| stock_valuation | **pb_ratio** | BaoStock | API 返回错误码 10004012 |
| stock_valuation | **pcf_ratio** | BaoStock | 同上 |
| stock_valuation | **peg_ratio** | EastMoney, Tushare, BaoStock, JoinQuant | 仅 AKShare 有 |
| stock_valuation | **total_shares** | BaoStock, Tushare | BS 不支持，TS 不请求 |
| stock_valuation | **circulating_shares** | BaoStock, Tushare | 同上 |
| bond_yield | **yield_1y, yield_5y, yield_30y** | AKShare | AK 只返回 yield_10y（上游有但未映射到 schema 字段） |
| north_money | **north_net_inflow, south_net_inflow** | Tushare | TS 只合并返回 net_inflow |
| financial_income | **interest_expense, interest_income, non_operating_income, non_operating_expense, fair_value_change_income, asset_impairment_loss, minority_interest** | Tushare | TS 的 `_INCOME_COL_MAP` 不包含这些字段 |
| financial_balance | **capital_reserve, surplus_reserve, undistributed_profit, notes_receivable, prepayments, other_equity_instruments, construction_in_progress** | Tushare | TS 的 `_BALANCE_COL_MAP` 不包含这些字段 |
| financial_cashflow | **employee_cash, tax_cash** | Tushare | TS 的 `_CASHFLOW_COL_MAP` 不包含 |
| finance_indicators | **eps_weighted, eps_adjusted, eps_deducted, eps_kc, eps_diluted, eps_yoy** | Tushare, BaoStock, JoinQuant | 大部分源不提供这些 EPS 变体 |
| call_auction | **全部字段** | AK, EM, TS, JQ | 所有源都不支持集合竞价 |

---

## C. 类型不一致

### C1. volume 字段类型不一致

| 位置 | 定义类型 | 实际类型 |
|------|---------|---------|
| `core/field_mapping.py` FIELD_TYPES | **int64** | — |
| 所有 schema 定义（stock_daily 等） | **float64** | — |
| AKShare adapter 输出 | int64 | — |
| Tushare adapter 输出 | int64 | — |
| BaoStock adapter 输出 | int64 | — |

**影响**: schema 写入 Parquet 时会转为 float64，读取时 get_ddl 也是 float64。虽然 Python 中 int64 ↔ float64 隐式转换不丢精度，但 DuckDB 查询时可能产生类型不匹配警告。

### C2. int64 vs float64 在其他字段

以下字段在 schema 中定义类型与常见 adapter 输出不完全一致：

| schema 字段 | schema 类型 | 常见 adapter 输出 | 备注 |
|------------|-------------|-----------------|------|
| limit_times | int64 | int64 | ✅ 一致 |
| rank | int64 | int64 | ✅ 一致 |
| hot_rank | int64 | — | 无数据源 |
| num_analysts | int64 | float64 | ⚠️ TS 返回 float，schema 要求 int64 |

---

## D. 列名别名不统一

### D1. 同一 canonical 字段，不同 adapter 用不同 upstream 列名

| Canonical 字段 | Adapter | Upstream 列名（原始） |
|---------------|---------|-------------------|
| **super_large_net_inflow** | AKShare | `主力净流入-净额` / `net_inflow_super` |
|  | EastMoney | `超大单净流入-净额` |
|  | Tushare | `buy_elg_amount - sell_elg_amount`（计算得出） |
|  | JoinQuant | `net_amount_xl` → `net_inflow_super`（与 schema 列名不一致） |
| **operating_revenue** | AKShare(EM) | `OPERATE_INCOME` |
|  | Tushare | `revenue` |
|  | EastMoney | `营业收入` |
|  | BaoStock | `revenue` |
| **net_profit_parent** | AKShare(EM) | `PARENT_NETPROFIT` / `归属于母公司股东的净利润` |
|  | Tushare | `net_profit_parent` / `parent_netprofit` |
|  | EastMoney | `归属于母公司股东的净利润` |

### D2. adapter 间列名不一致可能导致的问题

1. **JoinQuant money_flow 列名不匹配**：JQ 输出 `net_inflow_super`，但 schema 定义 `super_large_net_inflow`，意味着 JoinQuant 的资金流数据无法正确写入 cache
2. **Tushare income 表合并**: TS 的 `operate_cost` 和 `cost` 都映射到 `operating_cost`，`basic_eps` 和 `eps` 都映射到 `eps`，说明上游列名不统一需要适配层清洗

---

## E. 处理建议

### E1. 立即可以做的

| 事项 | 操作 | 文件 |
|------|------|------|
| 标注 14 张无数据源的表 | 在 schema 定义中加 `# DEPRECATED: no data source` 注释 | daily.py, event.py, meta.py |
| 修复 JoinQuant money_flow 列名 | 在 `joinquant_adapter.py` 中加 rename: `net_inflow_super`→`super_large_net_inflow` | joinquant_adapter.py |
| 修复 bond_yield AKShare 映射 | AKShare `yield_cn_1y`→`yield_1y` 等字段对齐 schema | akshare_adapter.py |

### E2. 建议后续跟进

| 事项 | 说明 |
|------|------|
| 统一 `_source` 命名 | esg_rating.source → esg_rating._source |
| 统一 limit table 时间字段 | `first_time/last_time` → `first_limit_time/last_limit_time` |
| 清理 standalone 空实现 | 14 张空数据表的 adapter 方法全部统一返回 `pd.DataFrame()`，不要分散各处 |
| 数据源覆盖注册表 | 在 `core/schemas/base.py` 的 CacheTable 中加 `available_sources: list[str]` 字段 |

### E3. 不建议做的

| 事项 | 原因 |
|------|------|
| 删除空表的 schema 定义 | 可能以后有数据源接入，保留定义不影响使用 |
| 合并 stock_valuation + market_spot | 使用场景不同（历史 vs 实时），合并增加复杂度 |
| 大宽表合并所有字段 | 频率不同、空值爆炸，弊大于利 |

---

## 附录：统计摘要

| 指标 | 数值 |
|------|------|
| 总表数 | 92 |
| 总字段名（去重） | ~175 |
| 正常跨表重复字段 | ~15（OHLCV 为主） |
| 命名不一致 | 5 处 |
| 类型不一致 | 1 处（volume: int64 vs float64） |
| 整表无数据源 | 14 张（78 个字段） |
| 部分数据源缺失字段 | ~25 个 |
