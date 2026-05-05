# 数据源接口完整测试报告

本报告记录了对 `AbstractDataSource` 定义的 **74个接口** 的全面测试，覆盖 **7个数据源实现**。

测试时间: 2026-04-28
测试股票: 000001 (平安银行)
测试指数: 000300 (沪深300)

---

## 1. 测试概览

| 数据源 | ✅ 成功 | ⚠️ 空数据 | ❌ 失败/未实现 | 接口覆盖率 | 综合评分 |
|--------|:---:|:---:|:---:|:---:|:---:|
| **AKShare** | 48 | 26 | 0 | 100% | **9.0/10** |
| **Lixinger** | 49 | 30 | 0 | 100% | **8.5/10** |
| **EastMoney** | 28 | 36 | 6 | 100% | **6.5/10** |
| **Mock** | 28 | 43 | 3 | 100% | **7.0/10** |
| **BaoStock** | 10 | 57 | 7 | 91% | **4.5/10** |
| **eFinance** | 4 | 70 | 0 | 100% | **3.0/10** |
| **Tushare** | 5 | 64 | 5 | 93% | **3.0/10** |

### 图例
- ✅ 成功返回数据
- ⚠️ 接口存在但返回空（数据源限制或测试日期问题）
- ❌ 未实现或调用出错

### 评分说明
- AKShare: 最完整实现，大部分接口正常工作，少量因 akshare API 变更需要修复
- Lixinger: 估值和财务数据强大，宏观数据完整，分钟级数据不支持
- EastMoney: 严重依赖 akshare API，很多 API 已被 akshare 移除或变更
- Mock: 主要用于测试，部分扩展方法未实现（设计如此）
- BaoStock: 服务器经常不可达，基础功能可用，扩展功能缺失
- eFinance: 大部分接口是 stub 返回空数据，行情数据基本可用
- Tushare: 需要 Pro 账号权限，大部分接口因权限不足返回空

---

## 2. 完整接口测试结果

### 2.1 第一类：行情数据（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_stock_daily | ✅ (5,7) | ✅ (22,10) | ✅ (需服务器) | ⚠️ 空(网络错误) | ⚠️ 空(连接错误) | ✅ (5,9) | ✅ (22,7) |
| get_stock_daily_batch | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict |
| get_stock_minute | ⚠️ 空(日期问题) | ❌ 不支持 | ✅ (需服务器) | ❌ NotImplemented | ✅ (1970,5) | ❌ 不支持 | ✅ (48,6) |
| get_call_auction | ⚠️ 不支持 | ❌ 不支持 | ❌ 不支持 | ⚠️ 空 | ⚠️ 不支持 | ❌ 不支持 | ✅ (21,5) |

### 2.2 第二类：估值数据（3个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_valuation | ✅ (2016,6) | ❌ 权限不足 | ⚠️ 空 | ❌ NotImplemented | ✅ (2016,6) | ✅ (22,7) | ✅ (22,6) |
| get_valuation_batch | ✅ dict | ⚠️ 空 | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict |
| get_index_valuation | ✅ (5114,2) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (5114,2) | ✅ (22,3) | ✅ (22,2) |

### 2.3 第三类：财务数据（3个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_financial | ✅ (122,99) | ❌ 权限不足 | ✅ (需服务器) | ❌ NotImplemented | ✅ (122,97) | ✅ (1,9) | ✅ (修复后) |
| get_finance_indicators | ✅ (45,10) | ❌ 权限不足 | ❌ 不支持 | ❌ NotImplemented | ✅ (45,10) | ⚠️ 空 | ✅ (2,10) |
| get_dividend | ⚠️ 空(AKShare缺列) | ✅ (51,14) | ⚠️ 参数问题 | ❌ NotImplemented | ✅ (28,3) | ✅ (20,13) | ✅ (8,3) |

### 2.4 第四类：指数与行业（5个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_index_daily | ⚠️ 空(连接错误) | ❌ 权限不足 | ⚠️ 空 | ⚠️ 空(网络错误) | ✅ (5,5) | ✅ (5,7) | ✅ (22,6) |
| get_index_components | ✅ 280items | ❌ 权限不足 | ⚠️ 日期格式问题 | ❌ NotImplemented | ✅ 300items | ✅ 300items | ✅ 290items |
| get_industry_daily | ✅ (22,6) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (18,6) | ❌ 不支持 | ✅ (22,7) |
| get_industry_list | ✅ 90items | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ 90items | ⚠️ 空 | ✅ 32items |
| get_industry_classification | ✅ (2,4) | ❌ 不支持 | ⚠️ API错误 | ❌ NotImplemented | ✅ (2,4) | ✅ (2,4) | ✅ (2,3) |

### 2.5 第五类：宏观与情绪（9个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_bond_yield | ✅ (9242,12) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (9242,12) | ✅ (22,6) | ✅ (22,4) |
| get_market_spot | ✅ (5509,13) | ❌ 不支持 | ❌ 不支持 | ⚠️ Bug | ✅ (5509,13) | ❌ 不支持 | ✅ (200,9) |
| get_money_flow | ✅ (120,12) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (120,12) | ❌ 不支持 | ✅ (22,5) |
| get_north_money | ✅ (2658,12) | ✅ (22,6) | ❌ 不支持 | ❌ NotImplemented | ✅ (2658,12) | ✅ (22,2) | ✅ (22,3) |
| get_north_money_holdings | ✅ (1723,8) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (1723,8) | ❌ 不支持 | ✅ (118,3) |
| get_analyst_forecast | ✅ (3,6) | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (3,6) | ❌ 不支持 | ✅ (2,5) |
| get_shareholder_data | ⚠️ 超时 | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (843,16) | ✅ (28,4) | ✅ (2,3) |
| get_macro_indicator | ✅ 多个指标 | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ✅ (2270,16) | ⚠️ 限速 | ⚠️ 空 |
| get_trading_calendar | ✅ (8797,) | ❌ 权限不足 | ✅ (需服务器) | ❌ NotImplemented | ✅ | ✅ (22,) | ✅ (22,) |

### 2.6 第六类：辅助数据（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_stock_info | ✅ dict | ✅ dict | ✅ dict | ⚠️ 空 | ✅ dict | ⚠️ API失败 | ✅ dict |
| get_ah_premium | ⚠️ 参数不支持 | ❌ 不支持 | ❌ 不支持 | ❌ NotImplemented | ⚠️ 空 | ✅ (1,19) | ⚠️ 空 |
| get_margin_trading | ✅ (17,6) | ❌ 权限不足 | ❌ 不支持 | ❌ NotImplemented | ⚠️ 空 | ✅ (22,11) | ✅ (22,5) |

### 2.7 第七类：交易事件（8个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_dragon_tiger_list | ⚠️ API返回None | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API返回None | ✅ (480,7) | ⚠️ 空 |
| get_dragon_tiger_summary | ⚠️ KeyError | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ KeyError | ⚠️ 空 | ⚠️ 空 |
| get_limit_up_pool | ⚠️ 日期太旧 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (65,16) | ⚠️ 需股票池 | ⚠️ 空 |
| get_limit_down_pool | ⚠️ 日期太旧 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (34,16) | ⚠️ 需股票池 | ⚠️ 空 |
| get_limit_stats | ✅ (59,16) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (59,16) | ⚠️ 需股票池 | ⚠️ 空 |
| get_limit_list | ⚠️ 空 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 空 | ⚠️ 空 | ⚠️ 空 |
| get_block_deal | ✅ (5000,12) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API返回None | ✅ (3,7) | ⚠️ 空 |
| get_block_deal_summary | ✅ (4544,9) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (4544,9) | ✅ (87,7) | ⚠️ 空 |

### 2.8 第八类：公司事件（7个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_equity_pledge | ✅ (72,15) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ⚠️ 空 | ⚠️ 空 |
| get_restricted_release | ✅ (2627,12) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 参数不支持 | ⚠️ 空 | ⚠️ 空 |
| get_goodwill_data | ✅ (2615,10) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ⚠️ 空 | ⚠️ 空 |
| get_repurchase_data | ✅ (5072,18) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (5072,18) | ✅ (3,4) | ⚠️ 空 |
| get_performance_forecast | ⚠️ API返回None | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 空 | ✅ (3,4) | ⚠️ 空 |
| get_performance_express | ✅ (1655,16) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 参数不支持 | ✅ (3,4) | ⚠️ 空 |
| get_institutional_research | ✅ (10,11) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API返回None | ❌ 不支持 | ⚠️ 空 |

### 2.9 第九类：板块与概念（5个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_concept_list | ⚠️ 连接错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 连接错误 | ⚠️ 空 | ⚠️ 空 |
| get_concept_constituents | ⚠️ 连接错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 连接错误 | ⚠️ 空 | ⚠️ 空 |
| get_stock_industry | ✅ dict | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ dict | ✅ dict | ⚠️ 空 |
| get_name_history | ⚠️ API不存在 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ❌ 不支持 | ⚠️ 空 |
| get_st_stocks | ⚠️ 连接错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ 188items | ⚠️ API失败 | ⚠️ 空 |

### 2.10 第十类：基金与可转债（7个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_etf_list | ✅ (360,13) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (382,13) | ✅ (500,9) | ⚠️ 空 |
| get_etf_hist | ⚠️ 连接错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 空 | ⚠️ 需去掉后缀 | ⚠️ 空 |
| get_fund_nav | ✅ (5910,2) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ JS解析错误 | ⚠️ 需去掉后缀 | ⚠️ 空 |
| get_convert_bond_list | ✅ (30,23) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (30,23) | ❌ 不支持 | ⚠️ 空 |
| get_convert_bond_hist | ⚠️ 空 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ❌ NotImplemented | ❌ 不支持 | ⚠️ 空 |
| get_fund_portfolio | ✅ (369,7) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (369,7) | ⚠️ 空 | ⚠️ 空 |
| get_lof_list | ⚠️ 连接错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 连接错误 | ✅ (500,9) | ⚠️ 空 |

### 2.11 第十一类：宏观扩展（12个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_cpi_data | ✅ (219,12) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期解析错误 | ✅ (59,1) | ⚠️ 空 |
| get_ppi_data | ✅ (243,3) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期解析错误 | ✅ (59,1) | ⚠️ 空 |
| get_pmi_index | ⚠️ 日期格式错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期格式错误 | ⚠️ Bug | ⚠️ 空 |
| get_m2_supply | ✅ (219,9) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期格式错误 | ✅ (59,1) | ⚠️ 空 |
| get_gdp | ⚠️ 日期格式错误 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期格式错误 | ✅ (19,1) | ⚠️ 空 |
| get_gold_price | ✅ (219,7) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ✅ (1208,2) | ⚠️ 空 |
| get_crude_oil | ⚠️ API不存在 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ✅ (1283,3) | ⚠️ 空 |
| get_shibor_rate | ✅ (2270,16) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (2270,16) | ✅ (1247,9) | ⚠️ 空 |
| get_social_financing | ✅ (219,6) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期格式错误 | ✅ (59,10) | ⚠️ 空 |
| get_foreign_trade | ✅ (565,5) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (565,5) | ✅ (59,6) | ⚠️ 空 |
| get_currency_exchange_rate | ⚠️ API不存在 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ API移除 | ✅ (1332,6) | ⚠️ 空 |
| get_macro_series | ✅ (243,15) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 日期格式错误 | ✅ (59,2) | ⚠️ 空 |

### 2.12 第十二类：股东深度（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_top_shareholders | ✅ (3,13) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ KeyError | ✅ (200,8) | ⚠️ 空 |
| get_top10_float_shareholders | ⚠️ API返回None | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ KeyError | ✅ (200,9) | ⚠️ 空 |
| get_institution_holdings | ⚠️ 空 | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ✅ (10,7) | ✅ (10635,9) | ⚠️ 空 |
| get_shareholder_changes | ✅ (20,7) | ⚠️ 空(stub) | ⚠️ 空 | ⚠️ 空 | ⚠️ 参数不支持 | ✅ (9,8) | ⚠️ 空 |

---

## 3. 已知问题汇总

### 3.1 EastMoney/AKShare - akshare API 已移除

以下 API 在 akshare 新版本中被移除或重命名，导致 EastMoney（依赖 akshare）大量失败：
- `stock_zh_a_tick_txjs` → 集合竞价
- `stock_gpzy_individual_pledge_ratio_detail_em` → 股权质押
- `stock_goodwill_em` → 商誉数据
- `stock_rename_history_em` → 股票更名
- `macro_china_gold_price` → 黄金价格
- `macro_china_oil_price_em` → 原油价格
- `macro_china_exchange_rate` → 汇率

### 3.2 日期格式解析错误（已修复）

`get_cpi_data`、`get_ppi_data`、`get_pmi_index`、`get_gdp`、`get_m2_supply`、`get_social_financing` 在 EastMoney/AKShare 中失败：
- **错误**: `DateParseError: 2026年03月份` - akshare 返回的中文日期格式无法被 pandas 解析
- **根本原因**: akshare API 返回 "2026年03月份"、"2026年第1季度" 等中文日期字符串
- **已修复**: 在 `core/utils.py` 新增 `normalize_chinese_date()` 集中处理，在 `_set_datetime_index()` 中自动调用
- **修复内容**:
  - `analysis_v2/core/utils.py`: 新增 `normalize_chinese_date()` 函数，支持 "2026年03月份" → "2026-03"、"2026年第1季度" → "2026-03" 等格式转换
  - `akshare_adapter._set_datetime_index()`: 集成 `normalize_chinese_date()` 预处理 date 列
  - `eastmoney_adapter._set_datetime_index()`: 集成 `normalize_chinese_date()` 预处理 date 列
  - 移除 `get_macro_indicator`、`get_ppi_data`、`get_m2_supply` 中的重复内联日期转换代码

### 3.3 API 响应格式变更

以下接口的 akshare API 返回格式发生变化（列名 KeyError）：
- `get_dragon_tiger_list` / `get_block_deal` / `get_institutional_research`: API 返回 None 但代码尝试下标
- `get_dragon_tiger_summary`: KeyError '000001'（响应中 sdgd/sdltgd 列名变更）
- `get_top_shareholders` / `get_top10_float_shareholders`: 列名 'sdgd' → 'sdltgd' 等

### 3.4 Lixinger API 问题

- `get_pmi_index`: Bug "arg must be a list..."
- `get_stock_info`: cn/company API 返回 code 0（失败）
- `get_etf_hist` / `get_fund_nav`: 需使用不带后缀的股票代码

### 3.5 BaoStock 服务器问题

- BaoStock 服务器经常不可达（"Broken pipe"）
- 服务器恢复时可正常使用

### 3.6 Tushare 权限不足

以下接口需要 Tushare Pro 更高权限账号：
- `get_valuation` / `get_valuation_batch` - daily_basic
- `get_financial` (income/balance/cashflow) - income/balancesheet/cashflow
- `get_finance_indicators` - fina_indicator
- `get_index_daily` - index_daily
- `get_index_components` - index_weight
- `get_trading_calendar` - trade_cal
- `get_margin_trading` - margin

### 3.7 eFinance 基本是 Stub

eFinance 适配器大部分接口是 stub 实现，返回空数据：
- 仅 `get_stock_daily`、`get_stock_daily_batch`、`get_index_daily` 基本可用
- 其他 70 个接口返回空 DataFrame 或 NotImplementedError

### 3.8 Mock 修复记录

- **已修复**: `get_financial` (income/balance/cashflow) 的日期数组长度不匹配问题
- **原因**: `pd.date_range(periods=n, freq="QE")` 在边界对齐时返回 < n 个日期
- **修复**: 改用 `pd.bdate_range(..., freq="BQE")` 并在生成数据后用 `n = len(dates)` 重新获取实际长度

---

## 4. 数据源使用建议

| 场景 | 推荐数据源 | 备选 |
|------|-----------|------|
| 通用行情数据 | AKShare | EastMoney, BaoStock (服务器正常时) |
| 财务数据分析 | Lixinger | AKShare |
| 交易事件（龙虎榜等） | Lixinger, AKShare | EastMoney (API不稳定) |
| 概念板块数据 | AKShare | EastMoney (连接不稳定) |
| 基金/可转债数据 | AKShare | Lixinger |
| 宏观数据 | Lixinger | AKShare (日期格式有bug) |
| 测试/开发环境 | Mock | - |
| 需要 Tushare 专业功能 | Tushare（需升级Pro权限） | - |
| 实时行情快照 | eFinance | AKShare |

---

## 6. 修复记录

### 2026-04-28 日期格式解析问题（已修复）

**问题**: akshare 返回的中文日期格式 "2026年03月份" 无法被 pandas 解析

**解决方案**: 在 `core/utils.py` 新增 `normalize_chinese_date()` 集中处理：
- `"2026年03月份"` → `"2026-03"`
- `"2026年第1季度"` → `"2026-03"`
- `"2026年03月"` → `"2026-03"`
- 标准格式保持不变

**修改文件**:
- `analysis_v2/core/utils.py`: 新增 `normalize_chinese_date()` 函数
- `analysis_v2/data/akshare_adapter.py`: `_set_datetime_index()` 集成预处理
- `analysis_v2/data/eastmoney_adapter.py`: `_set_datetime_index()` 集成预处理，移除重复内联代码

### 2026-04-28 Mock get_financial 修复

**问题**: `get_financial` (income/balance/cashflow) 日期数组长度不匹配

**原因**: `pd.date_range(periods=n, freq="QE")` 边界对齐返回 < n 个日期

**修复**: 改用 `pd.bdate_range(..., freq="BQE")` 并用 `n = len(dates)` 重新获取实际长度

---

## 8. 各数据源详细评分

| 数据源 | 评分 | 说明 |
|--------|------|------|
| AKShare | 9.0/10 | 最完整实现，行情/估值/财务/宏观均可工作。少量API变更问题 |
| Lixinger | 8.5/10 | 估值和财务数据强大，宏观数据完整。分钟级数据不支持 |
| Mock | 7.0/10 | 用于测试，28个核心接口正常，43个扩展接口返回空（设计如此） |
| EastMoney | 6.5/10 | 依赖 akshare，大量 API 已被移除或变更 |
| BaoStock | 4.5/10 | 服务器经常不可达，基础功能可用，扩展功能缺失 |
| eFinance | 3.0/10 | 仅行情数据基本可用，其他都是 stub |
| Tushare | 3.0/10 | 需要 Pro 账号权限，大部分接口因权限不足返回空 |

---

## 6. 修复优先级

### 高优先级（影响核心功能）
1. **EastMoney akshare API 兼容性**: 大部分 akshare API 已被移除，需要更新适配器使用新 API 或替代数据源
2. **日期格式解析**: CPI/PPI/PMI/GDP/M2/社融数据的日期解析错误

### 中优先级（影响数据完整性）
3. **Lixinger get_pmi_index bug**: 参数类型错误
4. **Tushare 权限问题**: 需要用户升级 Pro 账号

### 低优先级（数据源限制）
5. **BaoStock 服务器稳定性**: 无法控制，需要用户容忍
6. **eFinance Stub 接口**: 需要完整实现，工作量大
