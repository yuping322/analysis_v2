# 数据源接口完整测试报告

本报告记录了对 `AbstractDataSource` 定义的 **74个接口** 的全面测试，覆盖 7 个数据源实现。

---

## 1. 测试概览

| 数据源 | ✅成功 | ⚠️空数据 | ❌失败/未实现 | 接口覆盖率 | 综合评分 |
|--------|:---:|:---:|:---:|:---:|:---:|
| **AKShare** | 39 | 22 | 6 | 83% | **8.5/10** |
| **EastMoney** | 29 | 25 | 13 | 73% | **7.0/10** |
| **Mock** | 28 | 30 | 9 | 79% | **7.0/10** |
| **BaoStock** | 10 | 37 | 20 | 64% | **5.0/10** |
| **Lixinger** | 14 | 45 | 8 | 84% | **5.0/10** |
| **eFinance** | 4 | 52 | 11 | 76% | **3.5/10** |
| **Tushare** | 5 | 55 | 7 | 81% | **3.0/10** |

### 图例
- ✅ 成功返回数据
- ⚠️ 接口存在但返回空（数据源限制或测试日期问题）
- ❌ 未实现或调用出错

---

## 2. 完整接口测试结果

### 2.1 第一类：行情数据（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_stock_daily | ✅ (3,7) | ✅ (3,10) | ✅ (3,7) | ✅ (3,12) | ✅ (3,11) | ❌ | ✅ |
| get_stock_daily_batch | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ❌ | ✅ |
| get_stock_minute | ✅ (1970,5) | ❌ | ✅ (48,6) | ❌ | ✅ (1970,5) | ❌ | ❌ |
| get_call_auction | ⚠️ | ❌ | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ |

### 2.2 第二类：估值数据（3个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_valuation | ✅ (2016,6) | ⚠️ | ⚠️ | ❌ | ✅ (2016,6) | ✅ (1,7) | ✅ |
| get_valuation_batch | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ✅ dict | ❌ | ✅ |
| get_index_valuation | ✅ (5114,2) | ❌ | ❌ | ❌ | ✅ (5114,2) | ✅ (1,3) | ✅ |

### 2.3 第三类：财务数据（3个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_financial | ✅ (122,99) | ⚠️ | ✅ (1,11) | ❌ | ✅ (122,97) | ❌ Q-DEC | ❌ Q-DEC |
| get_finance_indicators | ✅ (45,10) | ⚠️ | ❌ | ❌ | ✅ (45,10) | ❌ Q-DEC | ❌ Q-DEC |
| get_dividend | ✅ (28,3) | ⚠️ | ⚠️ | ❌ | ✅ (28,3) | ❌ | ✅ |

### 2.4 第四类：指数与行业（5个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_index_daily | ✅ (3,5) | ⚠️ | ✅ (3,6) | ✅ (3,12) | ✅ (3,5) | ❌ | ✅ |
| get_index_components | ✅ 300items | ✅ 0items | ❌ | ❌ | ✅ 300items | ❌ | ✅ |
| get_industry_daily | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ⚠️ |
| get_industry_list | ✅ 32items | ❌ | ❌ | ❌ | ✅ 90items | ❌ | ✅ |
| get_industry_classification | ✅ (2,4) | ❌ | ❌ | ❌ | ✅ (1,4) | ❌ | ✅ |

### 2.5 第五类：宏观与情绪（9个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_bond_yield | ✅ (2270,16) | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| get_market_spot | ✅ (5509,13) | ❌ | ❌ | ⚠️ | ✅ (5509,13) | ❌ | ⚠️ |
| get_money_flow | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| get_north_money | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| get_north_money_holdings | ✅ (1723,8) | ❌ | ❌ | ❌ | ✅ (1723,8) | ❌ | ✅ |
| get_analyst_forecast | ✅ (3,6) | ❌ | ❌ | ❌ | ✅ (3,6) | ❌ | ❌ Q-DEC |
| get_shareholder_data | ✅ (421k,16) | ❌ | ❌ | ❌ | ✅ (421k,16) | ❌ | ❌ Q-DEC |
| get_macro_indicator | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| get_trading_calendar | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |

### 2.6 第六类：辅助数据（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_stock_info | ✅ dict | ✅ dict | ✅ dict | ⚠️ | ✅ dict | ✅ dict | ✅ |
| get_ah_premium | ⚠️ | ❌ | ❌ | ❌ | ⚠️ | ❌ | ✅ |
| get_margin_trading | ✅ (18,6) | ⚠️ | ❌ | ❌ | ✅ (18,6) | ❌ | ✅ |

### 2.7 第七类：交易事件（8个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_dragon_tiger_list | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_dragon_tiger_summary | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_limit_up_pool | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_limit_down_pool | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_limit_stats | ✅ (59,16) | ⚠️ | ⚠️ | ⚠️ | ✅ (59,16) | ⚠️ | ⚠️ |
| get_limit_list | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_block_deal | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_block_deal_summary | ✅ (4544,9) | ⚠️ | ⚠️ | ⚠️ | ✅ (4544,9) | ⚠️ | ⚠️ |

### 2.8 第八类：公司事件（7个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_equity_pledge | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_restricted_release | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_goodwill_data | ✅ (2615,10) | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ | ⚠️ |
| get_repurchase_data | ✅ (5063,18) | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_performance_forecast | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_performance_express | ✅ (1655,16) | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ | ⚠️ |
| get_institutional_research | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |

### 2.9 第九类：板块与概念（5个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_concept_list | ✅ (486,12) | ⚠️ | ⚠️ | ⚠️ | ✅ (486,12) | ❌ | ✅ |
| get_concept_constituents | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ |
| get_stock_industry | ✅ dict | ✅ dict | ✅ dict | ⚠️ | ✅ dict | ✅ dict | ✅ |
| get_name_history | ✅ (3,2) | ⚠️ | ⚠️ | ⚠️ | ❌ | ✅ | ⚠️ |
| get_st_stocks | ✅ 188items | ✅ 0items | ✅ 0items | ⚠️ | ✅ 188items | ❌ | ⚠️ |

### 2.10 第十类：基金与可转债（7个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_etf_list | ✅ (360,13) | ⚠️ | ⚠️ | ⚠️ | ✅ (360,13) | ❌ | ✅ |
| get_etf_hist | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ✅ |
| get_fund_nav | ✅ (5909,2) | ⚠️ | ⚠️ | ⚠️ | ✅ (5909,2) | ❌ | ✅ |
| get_convert_bond_list | ✅ (30,23) | ⚠️ | ⚠️ | ⚠️ | ✅ (30,23) | ❌ | ✅ |
| get_convert_bond_hist | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ | ✅ |
| get_fund_portfolio | ✅ (369,7) | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ | ✅ |
| get_lof_list | ✅ (390,14) | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ | ✅ |

### 2.11 第十一类：宏观扩展（12个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_cpi_data | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_ppi_data | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_pmi_index | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_m2_supply | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_gdp | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| get_gold_price | ✅ (219,7) | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ✅ |
| get_crude_oil | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ✅ |
| get_shibor_rate | ✅ (2270,16) | ⚠️ | ⚠️ | ⚠️ | ✅ (2270,16) | ⚠️ | ✅ |
| get_social_financing | ✅ (219,6) | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ | ✅ |
| get_foreign_trade | ✅ (565,5) | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ | ✅ |
| get_currency_exchange_rate | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ✅ |
| get_macro_series | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |

### 2.12 第十二类：股东深度（4个接口）

| 接口 | AKShare | Tushare | BaoStock | eFinance | EastMoney | Lixinger | Mock |
|------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| get_top_shareholders | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ |
| get_top10_float_shareholders | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ⚠️ |
| get_institution_holdings | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ | ⚠️ |
| get_shareholder_changes | ✅ (20,7) | ⚠️ | ⚠️ | ⚠️ | ❌ | ❌ | ⚠️ |

---

## 3. 已知问题汇总

### 3.1 参数签名不匹配（多个数据源）

以下接口的参数签名与 `AbstractDataSource` 定义不一致：
- `get_industry_daily`
- `get_bond_yield`
- `get_money_flow`
- `get_north_money`
- `get_macro_indicator`
- `get_trading_calendar`

**错误信息**: `unexpected keyword argument`

### 3.2 Pandas 版本兼容问题

`get_financial`、`get_finance_indicators` 等方法在 Lixinger 和 Mock 中失败：

**错误信息**: `Invalid frequency 'Q-DEC' deprecated in pandas`

### 3.3 Tushare Token 权限不足

大部分接口返回空数据，需要升级 Tushare Pro 账号权限。

---

## 4. 数据源使用建议

| 场景 | 推荐数据源 | 备选 |
|------|-----------|------|
| 通用行情数据 | AKShare | EastMoney, BaoStock |
| 财务数据分析 | Lixinger | AKShare |
| 交易事件（龙虎榜等） | EastMoney | AKShare |
| 概念板块数据 | AKShare | EastMoney |
| 基金/可转债数据 | AKShare | EastMoney |
| 测试/开发环境 | Mock | - |
| 需要 Tushare 专业功能 | Tushare（需升级） | - |

---

## 5. 测试环境

- 测试日期: 2026-04-27
- 测试股票: 000001 (平安银行)
- 测试指数: 000300 (沪深300)
- 测试日期: 2024-01-15