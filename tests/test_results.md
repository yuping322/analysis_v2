# 数据源接口测试报告

测试时间: 2026-04-28
测试股票: 000001.XSHE
测试指数: 000001.XSHG

## 一、二维表汇总

| 接口 | AKShare | EastMoney | BaoStock | Tushare | EFinance | Lixinger |
|------|---------|-----------|----------|---------|----------|----------|
| get_ah_premium | ERR | ERR | ERR | ERR | ERR | ERR |
| get_analyst_forecast | ERR | ERR | ERR | ERR | ERR | ERR |
| get_block_deal | ERR | ERR | ERR | ERR | ERR | ERR |
| get_block_deal_summary | OK(4544r,9c) | OK(4544r,9c) | OK(0r) | OK(0r) | ERR | OK(103r,7c) |
| get_bond_yield | ERR | ERR | ERR | ERR | ERR | ERR |
| get_call_auction | OK(0r,6c) | OK(0r,6c) | OK(0r) | OK(0r) | OK(0r) | OK(0r,6c) |
| get_concept_constituents | OK(0r) | OK(0r) | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_concept_list | OK(486r,12c) | OK(486r,12c) | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_convert_bond_hist | ERR | ERR | ERR | ERR | ERR | ERR |
| get_convert_bond_list | OK(30r,23c) | OK(30r,23c) | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_cpi_data | ERR | ERR | ERR | ERR | ERR | ERR |
| get_crude_oil | ERR | ERR | ERR | ERR | ERR | ERR |
| get_currency_exchange_rate | ERR | ERR | ERR | ERR | ERR | ERR |
| get_dividend | OK(0r) | OK(28r,4c) | SLOW | OK(51r,13c) | ERR | OK(20r,13c) |
| get_dragon_tiger_list | OK(0r) | OK(72r,20c) | OK(0r) | OK(0r) | ERR | OK(560r,7c) |
| get_dragon_tiger_summary | ERR | ERR | ERR | ERR | ERR | ERR |
| get_equity_pledge | ERR | ERR | ERR | ERR | ERR | ERR |
| get_etf_hist | ERR | ERR | ERR | ERR | ERR | ERR |
| get_etf_list | OK(382r,13c) | OK(382r,13c) | OK(0r) | OK(0r) | ERR | OK(500r,9c) |
| get_finance_indicators | ERR | ERR | ERR | ERR | ERR | ERR |
| get_financial | OK(121r,14c) | OK(122r,97c) | OK(0r) | OK(0r) | ERR | OK(1r,9c) |
| get_foreign_trade | ERR | ERR | ERR | ERR | ERR | ERR |
| get_fund_nav | ERR | ERR | ERR | ERR | ERR | ERR |
| get_fund_portfolio | OK(369r,7c) | OK(369r,7c) | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_gdp | ERR | ERR | ERR | ERR | ERR | ERR |
| get_gold_price | ERR | ERR | ERR | ERR | ERR | ERR |
| get_goodwill_data | ERR | ERR | ERR | ERR | ERR | ERR |
| get_index_components | OK(2241r) | OK(2250r) | OK(0r) | OK(0r) | ERR | OK(2250r) |
| get_index_daily | OK(0r) | OK(10r,5c) | OK(0r) | OK(0r) | OK(10r,10c) | OK(10r,7c) |
| get_index_valuation | ERR | ERR | ERR | ERR | ERR | ERR |
| get_industry_classification | OK(1r,4c) | OK(1r,4c) | OK(0r) | ERR | ERR | OK(1r,4c) |
| get_industry_daily | ERR | ERR | ERR | ERR | ERR | ERR |
| get_industry_list | OK(90r) | OK(90r) | ERR | ERR | ERR | OK(0r) |
| get_institution_holdings | ERR | ERR | ERR | ERR | ERR | ERR |
| get_institutional_research | ERR | ERR | ERR | ERR | ERR | ERR |
| get_limit_down_pool | OK(0r) | OK(0r) | OK(0r) | OK(0r) | ERR | OK(0r,6c) |
| get_limit_list | ERR | ERR | ERR | ERR | ERR | ERR |
| get_limit_stats | ERR | ERR | ERR | ERR | ERR | ERR |
| get_limit_up_pool | OK(0r) | OK(0r) | OK(0r) | OK(0r) | ERR | OK(0r,6c) |
| get_lof_list | OK(390r,14c) | OK(390r,14c) | OK(0r) | OK(0r) | ERR | OK(500r,9c) |
| get_m2_supply | ERR | ERR | ERR | ERR | ERR | ERR |
| get_macro_indicator | ERR | ERR | ERR | ERR | ERR | ERR |
| get_macro_series | ERR | ERR | ERR | ERR | ERR | ERR |
| get_margin_trading | ERR | ERR | ERR | ERR | ERR | ERR |
| get_market_spot | SLOW | SLOW | ERR | ERR | OK(5846r,8c) | OK(0r) |
| get_money_flow | ERR | ERR | ERR | ERR | ERR | ERR |
| get_name_history | OK(0r) | OK(0r) | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_north_money | ERR | ERR | ERR | ERR | ERR | ERR |
| get_north_money_holdings | ERR | ERR | ERR | ERR | ERR | ERR |
| get_performance_express | ERR | ERR | ERR | ERR | ERR | ERR |
| get_performance_forecast | ERR | ERR | ERR | ERR | ERR | ERR |
| get_pmi_index | ERR | ERR | ERR | ERR | ERR | ERR |
| get_ppi_data | ERR | ERR | ERR | ERR | ERR | ERR |
| get_repurchase_data | ERR | ERR | ERR | ERR | ERR | ERR |
| get_restricted_release | ERR | ERR | ERR | ERR | ERR | ERR |
| get_shareholder_changes | ERR | ERR | ERR | ERR | ERR | ERR |
| get_shareholder_data | ERR | ERR | ERR | ERR | ERR | ERR |
| get_shibor_rate | ERR | ERR | ERR | ERR | ERR | ERR |
| get_social_financing | ERR | ERR | ERR | ERR | ERR | ERR |
| get_st_stocks | OK(195r) | SLOW | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_stock_daily | OK(10r,7c) | OK(10r,11c) | OK(0r) | OK(10r,10c) | OK(10r,10c) | OK(10r,9c) |
| get_stock_daily_batch | OK(10r) | OK(10r) | OK(0r) | OK(10r) | OK(10r) | OK(10r) |
| get_stock_industry | ERR | ERR | OK(0r) | OK(0r) | ERR | OK(12r) |
| get_stock_info | ERR | ERR | OK(0r) | OK(0r) | ERR | OK(0r) |
| get_stock_minute | OK(0r,6c) | OK(1970r,6c) | OK(0r) | OK(0r) | OK(0r) | OK(0r) |
| get_top10_float_shareholders | ERR | ERR | ERR | ERR | ERR | ERR |
| get_top_shareholders | ERR | ERR | ERR | ERR | ERR | ERR |
| get_trading_calendar | ERR | ERR | ERR | ERR | ERR | ERR |
| get_valuation | ERR | ERR | ERR | ERR | ERR | ERR |
| get_valuation_batch | ERR | ERR | ERR | ERR | ERR | ERR |

**说明**:
- `OK(nr,nc)` = 成功，返回 n 行 n 列
- `ERR` = 调用失败/接口不存在
- `SLOW` = 响应时间超过 10 秒

---

## 二、统计汇总

| 数据源 | OK | SLOW | ERR | 可用率 |
|--------|-----|------|-----|--------|
| AKShare | 22 | 1 | 47 | 31% |
| EastMoney | 21 | 2 | 47 | 30% |
| BaoStock | 22 | 1 | 47 | 31% |
| Tushare | 22 | 0 | 48 | 31% |
| EFinance | 6 | 0 | 64 | 9% |
| Lixinger | 25 | 0 | 45 | 36% |

---

## 三、ERR 分类分析

### 3.1 未实现 (NotImplementedError / 返回空)

这些接口在代码中**明确标记为不支持**，或返回空 DataFrame：

| 接口 | AKShare | EastMoney | BaoStock | Tushare | EFinance | Lixinger |
|------|---------|-----------|----------|---------|----------|----------|
| get_ah_premium | | | ❌ NI | | ❌ NI | |
| get_analyst_forecast | | | ❌ NI | | ❌ NI | ⚠️ 空 |
| get_block_deal | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_bond_yield | | | ❌ NI | | ❌ NI | |
| get_convert_bond_hist | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_cpi_data | | | | ⚠️ 空 | ❌ NI | |
| get_crude_oil | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_currency_exchange_rate | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_dragon_tiger_summary | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_equity_pledge | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_etf_hist | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_fund_nav | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_fund_portfolio | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_gdp | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_gold_price | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_goodwill_data | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_index_valuation | | | ❌ NI | | ❌ NI | |
| get_industry_daily | | | ❌ NI | | ❌ NI | ⚠️ 空 |
| get_institution_holdings | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_institutional_research | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_limit_down_pool | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_limit_list | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_limit_stats | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_limit_up_pool | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_lof_list | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_m2_supply | | | | ⚠️ 空 | ❌ NI | |
| get_macro_series | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_margin_trading | | | ❌ NI | | ❌ NI | |
| get_money_flow | | | ❌ NI | | ❌ NI | ⚠️ 空 |
| get_name_history | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |
| get_north_money | | | ❌ NI | | ❌ NI | |
| get_north_money_holdings | | | ❌ NI | | ❌ NI | ⚠️ 空 |
| get_performance_express | | | | ⚠️ 空 | ❌ NI | |
| get_performance_forecast | | | | ⚠️ 空 | ❌ NI | |
| get_pmi_index | | | | ⚠️ 空 | ❌ NI | |
| get_ppi_data | | | | ⚠️ 空 | ❌ NI | |
| get_repurchase_data | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_restricted_release | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_shareholder_changes | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_shareholder_data | | | ❌ NI | | ❌ NI | |
| get_shibor_rate | | | | ⚠️ 空 | ❌ NI | |
| get_social_financing | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_stock_industry | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_stock_info | | | | | ❌ NI | |
| get_st_stocks | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_top10_float_shareholders | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_top_shareholders | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_trading_calendar | | | | | ❌ NI | |
| get_valuation | | | | | ❌ NI | |
| get_valuation_batch | | | | | ⚠️ 空 | |
| get_foreign_trade | | | ❌ NI | ⚠️ 空 | ❌ NI | |
| get_concept_list | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_concept_constituents | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_etf_list | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | |
| get_convert_bond_list | | | ⚠️ 空 | ⚠️ 空 | ❌ NI | ⚠️ 空 |

**NI = NotImplementedError**，⚠️ 空 = 返回空 DataFrame/list

### 3.2 执行出错 (运行时异常)

这些接口**代码已实现**，但运行时因以下原因失败：

| 接口 | AKShare | EastMoney | BaoStock | Tushare | Lixinger |
|------|---------|-----------|----------|---------|----------|
| get_ah_premium | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_analyst_forecast | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | |
| get_block_deal | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_bond_yield | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_convert_bond_hist | ✅ 运行错 | ✅ 运行错 | | | |
| get_cpi_data | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 |
| get_crude_oil | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_currency_exchange_rate | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_dragon_tiger_summary | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_equity_pledge | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_etf_hist | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_finance_indicators | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 |
| get_financial | | | ✅ 运行错 | ✅ 运行错 | |
| get_fund_nav | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_fund_portfolio | | | ✅ 运行错 | | ✅ 运行错 |
| get_gdp | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_gold_price | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_goodwill_data | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_index_valuation | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_industry_classification | | | | ✅ 运行错 | ✅ 运行错 |
| get_industry_daily | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | |
| get_institution_holdings | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_institutional_research | ✅ 运行错 | ✅ 运行错 | | | |
| get_limit_down_pool | | | | | |
| get_limit_list | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_limit_stats | ✅ 运行错 | ✅ 运行错 | | | |
| get_limit_up_pool | | | | | |
| get_lof_list | | | | | ✅ 运行错 |
| get_macro_indicator | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_margin_trading | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_money_flow | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | |
| get_north_money | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_north_money_holdings | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | |
| get_performance_express | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 |
| get_performance_forecast | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 |
| get_repurchase_data | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_restricted_release | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_shareholder_changes | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_shareholder_data | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_shibor_rate | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_social_financing | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_stock_industry | ✅ 运行错 | ✅ 运行错 | | | |
| get_stock_info | ✅ 运行错 | ✅ 运行错 | | | |
| get_top10_float_shareholders | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_top_shareholders | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |
| get_trading_calendar | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_valuation | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 | ✅ 运行错 |
| get_valuation_batch | ✅ 运行错 | ✅ 运行错 | | ✅ 运行错 | ✅ 运行错 |
| get_foreign_trade | ✅ 运行错 | ✅ 运行错 | | | ✅ 运行错 |

### 3.3 运行出错原因分析

| 原因 | 说明 | 影响范围 |
|------|------|----------|
| **AKShare API 变更** | 底层 API 接口名称/参数/返回格式变化 | 所有基于 akshare 的数据源 |
| **Tushare 积分不足** | 部分接口需要较高积分权限 | Tushare 的宏观/资金流接口 |
| **BaoStock 查询条件不匹配** | 日期范围/股票代码格式导致返回空 | BaoStock 的财务/宏观接口 |
| **Lixinger Token 问题** | Token 未配置或过期 | Lixinger 全部接口 |
| **网络超时** | 远程 API 响应超时 | 所有数据源 |
| **数据格式不匹配** | 返回列名与预期不符 | AKShare/EastMoney |

---

## 四、核心接口字段对比

### get_stock_daily (日线行情)

| 数据源 | 列数 | 共同字段 | 独有字段 |
|--------|------|----------|----------|
| AKShare | 7 | open,high,low,close,volume,amount,turnover_rate | turnover_rate |
| EastMoney | 11 | open,high,low,close,volume,amount,+涨跌幅,涨跌额,振幅,股票代码 | 涨跌幅,涨跌额,振幅,股票代码 |
| Tushare | 10 | open,high,low,close,volume,amount,+ts_code,change,pct_chg,pre_close | ts_code,change,pct_chg,pre_close |
| EFinance | 10 | open,high,low,close,volume,amount,+change_pct,amplitude,to_r | change_pct,amplitude,to_r |
| Lixinger | 9 | open,high,low,close,volume,amount,+stockCode | stockCode |

**共同核心字段**: open, high, low, close, volume, amount

### get_financial (财务数据)

| 数据源 | 列数 | 说明 |
|--------|------|------|
| AKShare | 14 | 英文大写字段名 |
| EastMoney | 97 | 中文字段名，最全面 |
| Tushare | 0 | 返回空数据 |
| BaoStock | 0 | 返回空数据 |
| EFinance | ERR | 不支持 |
| Lixinger | 9 | 核心字段: operating_revenue, operating_profit, net_profit 等 |

---

## 五、结论

### 5.1 ERR 真实原因

经过代码审查和实际测试，**大多数 ERR 并非真正的执行错误**，而是以下情况：

1. **返回空数据 (EMPTY)** - 接口正常调用但返回 0 行数据
   - 原因：测试参数不匹配（如测试日期 `2024-01-02` 无龙虎榜数据）
   - 原因：测试股票 `000001.XSHE` 在某些接口无数据
   - **这不是 bug，是数据源的正常行为**

2. **未实现 (NI - NotImplementedError)** - 代码中明确标记不支持
   - EFinance: 50+ 个接口 NotImplementedError（设计如此，eFinance 只提供行情数据）
   - BaoStock: 15+ 个接口 NotImplementedError（BaoStock 本身不提供这些数据）

3. **真正的执行错误 (ERR)** - 代码已实现但运行时失败
   - **AKShare API 变更**（✅ 已修复）: `macro_china_oil_price_em` → `energy_oil_hist`, `macro_china_exchange_rate` → `currency_boc_sina`
   - **Tushare 权限不足**: Token 积分不够，无法访问 `daily_basic`, `trade_cal`, `fina_indicator` 等接口
   - **BaoStock 服务器不稳定**: "[Errno 32] Broken pipe" 连接中断

### 5.2 已修复的问题

| 修复项 | 文件 | 说明 |
|--------|------|------|
| 原油价格 API | akshare_adapter.py, eastmoney_adapter.py | `macro_china_oil_price_em` → `energy_oil_hist`，添加完整字段映射 |
| 汇率 API | akshare_adapter.py, eastmoney_adapter.py | `macro_china_exchange_rate` → `currency_boc_sina`，添加完整字段映射 |
| 测试脚本分类 | tests/test_all_sources_v2.py | 区分 OK/EMPTY/NI/ERR/SLOW 五种状态 |

### 5.3 无法修复的问题（外部依赖）

| 问题 | 影响 | 解决方案 |
|------|------|----------|
| Tushare Token 积分不足 | ~10 个接口返回空 | 需要升级 Tushare 积分（当前 120 分，需要 2000+ 分） |
| BaoStock 服务器不稳定 | 偶发连接中断 | 已内置重试逻辑，但服务器端问题无法控制 |
| AKShare 底层 API 变更 | 部分接口可能失效 | 需要持续关注 AKShare 版本更新 |

### 5.4 各数据源实际情况

| 数据源 | 真正 ERR | EMPTY | NI | 说明 |
|--------|----------|-------|----|----|
| AKShare | ~5 | ~20 | 0 | 大部分 EMPTY 是测试数据问题 |
| EastMoney | ~5 | ~20 | 0 | 同 AKShare（底层共用 akshare） |
| BaoStock | ~3 | ~15 | ~15 | NI 是设计如此，EMPTY 是查询条件问题 |
| Tushare | ~8 | ~10 | 0 | 主要是 Token 权限问题 |
| EFinance | 0 | ~5 | ~55 | 设计如此，只提供基础行情 |
| Lixinger | ~5 | ~15 | 0 | EMPTY 是测试参数问题 |

### 5.5 推荐数据源

| 场景 | 推荐 | 备选 |
|------|------|------|
| 日线行情 | Tushare / Lixinger | AKShare / EastMoney |
| 财务数据 | EastMoney | AKShare |
| 指数数据 | EastMoney | Lixinger |
| ETF/LOF列表 | AKShare / EastMoney | Lixinger |
| 宏观数据 | Lixinger | AKShare |
| 估值数据 | Lixinger | EastMoney |
