# API契约与类型安全审计报告

> 生成时间: 2026-05-02 05:20

## 1. 数据来源契约审计

### BigQuantDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 2

### JoinQuantDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 16

### JoinQuantCLIAdapter

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 2

### RiceQuantDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 3

### AKShareDataSource

- 状态: skipped (import failed)

### TushareDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 2

### THSQuantDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 2

### MockAdapter

- 状态: skipped (import failed)

### BaoStockDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0

### EastMoneyDataSource

- 状态: skipped (import failed)

### EFinanceDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0

### LixingerDataSource

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 40

### TickflowDataSource

- 状态: skipped (import failed)

### Jk2btDataAdapter

- 总方法数: 69
- 已实现: 69
- 缺失: 0
- 签名不匹配: 3

## 2. 缓存接口审计

- 状态: skipped (import failed)

## 3. 返回类型一致性

- `get_ah_premium` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_analyst_forecast` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_block_deal` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_block_deal_summary` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_bond_yield` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_call_auction` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_concept_constituents` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_concept_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_convert_bond_hist` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_convert_bond_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_cpi_data` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_crude_oil` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_currency_exchange_rate` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_dividend` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_dragon_tiger_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_dragon_tiger_summary` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_equity_pledge` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_etf_hist` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_etf_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_finance_indicators` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_financial` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_foreign_trade` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_fund_nav` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_fund_portfolio` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_gdp` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_gold_price` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_goodwill_data` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_index_components` -> `typing.List[str]`
- `get_index_daily` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_index_valuation` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_industry_classification` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_industry_daily` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_industry_list` -> `typing.List[str]`
- `get_institution_holdings` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_institutional_research` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_limit_down_pool` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_limit_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_limit_stats` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_limit_up_pool` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_lof_list` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_m2_supply` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_macro_indicator` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_macro_series` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_margin_trading` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_market_spot` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_money_flow` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_name_history` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_north_money` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_north_money_holdings` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_performance_express` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_performance_forecast` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_pmi_index` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_ppi_data` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_repurchase_data` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_restricted_release` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_shareholder_changes` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_shareholder_data` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_shibor_rate` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_social_financing` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_st_stocks` -> `typing.List[str]`
- `get_stock_daily` -> `typing.Union[pandas.core.frame.DataFrame, typing.Dict[str, pandas.core.frame.DataFrame]]`
- `get_stock_industry` -> `typing.Dict`
- `get_stock_info` -> `typing.Dict`
- `get_stock_minute` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_top10_float_shareholders` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_top_shareholders` -> `<class 'pandas.core.frame.DataFrame'>`
- `get_trading_calendar` -> `<class 'pandas.core.indexes.datetimes.DatetimeIndex'>`
- `get_valuation` -> `typing.Union[pandas.core.frame.DataFrame, typing.Dict[str, pandas.core.frame.DataFrame]]`
- `is_available` -> `<class 'bool'>`
