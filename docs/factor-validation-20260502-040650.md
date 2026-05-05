# 因子随机抽样验证报告

**生成时间**: 2026-05-02 04:06:50
**随机种子**: 42
**测试标的**: 000001.XSHE

## 摘要

- 总因子数: 889
- 抽样因子数: 20
- 通过: 0 (0.0%)
- 失败: 20 (100.0%)

### 问题统计

- P0 (崩溃/异常): 42
- P1 (数值错误): 0
- P2 (边界问题): 18

## 抽样因子列表

| 因子名称 | 类别 | 状态 |
| -------- | ---- | ---- |
| emac_20 | technical | ✗ 失败 (3 问题) |
| circulating_market_cap | valuation | ✗ 失败 (3 问题) |
| np_parent_growth | growth | ✗ 失败 (3 问题) |
| inventory_turnover_rate | quality | ✗ 失败 (3 问题) |
| interest_free_current_liability | financial | ✗ 失败 (3 问题) |
| north_flow_ratio | northbound | ✗ 失败 (3 问题) |
| zscore | custom | ✗ 失败 (3 问题) |
| combined_factor | multi_factor | ✗ 失败 (3 问题) |
| single_day_vpt_6 | momentum | ✗ 失败 (3 问题) |
| vdiff | sentiment | ✗ 失败 (3 问题) |
| size | barra | ✗ 失败 (3 问题) |
| alpha101_012 | alpha101 | ✗ 失败 (3 问题) |
| alpha191_152 | alpha191 | ✗ 失败 (3 问题) |
| skewness_20 | risk_factors | ✗ 失败 (3 问题) |
| vol_10 | volume | ✗ 失败 (3 问题) |
| body_ratio | candlestick | ✗ 失败 (3 问题) |
| parkinson_vol_20 | volatility | ✗ 失败 (3 问题) |
| force_index | money_flow | ✗ 失败 (3 问题) |
| percentile_60 | price_position | ✗ 失败 (3 问题) |
| ma_multi_align | trend_efficiency | ✗ 失败 (3 问题) |

## 问题详情

### P0 - 崩溃/异常

| 因子 | 问题 | 日期 | 详情 |
| ---- | ---- | ---- | ---- |
| emac_20 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| emac_20 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| emac_20 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| north_flow_ratio | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_north_money_holdings' |
| north_flow_ratio | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_north_money_holdings' |
| north_flow_ratio | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_north_money_holdings' |
| zscore | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| zscore | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| zscore | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| single_day_vpt_6 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| single_day_vpt_6 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| single_day_vpt_6 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vdiff | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vdiff | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vdiff | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha101_012 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha101_012 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha101_012 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha191_152 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha191_152 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| alpha191_152 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| skewness_20 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| skewness_20 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| skewness_20 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vol_10 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vol_10 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| vol_10 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| body_ratio | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| body_ratio | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| body_ratio | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| parkinson_vol_20 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| parkinson_vol_20 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| parkinson_vol_20 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| force_index | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| force_index | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| force_index | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| percentile_60 | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| percentile_60 | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| percentile_60 | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| ma_multi_align | Exception during computation | 2026-05-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| ma_multi_align | Exception during computation | 2026-04-02 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |
| ma_multi_align | Exception during computation | 2026-03-03 | TypeError: MockDataSource.get_stock_daily() got an unexpected keyword argument 'adjust' |

### P2 - 边界问题

| 因子 | 问题 | 日期 | 详情 |
| ---- | ---- | ---- | ---- |
| circulating_market_cap | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| circulating_market_cap | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| circulating_market_cap | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| np_parent_growth | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| np_parent_growth | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| np_parent_growth | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| inventory_turnover_rate | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| inventory_turnover_rate | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| inventory_turnover_rate | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| interest_free_current_liability | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| interest_free_current_liability | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| interest_free_current_liability | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| combined_factor | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| combined_factor | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| combined_factor | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| size | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| size | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| size | Index not datetime type | 2026-03-03 | Index dtype: int64 |
