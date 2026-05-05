# 因子随机抽样验证报告

**生成时间**: 2026-05-02 04:09:37
**随机种子**: 42
**测试标的**: 000001.XSHE

## 摘要

- 总因子数: 889
- 抽样因子数: 20
- 通过: 9 (45.0%)
- 失败: 11 (55.0%)

### 问题统计

- P0 (崩溃/异常): 15
- P1 (数值错误): 0
- P2 (边界问题): 18

## 抽样因子列表

| 因子名称 | 类别 | 描述 | 状态 |
| -------- | ---- | ---- | ---- |
| alpha101_082 | alpha101 | Alpha101 factor 082 | ✓ 通过 |
| alpha191_029 | alpha191 | Alpha191 factor 029: Price deviation from 12-day mean | ✓ 通过 |
| analyst_eps_growth | analyst | 分析师一致预期下一年度 EPS 增长率 | ✗ 失败 (3 问题) |
| growth | barra | 成长因子（营收同比增长率） | ✗ 失败 (3 问题) |
| lower_shadow_ratio | candlestick | 下影线比例（下影线占日内振幅的比例） | ✓ 通过 |
| zscore | custom | RSRS择时Z-Score因子，线性回归High on Low后标准化斜率 | ✓ 通过 |
| shareholder_count_change | events | 股东人数较上期变化比例（取负值，正值代表人数减少） | ✗ 失败 (3 问题) |
| financial_assets | financial | 金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资 | ✗ 失败 (3 问题) |
| earnings_growth | growth | 盈利增长率 (同归母净利润增长率) | ✗ 失败 (3 问题) |
| gs_mar_ratio | gs_quant | MAR 比率 | ✓ 通过 |
| power_equipment | industry | 申万一级行业因子: 电力设备 (1=属于该行业, 0=不属于) | ✗ 失败 (3 问题) |
| amihud_illiquidity | intraday | 日内 |收益率| / 成交量的均值，衡量市场非流动性 | ✗ 失败 (3 问题) |
| shibor_beta | macro | 股票收益率对 Shibor 隔夜利率变化的 60 日回归系数 | ✗ 失败 (3 问题) |
| plrc_12 | momentum | 12日收盘价格与日期线性回归系数 | ✓ 通过 |
| vwma_20 | money_flow | 20日成交量加权移动平均 | ✓ 通过 |
| combined_factor | multi_factor | 多因子组合因子 | ✓ 通过 |
| north_net_inflow | northbound | 北向资金净流入 | ✗ 失败 (3 问题) |
| percentile_20 | price_position | 20日价格分位数（当前价格在20日区间中的位置） | ✓ 通过 |
| qlib_alpha158_CORD5 | qlib | Qlib Alpha158 因子: CORD5 | ✗ 失败 (3 问题) |
| fixed_asset_ratio | quality | 固定资产比率 = (固定资产 + 工程物资 + 在建工程) / 总资产 | ✗ 失败 (3 问题) |

## 问题详情

### P0 - 崩溃/异常

| 因子 | 问题 | 日期 | 详情 |
| ---- | ---- | ---- | ---- |
| analyst_eps_growth | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_analyst_forecast' |
| analyst_eps_growth | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_analyst_forecast' |
| analyst_eps_growth | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_analyst_forecast' |
| shareholder_count_change | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_shareholder_data' |
| shareholder_count_change | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_shareholder_data' |
| shareholder_count_change | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_shareholder_data' |
| power_equipment | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_industry_classification' |
| power_equipment | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_industry_classification' |
| power_equipment | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_industry_classification' |
| amihud_illiquidity | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_stock_minute' |
| amihud_illiquidity | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_stock_minute' |
| amihud_illiquidity | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_stock_minute' |
| shibor_beta | Exception during computation | 2026-05-02 | AttributeError: 'MockDataSource' object has no attribute 'get_macro_indicator' |
| shibor_beta | Exception during computation | 2026-04-02 | AttributeError: 'MockDataSource' object has no attribute 'get_macro_indicator' |
| shibor_beta | Exception during computation | 2026-03-03 | AttributeError: 'MockDataSource' object has no attribute 'get_macro_indicator' |

### P2 - 边界问题

| 因子 | 问题 | 日期 | 详情 |
| ---- | ---- | ---- | ---- |
| growth | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| growth | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| growth | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| financial_assets | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| financial_assets | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| financial_assets | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| earnings_growth | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| earnings_growth | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| earnings_growth | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| north_net_inflow | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| north_net_inflow | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| north_net_inflow | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| qlib_alpha158_CORD5 | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| qlib_alpha158_CORD5 | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| qlib_alpha158_CORD5 | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| fixed_asset_ratio | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| fixed_asset_ratio | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| fixed_asset_ratio | Index not datetime type | 2026-03-03 | Index dtype: int64 |
