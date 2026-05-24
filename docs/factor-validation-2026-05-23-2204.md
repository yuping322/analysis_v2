# 因子随机抽样验证报告

**生成时间**: 2026-05-23 22:04:40
**随机种子**: 42

## 执行概要

| 项目 | 数值 |
|------|------|
| 总因子数 | 598 |
| 抽样数量 | 20 |
| 类别数 | 30 |
| 模块数 | 31 |

## 抽样计划

### 按类别分布

| 类别 | 总数 | 抽样数 | 覆盖率 |
|------|------|--------|--------|
| barra | 13 | 1 | 7.7% |
| candlestick | 5 | 1 | 20.0% |
| custom | 5 | 1 | 20.0% |
| events | 5 | 1 | 20.0% |
| financials | 38 | 1 | 2.6% |
| gs_quant_factors | 2 | 1 | 50.0% |
| guosheng | 25 | 1 | 4.0% |
| intraday | 1 | 1 | 100.0% |
| intraday_autocorr | 4 | 1 | 25.0% |
| intraday_distribution | 4 | 1 | 25.0% |
| intraday_pattern | 4 | 1 | 25.0% |
| intraday_price_volume | 5 | 1 | 20.0% |
| intraday_volatility | 6 | 1 | 16.7% |
| macro | 6 | 1 | 16.7% |
| momentum | 24 | 1 | 4.2% |
| money_flow | 6 | 1 | 16.7% |
| news_factors | 14 | 1 | 7.1% |
| news_sentiment_factor | 2 | 1 | 50.0% |
| northbound | 4 | 1 | 25.0% |
| price_position | 6 | 1 | 16.7% |
| qlib_alpha | 292 | 0 | 0.0% |
| return_derived | 7 | 0 | 0.0% |
| risk | 12 | 0 | 0.0% |
| sentiment | 11 | 0 | 0.0% |
| style_quality | 3 | 0 | 0.0% |
| style_value | 8 | 0 | 0.0% |
| technical | 52 | 0 | 0.0% |
| volatility_extended | 9 | 0 | 0.0% |
| volume | 23 | 0 | 0.0% |
| volume_extended | 2 | 0 | 0.0% |

### 抽样因子列表

| # | 因子名称 | 类别 | 模块 | 别名 |
|---|----------|------|------|------|
| 1 | leverage | barra | barra | leverage, 杠杆 |
| 2 | body_ratio | candlestick | candlestick | BODY_RATIO |
| 3 | zscore | custom | custom | zscore, ZSCORE, RSRS_Z |
| 4 | performance_surprise | events | events | PERF_SURPRISE |
| 5 | net_asset_per_share | financials | financials | 每股净资产_pershare |
| 6 | gs_rolling_sharpe | gs_quant_factors | gs_quant_factors | - |
| 7 | yoy_eps_q | guosheng | guosheng | yoy_eps_q |
| 8 | intraday_skewness | intraday | intraday | intraday_skew, 日内偏度 |
| 9 | return_autocorr | intraday_autocorr | intraday_autocorr | ret_ac1, 收益率自相关 |
| 10 | tail_ratio | intraday_distribution | intraday_distribution | tail_index, 肥尾比率 |
| 11 | opening_return | intraday_pattern | intraday_pattern | open_ret, 开盘收益率 |
| 12 | vwap_deviation | intraday_price_volume | intraday_price_volume | vwap_dev, 量价偏离 |
| 13 | realized_variance | intraday_volatility | intraday_volatility | realized_var, 已实现方差 |
| 14 | inflation_regime | macro | macro | 通胀状态, 物价周期 |
| 15 | cci_88 | momentum | momentum | CCI88 |
| 16 | price_vwma_ratio | money_flow | money_flow | PRICE_VWMA_RATIO |
| 17 | insider_net_ratio | news_factors | news_factors | INSIDER_NET |
| 18 | news_sentiment_score | news_sentiment_factor | news_sentiment_factor | NEWS_SENTIMENT |
| 19 | north_flow_ratio | northbound | northbound | NORTH_FLOW_RATIO |
| 20 | max_drawdown_20 | price_position | price_position | MAX_DRAWDOWN_20 |

## 测试日期

- 2024-01-15
- 2024-06-20
- 2024-12-30

## 测试标的

- 000001.XSHE (平安银行)

## 验证结果

### 静态代码分析结果

由于 VM 磁盘空间不足 (9.8G/9.3G 已用)，无法安装 duckdb、pyarrow 等依赖包，运行时验证无法执行。以下基于静态代码分析的评估：

#### 因子分类评估

| # | 因子 | 依赖数据源 | min_history | 潜在问题 |
|---|------|------------|-------------|----------|
| 1 | leverage | get_financial (balance) | 0 | ✓ 财务因子，NaN 比例可能较高 |
| 2 | body_ratio | get_stock_daily (OHLCV) | 0 | ✓ 正常 |
| 3 | zscore | get_stock_daily (high/low) | 36 | ✓ 两阶段滚动窗口 |
| 4 | performance_surprise | get_performance_forecast | 0 | ✓ 事件驱动，容错模式 |
| 5 | net_asset_per_share | get_financial (balance+income) | 0 | ✓ 财务因子，NaN 比例可能较高 |
| 6 | gs_rolling_sharpe | get_stock_daily | 60 | ✓ 正常 |
| 7 | yoy_eps_q | get_financial (income) | 0 | ✓ 财务因子 |
| 8 | intraday_skewness | get_stock_minute | 0 | ⚠ 需要 5 分钟数据 |
| 9 | return_autocorr | get_stock_minute | 0 | ⚠ 需要 5 分钟数据 |
| 10 | tail_ratio | get_stock_minute | 0 | ⚠ 需要 5 分钟数据 |
| 11 | opening_return | get_stock_minute + get_stock_daily | 0 | ⚠ 需要 5 分钟数据 |
| 12 | vwap_deviation | get_stock_minute | 0 | ⚠ 需要 5 分钟数据 |
| 13 | realized_variance | get_stock_minute | 0 | ⚠ 需要 5 分钟数据 |
| 14 | inflation_regime | get_cpi_data | 0 | ⚠ 宏观数据依赖 |
| 15 | cci_88 | get_stock_daily | 88 | ✓ 正常 |
| 16 | price_vwma_ratio | get_stock_daily | 20+250 | ✓ 正常 |
| 17 | insider_net_ratio | get_insider_trade | 0 | ⚠ 特定数据源 |
| 18 | news_sentiment_score | wallstreetcn-quick | 0 | ⚠ 外部 API |
| 19 | north_flow_ratio | get_north_money_holdings | 0 | ⚠ 北向数据源 |
| 20 | max_drawdown_20 | get_stock_daily | 20 | ✓ 正常 |

### 问题分类

#### P2: 边界条件问题

**日内因子数据依赖问题 (P2)**
- `intraday_skewness`, `return_autocorr`, `tail_ratio`, `opening_return`, `vwap_deviation`, `realized_variance`
- 问题：需要 5 分钟分钟 K 线数据 (`get_stock_minute`)
- 风险：数据不可用时返回空 Series，测试日期若为非交易日会失败

**外部数据源依赖 (P2)**
- `inflation_regime`：依赖 CPI 数据
- `insider_net_ratio`：依赖内部人交易数据
- `news_sentiment_score`：依赖 wallstreetcn 新闻 API
- `north_flow_ratio`：依赖北向资金持仓数据
- 风险：数据源不可用时因子会返回空 Series

#### 正常因子 (无需关注)

- `leverage`, `body_ratio`, `zscore`, `gs_rolling_sharpe`, `cci_88`, `price_vwma_ratio`, `max_drawdown_20`
- 这些因子依赖标准日线数据 (`get_stock_daily`) 或财务数据 (`get_financial`)
- 代码结构清晰，有适当的错误处理

## 覆盖率分析

### 按模块因子分布

| 模块 | 因子数 | 说明 |
|------|--------|------|
| qlib_alpha | 292 | Alpha101/191 系列因子 |
| technical | 52 | 技术指标因子 |
| financials | 38 | 财务指标因子 |
| volume | 23 | 成交量类因子 |
| barra | 13 | Barra 风格因子 |
| risk | 12 | 风险因子 |
| momentum | 24 | 动量因子 |
| style_quality | 3 | 质量风格因子 |
| style_value | 8 | 价值风格因子 |

### 高覆盖需求模块

1. **qlib_alpha (292 个因子)**：抽样覆盖率为 0%，建议增加抽样比例
2. **technical (52 个因子)**：抽样覆盖率为 0%，建议增加抽样比例
3. **financials (38 个因子)**：抽样覆盖率仅 2.6%，财务因子 NaN 比例需重点关注

## 建议

1. **增加日内因子测试**：创建专门的日内因子测试脚本，验证 5 分钟数据可用性
2. **增加数据源探测**：在因子计算前检测数据源可用性，返回适当警告
3. **增加 qlib_alpha 和 technical 抽样**：这两个模块因子数量大，覆盖率不足
4. **关注财务因子 NaN 问题**：financials 类别因子数最多但抽样最少，NaN 泛滥风险需验证
5. **添加因子健康度监控**：记录因子计算的 NaN 比例、计算时间等指标

## 已知限制

- VM 磁盘空间不足 (9.8G/9.3G 已用)，无法安装额外依赖
- duckdb、pyarrow 等核心依赖未安装，无法执行运行时验证
- 本报告基于静态代码分析生成
