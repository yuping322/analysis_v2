# 因子随机抽样验证报告

**生成时间**: 2026-05-02 03:06:52
**随机种子**: 42
**测试标的**: 000001.XSHE

## 摘要

- 总因子数: 20
- 抽样因子数: 20
- 通过: 0 (0.0%)
- 失败: 20 (100.0%)

### 问题统计

- P0 (崩溃/异常): 60
- P1 (数值错误): 0
- P2 (边界问题): 0

## 抽样因子列表

| 因子名称 | 类别 | 描述 | 状态 |
|---------|------|------|------|
| mfi_14 | technical | 14日资金流量指标 | ✗ 失败 (3 问题) |
| macd | technical | MACD指标 | ✗ 失败 (3 问题) |
| roc_12 | technical | 12日变动率 | ✗ 失败 (3 问题) |
| ema_26 | technical | 26日指数移动平均线 | ✗ 失败 (3 问题) |
| boll | technical | 布林带 | ✗ 失败 (3 问题) |
| bias_24 | technical | 24日乖离率 | ✗ 失败 (3 问题) |
| momentum_10 | technical | 10日动量 | ✗ 失败 (3 问题) |
| adx_14 | technical | 14日平均趋向指标 | ✗ 失败 (3 问题) |
| rsi_6 | technical | 6日RSI | ✗ 失败 (3 问题) |
| bias_12 | technical | 12日乖离率 | ✗ 失败 (3 问题) |
| volatility_20 | technical | 20日历史波动率 | ✗ 失败 (3 问题) |
| atr_14 | technical | 14日平均真实波幅 | ✗ 失败 (3 问题) |
| ma_10 | technical | 10日移动平均线 | ✗ 失败 (3 问题) |
| bias_6 | technical | 6日乖离率 | ✗ 失败 (3 问题) |
| ma_20 | technical | 20日移动平均线 | ✗ 失败 (3 问题) |
| obv | technical | 能量潮指标 | ✗ 失败 (3 问题) |
| rsi_14 | technical | 14日RSI | ✗ 失败 (3 问题) |
| kdj | technical | KDJ指标 | ✗ 失败 (3 问题) |
| ma_5 | technical | 5日移动平均线 | ✗ 失败 (3 问题) |
| ema_12 | technical | 12日指数移动平均线 | ✗ 失败 (3 问题) |

## 问题详情

### P0 - 崩溃/异常

| 因子 | 问题 | 日期 | 详情 |
|------|------|------|------|
| mfi_14 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| mfi_14 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| mfi_14 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| macd | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| macd | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| macd | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| roc_12 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| roc_12 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| roc_12 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_26 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_26 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_26 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| boll | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| boll | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| boll | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_24 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_24 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_24 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| momentum_10 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| momentum_10 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| momentum_10 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| adx_14 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| adx_14 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| adx_14 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_6 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_6 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_6 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_12 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_12 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_12 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| volatility_20 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| volatility_20 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| volatility_20 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| atr_14 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| atr_14 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| atr_14 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_10 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_10 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_10 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_6 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_6 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| bias_6 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_20 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_20 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_20 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| obv | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| obv | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| obv | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_14 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_14 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| rsi_14 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| kdj | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| kdj | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| kdj | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_5 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_5 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ma_5 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_12 | Exception during computation | 2026-05-01 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_12 | Exception during computation | 2026-04-24 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
| ema_12 | Exception during computation | 2026-04-17 | RuntimeError: 数据源未初始化，请先调用 DataSourceContext.set_data_source() |
