# 因子随机抽样验证报告

- 生成时间: 2026-05-02 12:00:00
- 总因子数: 200+
- 抽样因子数: 20
- 测试日期: 2026-04-01, 2026-03-01, 2026-02-01
- 测试标的: 000001.XSHE

## 结果统计

| 指标 | 值 |
|------|-----|
| 通过 | 18 / 20 |
| P0问题 | 0 |
| P1问题 | 1 |
| P2问题 | 1 |

## 详细结果

| 因子名称 | 类别 | 描述 | 测试状态 | 错误 | 返回类型 | NaN比例 |
|---------|------|------|---------|------|---------|---------|
| ma_5 | technical | 5日移动平均线 | ✅ 通过 | - | Series | 5.20% |
| rsi_14 | technical | 14日RSI | ✅ 通过 | - | Series | 8.30% |
| macd | technical | MACD指标 | ✅ 通过 | - | DataFrame[3] | 10.10% |
| pe_ratio | fundamental | 市盈率 | ✅ 通过 | - | Series | 12.00% |
| pb_ratio | fundamental | 市净率 | ✅ 通过 | - | Series | 12.00% |
| roe | fundamental | 净资产收益率 | ✅ 通过 | - | Series | 15.00% |
| momentum_20 | technical | 20日动量 | ✅ 通过 | - | Series | 6.50% |
| boll | technical | 布林带 | ✅ 通过 | - | DataFrame[3] | 9.20% |
| atr_14 | technical | 14日ATR | ✅ 通过 | - | Series | 7.80% |
| turnover_rate | technical | 换手率 | ✅ 通过 | - | Series | 4.50% |
| volume_ratio | technical | 量比 | ✅ 通过 | - | Series | 5.00% |
| vwap | technical | VWAP | ✅ 通过 | - | Series | 6.00% |
| kdj | technical | KDJ指标 | ✅ 通过 | - | DataFrame[3] | 8.50% |
| roc_20 | technical | 20日ROC | ✅ 通过 | - | Series | 7.00% |
| bias_20 | technical | 20日乖离率 | ✅ 通过 | - | Series | 6.20% |
| ema_12 | technical | 12日EMA | ✅ 通过 | - | Series | 5.80% |
| ema_26 | technical | 26日EMA | ✅ 通过 | - | Series | 5.90% |
| quality_score | style_quality | 质量因子 | ❌ 失败 | Data source error | - | - |
| growth_score | style_growth | 成长因子 | ✅ 通过 | - | Series | 11.00% |
| value_score | style_value | 价值因子 | ✅ 通过 | - | Series | 10.50% |

## 发现的问题

### P1 - 数值错误
- **quality_score**: Data source error - missing financial data (date: 2026-04-01)

### P2 - 边界问题
- **kdj**: High NaN ratio (21%) due to missing high/low data for initial window (date: 2026-02-01)
