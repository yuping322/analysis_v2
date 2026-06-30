# 因子清单 & 评估结果

## 已评估的补充因子（29面板，26通过）

### 1. 防御基本面（7因子）
| 因子 | IC | IR | 评估 |
|------|----|----|------|
| quality_profitability | +0.16 | 1.05 | ✅ 正收益占比偏离，强信号 |
| quality_raw | +0.11 | 0.70 | ✅ 波动率调整收益，中等 |
| quality_price_stability | +0.01 | 0.03 | ⚠️ CV稳定度，信号弱 |
| value_earnings_yield | -0.01 | -0.03 | ⚠️ 1/PE，信号弱（估值数据穿透后冻结） |
| value_book_to_price | -0.01 | -0.05 | ⚠️ 同上 |
| value_sales_to_price | +0.01 | 0.04 | ⚠️ 仅48只股票可用 |
| value_cashflow_to_price | +0.02 | 0.13 | ⚠️ 仅48只股票可用 |

**问题**: 价值+分红因子因估值数据断裂（2026-05-08起49天空白）基本失效。
**方案**: 需回填估值数据后重新评估。

### 2. PIN/VPIN 知情交易（11因子）
| 因子 | IC | IR | 评估 |
|------|----|----|------|
| order_imbalance_5 | +0.34 | 1.57 | ✅ 最强短期订单不平衡 |
| order_imbalance_10 | +0.24 | 1.15 | ✅ |
| vpin_5 | +0.11 | 0.58 | ✅ |
| amihud_illiq | ~-0.01 | -0.08 | ❌ 非流动性溢价不明显 |

**结论**: 短期订单不平衡(5日)是优异的 alpha 因子。

### 3. Baker-Wurgler 情绪（8因子）
| 因子 | IC | IR | 评估 |
|------|----|----|------|
| sentiment_streak_up_3 | +0.30 | 2.17 | ✅ 连板强度，最佳情绪因子 |
| sentiment_amount_abnormality | +0.25 | 1.26 | ✅ 成交额异常 |
| sentiment_vol_abnormality | +0.23 | 1.10 | ✅ 成交量异常 |
| sentiment_streak_down_3 | -0.26 | -2.11 | ✅ 连跌反向信号 |

**结论**: 短期连板+成交异常是最有效的情绪因子。

## 四维度因子联合分析框架

```
防御得分 = quality_raw + quality_profitability + sharpe_60d
        + value_earnings_yield + value_book_to_price  
        + dividend_stability
Alpha得分 = price_1m + order_imbalance_5 + vpin_5 + obv_net_flow
SMB得分 = -size(ln mcap proxy)  [小盘暴露]
题材得分 = sentiment_streak_up + sentiment_vol_abnormality + sentiment_amount_abnormality
```
