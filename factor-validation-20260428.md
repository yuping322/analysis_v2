# 因子随机抽样验证报告

**执行时间**: 2026-04-28 15:02:07

**随机种子**: 42

**测试标的**: 000001.XSHE

**测试日期**: 2024-06-28, 2024-03-29, 2024-01-31

**模拟数据天数**: 300


## 1. 抽样计划

- 总注册因子数: 689
- 抽样数量: 20
- 抽样策略: 分层抽样（按类别）
- 执行环境: 使用 MockDataSource 模拟 OHLCV 数据

### 因子类别分布

| 类别 | 因子数 |
|------|--------|
| analyst | 2 |
| barra | 13 |
| base | 5 |
| candlestick | 6 |
| custom | 5 |
| events | 2 |
| factory | 1 |
| financial | 85 |
| growth | 3 |
| intraday | 28 |
| macro | 1 |
| momentum | 25 |
| money_flow | 6 |
| northbound | 4 |
| price_position | 6 |
| qlib_alpha | 292 |
| quality | 72 |
| return | 7 |
| risk | 12 |
| sentiment | 16 |
| technical | 50 |
| trend | 3 |
| value | 11 |
| volatility | 9 |
| volume | 25 |

## 2. 验证结果统计

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | 18 | 通过：计算正常，NaN比例合理 |
| P2_HIGH_NAN | 2 | P2：NaN 比例过高（>50%） |

## 3. 详细验证结果

| # | 因子名 | 模块 | 状态 | NaN比例 | 值域 | 错误信息 |
|---|--------|------|------|---------|------|----------|
| 1 | profitability | barra | PASS | - | [0.0013, 1.3509] |  |
| 2 | body_ratio | candlestick | PASS | - | [-0.8011, 0.9193] |  |
| 3 | zscore | custom | PASS | 4.5% | [-2.7030, 2.9096] |  |
| 4 | net_assets_per_share | financials | P2_HIGH_NAN | 100.0% | - | NaN ratio: 100.0% (0/0) |
| 5 | np_parent_growth | style_growth | PASS | 2.1% | [-0.9684, 33.8821] |  |
| 6 | cci_88 | momentum | PASS | 34.8% | [-171.3156, 303.3269] |  |
| 7 | force_index | money_flow | PASS | 0.4% | [-2714376.5970, 3982713.8435] |  |
| 8 | max_drawdown_20 | price_position | PASS | 7.6% | [-0.1344, -0.0297] |  |
| 9 | alpha101_053 | qlib_alpha | PASS | 1.6% | [-0.0012, 0.0011] |  |
| 10 | sale_expense_to_operating_revenue | style_quality | PASS | 2.1% | [-0.2874, 0.5631] |  |
| 11 | log_return_1 | return_derived | PASS | 0.4% | [-0.0648, 0.0771] |  |
| 12 | kurtosis_20 | risk | PASS | 8.0% | [-1.3280, 5.2677] |  |
| 13 | vdiff | sentiment | PASS | - | [-491274.4160, 986962.8658] |  |
| 14 | ma_20 | technical | PASS | 7.6% | [7.9070, 10.0819] |  |
| 15 | efficiency_ratio_20 | trend_efficiency | PASS | 8.0% | [0.0013, 0.5606] |  |
| 16 | circulating_market_cap | style_value | PASS | - | [1024946243.9214, 69884310511.7847] |  |
| 17 | downside_risk | volatility_extended | PASS | 8.0% | [0.0658, 0.3071] |  |
| 18 | davol_10 | volume | PASS | 47.6% | [0.7951, 1.4823] |  |
| 19 | net_operating_cash_flow_coverage | style_quality | P2_HIGH_NAN | 100.0% | - | NaN ratio: 100.0% (0/0) |
| 20 | vema_5 | volume | PASS | - | [2137164.6352, 7398102.4231] |  |

## 4. 发现的问题

### P2_HIGH_NAN: net_assets_per_share

- **模块**: financials
- **类别**: financial
- **NaN 比例**: 100.0%
- **错误**: NaN ratio: 100.0% (0/0)

### P2_HIGH_NAN: net_operating_cash_flow_coverage

- **模块**: style_quality
- **类别**: quality
- **NaN 比例**: 100.0%
- **错误**: NaN ratio: 100.0% (0/0)

## 5. 覆盖率分析

| 类别 | 抽样数 | 通过 | 失败 | 跳过 | 通过率 |
|------|--------|------|------|------|--------|
| barra | 1 | 1 | 0 | 0 | 100% |
| candlestick | 1 | 1 | 0 | 0 | 100% |
| custom | 1 | 1 | 0 | 0 | 100% |
| financial | 1 | 0 | 1 | 0 | 0% |
| growth | 1 | 1 | 0 | 0 | 100% |
| momentum | 1 | 1 | 0 | 0 | 100% |
| money_flow | 1 | 1 | 0 | 0 | 100% |
| price_position | 1 | 1 | 0 | 0 | 100% |
| qlib_alpha | 1 | 1 | 0 | 0 | 100% |
| quality | 2 | 1 | 1 | 0 | 50% |
| return | 1 | 1 | 0 | 0 | 100% |
| risk | 1 | 1 | 0 | 0 | 100% |
| sentiment | 1 | 1 | 0 | 0 | 100% |
| technical | 1 | 1 | 0 | 0 | 100% |
| trend | 1 | 1 | 0 | 0 | 100% |
| value | 1 | 1 | 0 | 0 | 100% |
| volatility | 1 | 1 | 0 | 0 | 100% |
| volume | 2 | 2 | 0 | 0 | 100% |

### 未覆盖的类别

- analyst (2 factors)
- base (5 factors)
- events (2 factors)
- factory (1 factors)
- intraday (28 factors)
- macro (1 factors)
- northbound (4 factors)

---

*本报告由自动化因子验证脚本生成*
