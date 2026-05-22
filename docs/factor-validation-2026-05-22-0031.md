# 因子随机抽样验证报告

**执行时间**: 2026-05-22 00:31:37
**验证方法**: 静态代码分析
**工作目录**: /tmp/wt-factor-validation-20260522-0025

## 执行摘要

由于运行时依赖（pandas, numpy, duckdb等）未安装，本次验证采用静态代码分析方法。

- **扫描因子总数**: 561
- **抽样验证数量**: 20 个
- **抽样随机种子**: 42

## 验证结果统计

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | 5 | 代码结构完整，无问题 |
| WARN | 13 | 存在警告（如缺少异常处理） |
| FAIL | 2 | 函数式因子，compute 由 IndicatorFactor 自动生成 |

## 因子类别分布

| 类别 | 数量 |
|------|------|
| technical | 99 |
| financial | 88 |
| quality | 68 |
| guosheng | 59 |
| talib | 53 |
| intraday | 28 |
| momentum | 25 |
| gs_quant | 25 |
| sentiment | 18 |
| barra | 15 |
| news | 14 |
| risk_factors | 12 |
| valuation | 11 |
| volatility | 9 |
| events | 7 |
| return_derived | 7 |
| macro | 6 |
| custom | 5 |
| general | 5 |
| northbound | 4 |

## 抽样因子详细结果

| # | 因子名称 | 类别 | 状态 | 因子类 | 计算方法 | 异常处理 | 行数 |
|---|----------|------|------|--------|---------|---------|------|
| 1 | aroon_up_25 | momentum | WARN | ✓ | compute | ✗ | 821 |
| 2 | factor_momentum | custom | PASS | ✓ | compute | ✓ | 426 |
| 3 | MAC5 | technical | PASS | ✓ | compute | ✓ | 1163 |
| 4 | total_asset_turnover_rate | quality | WARN | ✓ | compute | ✗ | 3943 |
| 5 | maximum_margin | quality | WARN | ✓ | compute | ✗ | 3943 |
| 6 | vwma_20 | technical | PASS | ✓ | evaluate* | ✓ | 178 |
| 7 | total_asset_growth_rate | financial | WARN | ✓ | compute | ✗ | 2954 |
| 8 | gs_ivol_60 | guosheng | PASS | ✓ | compute | ✓ | 1222 |
| 9 | operating_revenue_per_share_ttm | financial | WARN | ✓ | compute | ✗ | 2954 |
| 10 | gs_skewness | gs_quant | FAIL | ✓ | IndicatorFactor* | ✓ | 624 |
| 11 | administration_expense_ttm | financial | WARN | ✓ | compute | ✗ | 2954 |
| 12 | adjusted_profit | financial | WARN | ✓ | compute | ✗ | 2954 |
| 13 | roa_ebit_ttm | financial | WARN | ✓ | compute | ✗ | 2954 |
| 14 | liquidity | quality | WARN | ✓ | compute | ✗ | 3943 |
| 15 | operating_profit_ratio | quality | WARN | ✓ | compute | ✗ | 3943 |
| 16 | yoy_total_assets | guosheng | PASS | ✓ | compute | ✓ | 1222 |
| 17 | peg | financial | WARN | ✓ | compute | ✗ | 2954 |
| 18 | cfo_to_ev | quality | WARN | ✓ | compute | ✗ | 3943 |
| 19 | gs_drawdown_duration | gs_quant | FAIL | ✓ | IndicatorFactor* | ✓ | 624 |
| 20 | long_debt_to_working_capital_ratio | quality | WARN | ✓ | compute | ✗ | 3943 |

注：
- `compute`: 标准因子计算方法
- `evaluate`: 新版因子计算方法（基于 ctx/group_labels）
- `IndicatorFactor*`: 函数式因子注册，compute 由 factory.py 的 IndicatorFactor 自动生成

## 发现的问题

### 说明

本次抽样发现两类情况：

**1. 函数式因子注册（需运行时验证）**
- gs_skewness 和 gs_drawdown_duration 使用 IndicatorFactor 模式注册，compute 方法由 factory.py 自动生成
- 静态分析无法验证自动生成的 compute 方法，需运行时测试

**2. 缺少异常处理（代码质量）**

以下 13 个因子缺少 try/except 错误处理，建议补充：

| 因子名称 | 模块 | 类别 |
|----------|------|------|
| aroon_up_25 | momentum.py | momentum |
| total_asset_turnover_rate | style_quality.py | quality |
| maximum_margin | style_quality.py | quality |
| total_asset_growth_rate | financials.py | financial |
| operating_revenue_per_share_ttm | financials.py | financial |
| administration_expense_ttm | financials.py | financial |
| adjusted_profit | financials.py | financial |
| roa_ebit_ttm | financials.py | financial |
| liquidity | style_quality.py | quality |
| operating_profit_ratio | style_quality.py | quality |
| peg | financials.py | financial |
| cfo_to_ev | style_quality.py | quality |
| long_debt_to_working_capital_ratio | style_quality.py | quality |

## 覆盖率分析

- **已验证模块**: 8 个
- **已验证类别**: 7 个（momentum, custom, technical, quality, financial, guosheng, gs_quant）
- **类别覆盖率**: 33.3%（7/21 个类别）

## 建议

1. **运行时验证**: 安装依赖后进行运行时测试
   - 确认 IndicatorFactor 自动生成的 compute 方法正常工作
   - 验证 vwma_20 的 evaluate 方法正常执行

2. **添加异常处理**: 为缺少 try/except 的 13 个因子添加错误处理

3. **扩大抽样**: 本次仅覆盖 33% 的类别，建议后续扩大抽样范围以覆盖更多因子

