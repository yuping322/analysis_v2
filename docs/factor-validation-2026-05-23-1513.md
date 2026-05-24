# 因子随机抽样验证报告

**生成时间**: 2026-05-23 15:13:03
**验证模式**: 静态分析（依赖库不可用）
**随机种子**: 42

## 1. 执行摘要

| 状态 | 数量 | 说明 |
|------|------|------|
| ✓ 通过 | 16 | 静态分析无问题 |
| ◐ 警告 | 4 | 存在潜在问题 |
| ✗ 问题 | 0 | 需要修复 |

**通过率**: 16/20 (80%)

## 2. 环境状态

| 依赖 | 状态 |
|------|------|
| duckdb | ✓ 已安装 |
| akshare | ✓ 已安装 |
| tushare | ✓ 已安装 |
| baostock | ✗ 缺失 |
| talib | ✗ 缺失 |
| pandas | ✓ 已安装 |
| numpy | ✓ 已安装 |

## 3. 因子发现统计

总计发现: **796** 个 FactorBase 子类

| 文件 | 因子数 |
|------|--------|
| analysis_v2/factors/qlib_alpha.py | 292 |
| analysis_v2/factors/financials.py | 80 |
| analysis_v2/factors/style_quality.py | 70 |
| analysis_v2/factors/technical.py | 53 |
| analysis_v2/factors/guosheng.py | 38 |
| analysis_v2/factors/momentum.py | 25 |
| analysis_v2/factors/volume.py | 23 |
| analysis_v2/factors/barra.py | 15 |
| analysis_v2/factors/commercial/financial_ratios.py | 15 |
| analysis_v2/factors/commercial/financial_ratios_extra.py | 15 |
| analysis_v2/factors/sentiment.py | 14 |
| analysis_v2/factors/news_factors.py | 14 |
| analysis_v2/factors/risk.py | 12 |
| analysis_v2/factors/style_value.py | 11 |
| analysis_v2/factors/volatility_extended.py | 9 |

## 4. 抽样详情

| # | 因子类 | 文件 | 状态 | 问题/警告 |
|---|--------|------|------|----------|
| 1 | IntermittencyFactor | intraday_volatility.py | ✓ OK | - |
| 2 | LogReturn1Factor | return_derived.py | ✓ OK | - |
| 3 | MarketCapFactor | style_value.py | ◐ 警告 | 使用 astype 转换类型可能导致精度损失 |
| 4 | UpDownRatioFactor | intraday_distribution.py | ✓ OK | - |
| 5 | EfficiencyRatio20Factor | trend_efficiency.py | ✓ OK | - |
| 6 | AbsReturnAutocorrFactor | intraday_autocorr.py | ✓ OK | - |
| 7 | _YoYTotEquityFactor | guosheng.py | ✓ OK | - |
| 8 | ZScoreFactor | custom.py | ◐ 警告 | 使用 astype 转换类型可能导致精度损失 |
| 9 | MAWVADFactor | sentiment.py | ✓ OK | - |
| 10 | NewsSentimentFactor | news_sentiment_factor.py | ◐ 警告 | 使用 fillna 可能掩盖 NaN 问题 |
| 11 | VolumeSkewnessFactor | intraday_price_volume.py | ✓ OK | - |
| 12 | OperatingCycleFactor | financials.py | ◐ 警告 | 使用 astype 转换类型可能导致精度损失 |
| 13 | ShareholderCountChangeFactor | events.py | ✓ OK | - |
| 14 | QlibAlphaFactor | qlib_factors.py | ✓ OK | - |
| 15 | GSRollingSharpeFactor | gs_quant_factors.py | ✓ OK | - |
| 16 | KDJFactor | technical.py | ✓ OK | - |
| 17 | NewsHeatRankFactor | news_factors.py | ✓ OK | - |
| 18 | AiGenFactor | ai_gen_factors.py | ✓ OK | - |
| 19 | IndicatorFactor | factory.py | ✓ OK | - |
| 20 | OBVSlopeFactor | money_flow.py | ✓ OK | - |

## 5. 问题详情

### MarketCapFactor

**文件**: `analysis_v2/factors/style_value.py`

**警告**:
- 使用 astype 转换类型可能导致精度损失

### ZScoreFactor

**文件**: `analysis_v2/factors/custom.py`

**描述**: RSRS Z-Score因子（阻力支撑相对强度Z分数）

**警告**:
- 使用 astype 转换类型可能导致精度损失

### NewsSentimentFactor

**文件**: `analysis_v2/factors/news_sentiment_factor.py`

**警告**:
- 使用 fillna 可能掩盖 NaN 问题

### OperatingCycleFactor

**文件**: `analysis_v2/factors/financials.py`

**警告**:
- 使用 astype 转换类型可能导致精度损失


## 6. 测试信息

- **测试标的**: 000001.XSHE
- **测试日期**: 2024-11-29, 2024-11-22, 2024-11-15
- **测试方法**: 静态代码分析

## 7. 后续建议

1. 在配置好环境的机器上执行完整验证
2. 检查依赖库的安装情况
3. 对发现问题的因子进行代码审查
4. 建议安装 duckdb, akshare, baostock 等数据源依赖