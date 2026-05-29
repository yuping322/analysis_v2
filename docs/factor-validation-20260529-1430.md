# 因子随机抽样验证报告

**执行日期**: 2026-05-29
**随机种子**: 42
**验证方式**: 静态代码分析（磁盘空间限制，无法运行）

## 统计概览

| 指标 | 值 |
|------|-----|
| 因子总数 | 787 |
| 类别数 | 26 |
| 抽样数量 | 20 |
| P0 问题 | 0 |
| P1 问题 | 1 |
| P2 问题 | 8 |

## 类别分布

| 类别 | 因子数 | 占比 |
|------|-------|------|
| alpha191 | 191 | 24.3% |
| alpha101 | 101 | 12.8% |
| financial | 83 | 10.5% |
| technical | 67 | 8.5% |
| quality | 67 | 8.5% |
| unknown | 44 | 5.6% |
| guosheng | 36 | 4.6% |
| volume | 36 | 4.6% |
| intraday | 27 | 3.4% |
| momentum | 26 | 3.3% |
| barra | 17 | 2.2% |
| news | 14 | 1.8% |
| sentiment | 13 | 1.7% |
| risk_factors | 13 | 1.7% |
| valuation | 11 | 1.4% |
| volatility | 9 | 1.1% |
| return_derived | 7 | 0.9% |
| events | 7 | 0.9% |
| custom | 4 | 0.5% |
| northbound | 4 | 0.5% |
| growth | 3 | 0.4% |
| gs_quant | 2 | 0.3% |
| macro | 2 | 0.3% |
| compound | 1 | 0.1% |
| signal | 1 | 0.1% |
| industry | 1 | 0.1% |

## 抽样因子详情

| # | 因子名 | 类别 | 文件 | min_history |
|---|--------|------|------|-------------|
| 1 | VolumeKurtosisFactor | intraday | intraday_price_volume.py | 0 |
| 2 | LogReturn1Factor | return_derived | return_derived.py | 0 |
| 3 | MarketCapFactor | valuation | style_value.py | 0 |
| 4 | ROC10Factor | technical | technical.py | 0 |
| 5 | _EpsAdjustProxy | unknown | guosheng.py | 0 |
| 6 | _YoYocfFactor | guosheng | guosheng.py | 0 |
| 7 | ZScoreSlopeFactor | custom | custom.py | 0 |
| 8 | Volume1MFactor | momentum | momentum.py | 0 |
| 9 | ARBRFactor | sentiment | sentiment.py | 0 |
| 10 | VolumeZScore20Factor | volume | volume_extended.py | 0 |
| 11 | CashflowPerShareTTMFactor | financial | financials.py | 0 |
| 12 | SaleExpenseTTMFactor | financial | financials.py | 0 |
| 13 | RestrictedUnlockImpactFactor | events | events.py | 0 |
| 14 | GSRollingSharpeFactor | gs_quant | gs_quant_factors.py | 0 |
| 15 | NewsSentimentTrendFactor | news | news_factors.py | 0 |
| 16 | Alpha101_012 | alpha101 | qlib_alpha.py | 0 |
| 17 | Alpha101_028 | alpha101 | qlib_alpha.py | 0 |
| 18 | Alpha191_060 | alpha191 | qlib_alpha.py | 0 |
| 19 | Alpha191_130 | alpha191 | qlib_alpha.py | 0 |
| 20 | Alpha191_155 | alpha191 | qlib_alpha.py | 0 |

## 发现问题

### P1 - 数值错误或类型错误
- **_EpsAdjustProxy**: Missing compute method - 因子 _EpsAdjustProxy 同时缺少 compute 和 compute_batch 方法

### P2 - 边界条件问题
- **_EpsAdjustProxy**: Missing category - 因子 _EpsAdjustProxy 未定义 category 属性
- **CashflowPerShareTTMFactor**: Large factor file - 文件 financials.py 大小 271.8KB (>150KB)
- **SaleExpenseTTMFactor**: Large factor file - 文件 financials.py 大小 271.8KB (>150KB)
- **Alpha101_012**: Large factor file - 文件 qlib_alpha.py 大小 591.3KB (>150KB)
- **Alpha101_028**: Large factor file - 文件 qlib_alpha.py 大小 591.3KB (>150KB)
- **Alpha191_060**: Large factor file - 文件 qlib_alpha.py 大小 591.3KB (>150KB)
- **Alpha191_130**: Large factor file - 文件 qlib_alpha.py 大小 591.3KB (>150KB)
- **Alpha191_155**: Large factor file - 文件 qlib_alpha.py 大小 591.3KB (>150KB)

## 覆盖率分析

基于抽样的因子类别分布：

| 类别 | 抽样数 | 覆盖率 |
|------|--------|--------|
| alpha191 | 3 | 1.6% |
| financial | 2 | 2.4% |
| alpha101 | 2 | 2.0% |
| intraday | 1 | 3.7% |
| return_derived | 1 | 14.3% |
| valuation | 1 | 9.1% |
| technical | 1 | 1.5% |
| unknown | 1 | 2.3% |
| guosheng | 1 | 2.8% |
| custom | 1 | 25.0% |
| momentum | 1 | 3.8% |
| sentiment | 1 | 7.7% |
| volume | 1 | 2.8% |
| events | 1 | 14.3% |
| gs_quant | 1 | 50.0% |
| news | 1 | 7.1% |

## 注意事项

1. 由于磁盘空间限制，未能安装依赖进行运行时验证
2. 本报告基于静态代码分析
3. 建议在本地环境中运行完整测试以验证：
   - 因子计算不抛出异常
   - NaN 比例不超过 50%
   - 索引为日期类型且时间对齐
   - 值域合理
