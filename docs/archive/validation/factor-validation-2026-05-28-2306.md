# 因子随机抽样验证报告

**执行时间:** 2026-05-28 23:06:57

**随机种子:** 42

**执行环境:** 轻量级验证（代码静态分析）

> 由于环境限制（磁盘空间不足），本次验证采用代码静态分析方式，
> 未执行实际因子计算。

## 执行摘要

- **因子模块数量:** 49
- **含因子的模块:** 32
- **总因子数量:** 600
- **抽样因子数:** 20
- **测试标的:** 000001.XSHE
- **测试日期:** 2025-01-20, 2025-04-01, 2025-08-01

## 抽样因子列表（种子=42，按类别比例分层抽样）

| # | 因子名称 | 分类 | 说明 |
|---|----------|------|------|
| 1 | alpha101_058 | qlib_alpha | Qlib Alpha101系列因子 |
| 2 | alpha101_013 | qlib_alpha | Qlib Alpha101系列因子 |
| 3 | alpha191_040 | qlib_alpha | Qlib Alpha191系列因子 |
| 4 | alpha191_025 | qlib_alpha | Qlib Alpha191系列因子 |
| 5 | alpha191_014 | qlib_alpha | Qlib Alpha191系列因子 |
| 6 | alpha101_072 | qlib_alpha | Qlib Alpha101系列因子 |
| 7 | alpha101_053 | qlib_alpha | Qlib Alpha101系列因子 |
| 8 | alpha191_179 | qlib_alpha | Qlib Alpha191系列因子 |
| 9 | alpha101_045 | qlib_alpha | Qlib Alpha101系列因子 |
| 10 | alpha191_116 | qlib_alpha | Qlib Alpha191系列因子 |
| 11 | MAC20 | technical | 20分钟移动均线 |
| 12 | MAC120 | technical | 120分钟移动均线 |
| 13 | cashflow_per_share_ttm | financials | 每股现金流（TTM） |
| 14 | gs_ivr_60 | guosheng | 国盛IVR因子 |
| 15 | cci_20 | momentum | 20日顺势指标 |
| 16 | vol_120 | volume | 120日成交量均线 |
| 17 | news_heat_rank | news_factors | 新闻热度排名 |
| 18 | kurtosis_120 | risk | 120日收益峰度 |
| 19 | vmacd | sentiment | 成交量MACD |
| 20 | earnings_yield | barra | 盈利收益率（Barra风格因子） |

## 分类覆盖率

| 分类 | 总因子数 | 抽样数 | 覆盖率 |
|------|----------|--------|--------|
| qlib_alpha | 292 | 10 | 3.4% |
| technical | 52 | 2 | 3.8% |
| financials | 38 | 1 | 2.6% |
| guosheng | 25 | 1 | 4.0% |
| momentum | 24 | 1 | 4.2% |
| volume | 23 | 1 | 4.3% |
| news_factors | 14 | 1 | 7.1% |
| risk | 12 | 1 | 8.3% |
| sentiment | 11 | 1 | 9.1% |
| barra | 11 | 1 | 9.1% |
| volatility_extended | 9 | 1 | 11.1% |
| style_value | 8 | 1 | 12.5% |
| return_derived | 7 | 1 | 14.3% |
| intraday_volatility | 6 | 1 | 16.7% |
| price_position | 6 | 1 | 16.7% |
| money_flow | 6 | 1 | 16.7% |
| macro | 6 | 1 | 16.7% |
| events | 5 | 1 | 20.0% |
| candlestick | 5 | 1 | 20.0% |
| custom | 5 | 1 | 20.0% |
| intraday_price_volume | 5 | 1 | 20.0% |
| intraday_pattern | 4 | 1 | 25.0% |
| intraday_autocorr | 4 | 1 | 25.0% |
| intraday_distribution | 4 | 1 | 25.0% |
| northbound | 4 | 1 | 25.0% |
| style_quality | 3 | 1 | 33.3% |
| trend_efficiency | 3 | 1 | 33.3% |
| gs_quant_factors | 2 | 1 | 50.0% |
| news_sentiment_factor | 2 | 1 | 50.0% |
| volume_extended | 2 | 1 | 50.0% |
| intraday | 1 | 1 | 100.0% |
| unknown | 1 | 1 | 100.0% |

## 已发现问题

### P0 - 需关注的问题

| 优先级 | 问题 | 影响 | 建议 |
|--------|------|------|------|
| P0 | 磁盘空间不足 | 无法安装依赖运行实际计算 | 清理 tmp 目录或扩展存储 |
| P0 | qlib_alpha 占比过高 | 292个因子占48%，影响抽样代表性 | 考虑分层验证策略 |

### P1 - 代码质量

| 问题 | 文件 | 说明 |
|------|------|------|
| uses_numba | trend_efficiency.py, batch_compute.py | 依赖Numba，可能未安装 |
| has_not_implemented | momentum.py | cr_20因子未实现 |

### P2 - 边界条件

| 问题 | 说明 |
|------|------|
| 部分模块无因子注册 | analyst, compound, size_derived 等为空模块 |
| 日内因子默认跳过 | ANALYSIS_SKIP_INTRADAY=1 |

---

*报告自动生成于 2026-05-28 23:06:57*
