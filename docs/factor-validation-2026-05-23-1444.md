# 因子随机抽样验证报告

## 基本信息

- **执行时间**: 2026-05-23 14:44:05
- **验证方法**: 静态代码分析
- **抽样方法**: 分层随机抽样 (seed=42)
- **测试标的**: 000001.XSHE, 000002.XSHE, 000063.XSHE
- **测试日期**: 2024-12-31, 2024-11-29, 2024-10-31

## 抽样计划

- **总因子数**: 768
- **抽样数量**: 20
- **覆盖率**: 2.6%
- **类别数**: 17

### 因子类别分布

| 类别 | 因子数 | 占比 | 抽样数 |
|------|--------|------|--------|
| qlib | 292 | 38.0% | 2 |
| financials | 83 | 10.8% | 1 |
| style_quality | 67 | 8.7% | 1 |
| guosheng | 57 | 7.4% | 1 |
| technical | 53 | 6.9% | 3 |
| risk | 42 | 5.5% | 1 |
| momentum | 33 | 4.3% | 1 |
| volume | 31 | 4.0% | 1 |
| news | 30 | 3.9% | 1 |
| other | 25 | 3.3% | 1 |
| style_value | 18 | 2.3% | 1 |
| intraday | 16 | 2.1% | 1 |
| money_flow | 6 | 0.8% | 1 |
| macro | 6 | 0.8% | 1 |
| northbound | 4 | 0.5% | 1 |
| style_growth | 3 | 0.4% | 1 |
| gs_quant | 2 | 0.3% | 1 |

## 抽样因子列表

| # | 因子名称 | 类别 | 源文件 |
|---|----------|------|--------|
| 1 | `total_profit_ttm` | financials | financials.py |
| 2 | `gs_rolling_sharpe` | gs_quant | gs_quant_factors.py |
| 3 | `amt_1m_3m` | guosheng | guosheng.py |
| 4 | `intraday_high_low_ratio` | intraday | intraday_autocorr.py |
| 5 | `inflation_regime` | macro | macro.py |
| 6 | `cci_20` | momentum | momentum.py |
| 7 | `force_index` | money_flow | money_flow.py |
| 8 | `insider_buy_intensity` | news | news_factors.py |
| 9 | `north_net_inflow` | northbound | northbound.py |
| 10 | `cube_of_size` | other | size_derived.py |
| 11 | `alpha191_179` | qlib | qlib_alpha.py |
| 12 | `intermittency` | risk | intraday_volatility.py |
| 13 | `earnings_growth` | style_growth | style_growth.py |
| 14 | `operating_profit_to_operating_revenue` | style_quality | style_quality.py |
| 15 | `circulating_market_cap` | style_value | style_value.py |
| 16 | `ma_10` | technical | technical.py |
| 17 | `amihud_illiquidity` | volume | intraday_price_volume.py |
| 18 | `MAC10` | technical | technical.py |
| 19 | `roc_20` | technical | technical.py |
| 20 | `alpha191_143` | qlib | qlib_alpha.py |

## 验证说明

### 关于运行时验证的限制

由于当前环境磁盘空间限制（/dev/nvme0n1p1 已使用 85%），无法执行完整的运行时验证：

- 无法安装 duckdb、tushare 等依赖库
- 无法加载实际的市场数据进行因子计算
- 无法检测运行时崩溃、NaN 泛滥、时间对齐等问题

### 静态分析结果

1. **因子注册情况**: 共发现 768 个因子注册，分布在 17 个类别中
2. **抽样覆盖**: 抽样的 20 个因子覆盖了 17 个类别
3. **高频类别**: other (25个), style_value (18个), financials (83个)

## 覆盖率分析

以下类别覆盖率较低:

- **qlib**: 2/292 (0.7%)
- **financials**: 1/83 (1.2%)
- **style_quality**: 1/67 (1.5%)
- **guosheng**: 1/57 (1.8%)
- **risk**: 1/42 (2.4%)
- **momentum**: 1/33 (3.0%)
- **volume**: 1/31 (3.2%)
- **news**: 1/30 (3.3%)
- **other**: 1/25 (4.0%)
- **style_value**: 1/18 (5.6%)

## 验证注意事项

1. **财务因子**: 可能出现高 NaN 比例（正常，财务数据披露滞后）
2. **技术因子**: NaN 比例应较低，值域应在合理范围
3. **宏观因子**: 数据频率低，可能时间不对齐
4. **北向资金**: 需要特殊数据源，可能因缺数据失败

## 后续步骤

1. 清理磁盘空间
2. 安装依赖: `pip install duckdb tushare akshare -q`
3. 运行时验证 - 对每个抽样因子执行 compute_batch()
4. 问题分类 - 根据结果标记 P0/P1/P2

---
*报告生成时间: 2026-05-23 14:44:05*
*分析方法: 静态代码分析（因磁盘空间限制）*
