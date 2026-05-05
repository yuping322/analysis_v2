# 因子随机抽样验证报告

生成时间: 2026-04-29 15:09:18

## 执行环境
- 工作目录: /tmp/wt-factor-validation-20260429-1503
- Python: 3.10.12
- 验证类型: 静态代码分析

## 抽样计划
- 总因子数: 651 (注册表中)
- 抽样数量: 20
- 随机种子: 42
- 测试标的: 000001.XSHE
- 测试日期: 2026-04-23, 2026-04-24, 2026-04-27

## 验证结果统计

| 状态 | 数量 |
|------|------|
| OK | 16 |
| WARNING | 4 |
| ERROR | 0 |

## 详细结果

| 因子 | 文件 | 状态 | 问题 |
|------|------|------|------|
| kurtosis_120 | risk.py | WARNING | Incomplete exception handling |
| sharpe_ratio_120 | risk.py | WARNING | Incomplete exception handling |
| combined_factor | custom.py | WARNING | Incomplete exception handling |
| zscore_slope | custom.py | WARNING | Incomplete exception handling |
| analyst_consensus_strength | analyst.py | OK | - |
| analyst_eps_growth | analyst.py | OK | - |
| circulating_cap | style_value.py | OK | - |
| capitalization | style_value.py | OK | - |
| return_autocorr | intraday_autocorr.py | OK | - |
| half_life | intraday_autocorr.py | OK | - |
| realized_volatility | intraday.py | OK | - |
| intraday_skewness | intraday.py | OK | - |
| cci_6 | technical.py | OK | - |
| average_share_turnover_annual | technical.py | OK | - |
| dividend_yield_trailing | events.py | OK | - |
| shareholder_count_change | events.py | OK | - |
| money_flow_20 | volume.py | OK | - |
| davol_5 | volume.py | OK | - |
| distance_to_low_20 | price_position.py | OK | - |
| distance_to_high_20 | price_position.py | OK | - |

## 发现的问题

### P1: 数值错误或潜在问题
- **kurtosis_120**: Contains NaN references (may cause issues)
- **sharpe_ratio_120**: Contains NaN references (may cause issues)
- **combined_factor**: Contains NaN references (may cause issues)
- **zscore_slope**: Contains NaN references (may cause issues)

## 覆盖率分析

| 类别 | 因子数 | 抽样数 | 覆盖率 |
|------|--------|--------|--------|
| analyst | 2 | 2 | 100.0% |
| barra | 5 | 0 | 0.0% |
| candlestick | 5 | 0 | 0.0% |
| custom | 5 | 2 | 40.0% |
| events | 2 | 2 | 100.0% |
| financials | 61 | 0 | 0.0% |
| gs_quant | 25 | 0 | 0.0% |
| intraday | 2 | 2 | 100.0% |
| intraday_autocorr | 5 | 2 | 40.0% |
| intraday_distribution | 4 | 0 | 0.0% |
| intraday_pattern | 4 | 0 | 0.0% |
| intraday_price_volume | 5 | 0 | 0.0% |
| intraday_volatility | 5 | 0 | 0.0% |
| macro | 1 | 0 | 0.0% |
| momentum | 25 | 0 | 0.0% |
| money_flow | 5 | 0 | 0.0% |
| northbound | 4 | 0 | 0.0% |
| price_position | 5 | 2 | 40.0% |
| qlib_alpha | 292 | 0 | 0.0% |
| return_derived | 7 | 0 | 0.0% |
| risk | 5 | 2 | 40.0% |
| sentiment | 16 | 0 | 0.0% |
| style_quality | 3 | 0 | 0.0% |
| style_value | 5 | 2 | 40.0% |
| technical | 50 | 1 | 2.0% |
| technical_talib | 53 | 0 | 0.0% |
| trend_efficiency | 3 | 0 | 0.0% |
| volatility_extended | 9 | 0 | 0.0% |
| volume | 23 | 2 | 8.7% |
| volume_extended | 2 | 0 | 0.0% |

## 注意事项
本报告基于静态代码分析生成，未执行实际因子计算。
环境缺少akshare等数据源依赖，无法进行运行时验证。