# 因子随机抽样验证报告

**生成时间**: 2026-05-23 20:05
**测试标的**: 000001.XSHE
**测试日期**: ['2024-11-28', '2024-11-27', '2024-11-26']
**抽样数量**: 20 个因子

## 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| import_error | 20 | 100.0% |

**总因子数**: 620
**抽样比例**: 3.2%

## 问题列表

### P0 - 崩溃/异常

- **mawvad**: 导入失败: No module named 'duckdb'
- **pb_ratio**: 导入失败: No module named 'duckdb'
- **total_profit_ttm**: 导入失败: No module named 'duckdb'
- **retained_earnings_per_share**: 导入失败: No module named 'duckdb'
- **operating_liability**: 导入失败: No module named 'duckdb'
- **OperateNetIncome**: 导入失败: No module named 'duckdb'
- **psy**: 导入失败: No module named 'duckdb'
- **variance_120**: 导入失败: No module named 'duckdb'
- **factor_momentum**: 导入失败: No module named 'duckdb'
- **cycle_phase**: 导入失败: No module named 'duckdb'
- **boll_width**: 导入失败: No module named 'duckdb'
- **ma_10**: 导入失败: No module named 'duckdb'
- **alpha101_006**: 导入失败: No module named 'duckdb'
- **alpha101_013**: 导入失败: No module named 'duckdb'
- **alpha101_029**: 导入失败: No module named 'duckdb'
- **alpha191_064**: 导入失败: No module named 'duckdb'
- **alpha191_136**: 导入失败: No module named 'duckdb'
- **alpha191_163**: 导入失败: No module named 'duckdb'
- **alpha191_008**: 导入失败: No module named 'duckdb'
- **alpha191_151**: 导入失败: No module named 'duckdb'

### P1 - 数值错误或警告

_无 P1 问题_

### P2 - 高 NaN 比例 (>50%)

_无 P2 问题_

## 详细结果

| 因子 | 状态 | NaN% | Mean |
|------|------|------|------|
| mawvad | import_error | N/A | N/A |
| pb_ratio | import_error | N/A | N/A |
| total_profit_ttm | import_error | N/A | N/A |
| retained_earnings_per_share | import_error | N/A | N/A |
| operating_liability | import_error | N/A | N/A |
| OperateNetIncome | import_error | N/A | N/A |
| psy | import_error | N/A | N/A |
| variance_120 | import_error | N/A | N/A |
| factor_momentum | import_error | N/A | N/A |
| cycle_phase | import_error | N/A | N/A |
| boll_width | import_error | N/A | N/A |
| ma_10 | import_error | N/A | N/A |
| alpha101_006 | import_error | N/A | N/A |
| alpha101_013 | import_error | N/A | N/A |
| alpha101_029 | import_error | N/A | N/A |
| alpha191_064 | import_error | N/A | N/A |
| alpha191_136 | import_error | N/A | N/A |
| alpha191_163 | import_error | N/A | N/A |
| alpha191_008 | import_error | N/A | N/A |
| alpha191_151 | import_error | N/A | N/A |

## 覆盖率分析

| 类别 | 因子数 | 抽样 |
|------|--------|------|
| alpha101 | 100 | ✓ |
| alpha191 | 182 | ✓ |
| barra | 1 | ✗ |
| financial | 2 | ✗ |
| gs_quant | 1 | ✗ |
| guosheng | 23 | ✗ |
| intraday | 13 | ✗ |
| momentum | 24 | ✗ |
| news | 2 | ✗ |
| quality | 3 | ✗ |
| return_derived | 6 | ✗ |
| risk_factors | 5 | ✗ |
| sentiment | 2 | ✗ |
| technical | 62 | ✓ |
| unknown | 158 | ✓ |
| valuation | 1 | ✗ |
| volatility | 7 | ✗ |
| volume | 28 | ✗ |

## 抽样因子列表

1. mawvad
2. pb_ratio
3. total_profit_ttm
4. retained_earnings_per_share
5. operating_liability
6. OperateNetIncome
7. psy
8. variance_120
9. factor_momentum
10. cycle_phase
11. boll_width
12. ma_10
13. alpha101_006
14. alpha101_013
15. alpha101_029
16. alpha191_064
17. alpha191_136
18. alpha191_163
19. alpha191_008
20. alpha191_151
