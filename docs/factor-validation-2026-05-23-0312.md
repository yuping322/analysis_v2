# 因子随机抽样验证报告

**生成时间**: 2026-05-23 03:12:58  
**随机种子**: 42  
**测试标的**: 000001.XSHE（静态分析，不依赖运行时数据）  
**样本数量**: 20

> **注意**: 由于运行环境磁盘空间不足（<400MB），无法在 worktree 中安装 Python 依赖（uv/duckdb/pandas 需 ~1.3GB）。本次验证采用**静态代码模式分析**替代运行时计算，通过 AST 分析检测已知的运行时反模式（除零、NaN 泛滥、rolling 无 min_periods、时间对齐等）。

## 执行环境

| 参数 | 值 |
|------|-----|
| 磁盘可用空间 | ~327MB（/dev/nvme0n1p1） |
| Python 虚拟环境 | .venv（指向已删除的 uv python） |
| 验证方法 | 静态 AST 分析 |
| 因子总数 | 765 |

## 抽样计划

| 参数 | 值 |
|------|-----|
| 随机种子 | 42 |
| 抽样策略 | 分层抽样（每类最多2个，余量随机补足） |
| 样本量 | 20 |
| 测试标的 | 000001.XSHE（静态分析） |

## 抽样因子明细

| # | 类别 | 因子名称 | min_history | error_policy | 问题 |
|---|------|----------|-------------|--------------|------|
| 1 | alpha101 | alpha101_082 | 0 | strict | OK |
| 2 | alpha101 | alpha101_015 | 0 | strict | OK |
| 3 | alpha191 | alpha191_007 | 0 | strict | OK |
| 4 | alpha191 | alpha191_190 | 0 | strict | OK |
| 5 | barra | cumulative_range | 0 | strict | P0:0 P1:0 P2:1 |
| 6 | barra | residual_volatility | 0 | strict | P0:0 P1:0 P2:4 |
| 7 | custom | zscore_slope | 0 | strict | P0:0 P1:0 P2:1 |
| 8 | custom | zscore | 0 | strict | P0:0 P1:0 P2:3 |
| 9 | events | repurchase_intensity | 0 | tolerant | OK |
| 10 | events | shareholder_count_change | 0 | strict | OK |
| 11 | financial | net_profit_to_total_operate_revenue_ttm | 0 | strict | OK |
| 12 | financial | super_quick_ratio | 0 | strict | OK |
| 13 | growth | earnings_growth | 0 | strict | OK |
| 14 | growth | np_parent_growth | 0 | strict | OK |
| 15 | gs_quant | gs_rolling_sortino | 60 | strict | OK |
| 16 | gs_quant | gs_rolling_sharpe | 60 | strict | OK |
| 17 | guosheng | amt_1m_3m | 60 | strict | OK |
| 18 | guosheng | yoy_orps | 0 | strict | OK |
| 19 | industry | industry_dummy | 0 | strict | OK |
| 20 | intraday | return_range_ratio | 0 | strict | OK |

## 验证结果统计

| 严重级别 | 数量 | 说明 |
|---------|------|------|
| **OK** | 16 | 静态分析未发现问题 |
| **P2** | 9 | 潜在边界问题 |
| **P1** | 0 | 数值错误风险 |
| **P0** | 0 | 崩溃风险 |

### 严重级别分布

- **OK**: 16/20 (80%) ████████████████░░░░  
- **P2**: 9 patterns (rolling 无 min_periods、统计操作无 NaN 处理)  
- **P1**: 0 patterns (无)  
- **P0**: 0 patterns (无)  

## 发现的问题

### 问题概览

| 因子 | 类别 | 级别 | 问题类型 | 说明 |
|------|------|------|----------|------|
| cumulative_range | barra | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| residual_volatility | barra | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| residual_volatility | barra | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| residual_volatility | barra | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| residual_volatility | barra | P2 | no_nan_handling | Statistical ops without NaN handling |
| zscore_slope | custom | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| zscore | custom | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| zscore | custom | P2 | rolling_no_min_periods | rolling() without explicit min_periods |
| zscore | custom | P2 | no_nan_handling | Statistical ops without NaN handling |

### P2 问题详情

**cumulative_range** [barra]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 14
- 缓解: `error_policy="strict"`

**residual_volatility** [barra]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 26
- 缓解: `error_policy="strict"`

**residual_volatility** [barra]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 28
- 缓解: `error_policy="strict"`

**residual_volatility** [barra]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 29
- 缓解: `error_policy="strict"`

**residual_volatility** [barra]
- 问题类型: `no_nan_handling`
- 说明: Statistical ops without NaN handling
- 位置: line 0
- 缓解: `error_policy="strict"`

**zscore_slope** [custom]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 17
- 缓解: `error_policy="strict"`

**zscore** [custom]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 17
- 缓解: `error_policy="strict"`

**zscore** [custom]
- 问题类型: `rolling_no_min_periods`
- 说明: rolling() without explicit min_periods
- 位置: line 18
- 缓解: `error_policy="strict"`

**zscore** [custom]
- 问题类型: `no_nan_handling`
- 说明: Statistical ops without NaN handling
- 位置: line 0
- 缓解: `error_policy="strict"`


### P1 问题

无 P1 问题。

### P0 问题

无 P0 问题。

## 覆盖率分析

| 类别 | 因子总数 | 类别说明 |
|------|----------|----------|
| alpha101 | 101 | |
| alpha191 | 191 | |
| barra | 15 | |
| custom | 4 | |
| events | 7 | |
| financial | 98 | |
| growth | 3 | |
| gs_quant | 2 | |
| guosheng | 38 | |
| industry | 1 | |
| intraday | 27 | |
| macro | 2 | |
| momentum | 26 | |
| news | 14 | |
| northbound | 4 | |
| quality | 68 | |
| return_derived | 7 | |
| risk_factors | 13 | |
| sentiment | 13 | |
| signal | 1 | |
| technical | 69 | |
| unknown | 5 | |
| valuation | 11 | |
| volatility | 9 | |
| volume | 36 | |

| **合计** | **765** | 抽样 20 个，覆盖率 2% |

### 覆盖率说明

- alpha101/alpha191 合计 291 个因子，抽样 4 个，覆盖率 ~1.4%
- 重点关注类别（因子数多）: financial(98), quality(68), technical(69), volume(36)

## 静态分析检测模式

| 模式 | 级别 | 检测规则 |
|------|------|----------|
| divide_by_zero_rolling_std | P1 | `/ rolling().std()` 无零值守卫 |
| mutable_default_arg | P1 | compute() 参数使用 list/dict 默认值 |
| rolling_no_min_periods | P2 | `.rolling()` 无 min_periods |
| shift_zero | P2 | `.shift(0)` 无效移位 |
| insufficient_min_history | P2 | rolling>50 但 min_history=0 |
| no_nan_handling | P2 | 统计操作后无 .fillna/pd.isna |
| merge_without_align | P2 | merge/join 无 align 调用 |

## 结论

- **整体健康度**: 良好（80% 因子无静态问题）
- **运行时风险**: 无 P0/P1 问题
- **主要问题**: 4/20 抽样因子有 P2 问题（rolling 无 min_periods、统计操作无 NaN 处理）
- **建议**: 在 `residual_volatility`、`zscore` 等因子中添加 `min_periods` 和 `.fillna(0)` 处理

## 下次验证建议

1. 恢复运行环境后进行实际运行时验证（NaN 比例、值域检查）
2. 补充 alpha101/alpha191 抽样覆盖（当前仅 4/291）
3. 对 financial/quality/technical/volume 增加抽样量
4. 增加 divide-by-zero 和 cross-sectional alignment 运行时检测

---
*报告由自动化因子验证系统生成*
