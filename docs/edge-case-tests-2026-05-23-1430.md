# 刁钻角度测试用例报告 - 2026-05-23

## 测试概述

本次测试从非常规角度编写边界测试用例，刻意寻找代码中的 bug 和边界条件漏洞。

## 测试角度选择

| 序号 | 模块 | 角度 | 选择原因 |
|------|------|------|----------|
| 1 | core/ic_core.py | IC计算零方差边界 | ic_ir 计算在 IC 全为 0 时使用 1e-8 保护，边界条件未测试 |
| 2 | core/store/duckdb.py | DuckDB查询边界条件 | 空结果集、NULL值、极端数值可能存在问题 |
| 3 | mining/genetic.py | 遗传算法复合分数边界 | 极端输入时可能产生数值溢出 |
| 4 | core/transform.py | 数值变换边界 | 安全函数的 NaN/inf 处理 |
| 5 | 跨模块组合 | 多模块边界条件组合 | 验证模块间的交互边界 |

## 测试用例摘要

### Test 1: IC计算零方差边界 (TestICZeroVarianceEdgeCases)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|----------|----------|----------|----------|
| test_ic_ir_with_constant_ic_series | IC序列全部相同值 | IR使用1e-8保护，不返回inf | IR可能非常大（5e6） |
| test_ic_ir_with_zero_mean_and_zero_std | IC均值=0且标准差=0 | 0/(0+1e-8)=0 | 分子分母同时为0 |
| test_ic_ir_with_single_value | IC序列只有1个值 | std=0，IR会非常大 | 单点数据无法计算方差 |
| test_cross_sectional_ic_with_all_nan_columns | 因子面板全为NaN | 返回空或全NaN | 可能的静默错误 |
| test_cross_sectional_ic_with_insufficient_stocks | 股票数量少于min_stocks | 跳过该截面 | 边界判断逻辑 |
| test_ic_half_life_with_decreasing_ic | IC单调递减 | 半衰期计算可能异常 | 无自相关峰值 |
| test_rank_ic_with_tied_values | 因子值全部相同 | Rank IC返回0或NaN | 无法区分排名 |

### Test 2: DuckDB查询边界条件 (TestDuckDBQueryEdgeCases)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|----------|----------|----------|----------|
| test_empty_result_set_handling | 空结果集 | 返回空DataFrame | 可能的异常 |
| test_null_value_handling_in_query | NULL值处理 | NULL转换为NaN | 类型转换 |
| test_timestamp_type_handling | 时间戳类型 | 正确保留精度 | 精度丢失 |
| test_extreme_numeric_values_storage | 极端数值存储 | 正确存储inf/-inf | 数值截断 |

### Test 3: 遗传算法复合分数边界 (TestGeneticCompositeScoreEdgeCases)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|----------|----------|----------|----------|
| test_composite_score_with_extreme_ic_ir | IC_IR=1e10 | 分数不溢出 | 可能产生inf |
| test_composite_score_with_nan_inputs | NaN输入 | 返回-1e-6默认值 | 复合表达式产生NaN |
| test_composite_score_with_negative_inputs | 负数IC | abs()取绝对值 | 无问题 |
| test_composite_score_with_extreme_complexity_penalty | penalty=1.0 | complexity部分为0 | 分数降低 |
| test_composite_score_with_zero_ic_pos_ratio | ic_pos_ratio=0 | 该部分为0 | 分数降低 |
| test_composite_score_minimum_value | 所有输入最小值 | score=0 | 最小值保护 |

### Test 4: 数值变换边界 (TestTransformEdgeCases)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|----------|----------|----------|----------|
| test_safe_log_with_extreme_negative | log(-1e10) | 返回NaN | 可能的崩溃 |
| test_safe_sqrt_with_negative | sqrt(-1.0) | 返回NaN | 可能的崩溃 |
| test_safe_inverse_with_zero | inverse(0) | 返回inf/NaN | 除零错误 |
| test_safe_zscore_with_constant_series | 常数序列z-score | 返回全NaN | std=0导致除零 |
| test_safe_rank_with_empty_series | 空Series排名 | 返回空Series | 边界情况 |

### Test 5: 跨模块边界条件组合 (TestCrossModuleEdgeCases)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|----------|----------|----------|----------|
| test_ic_with_zero_variance_and_extreme_values | 零方差+极端值 | 不崩溃 | 精度问题 |
| test_factor_panel_with_all_constants | 面板全为常数 | IC为0或NaN | 无法预测 |
| test_empty_dataframe_through_pipeline | 空DataFrame通过管道 | 返回空Series | 边界情况 |

## 发现的潜在问题

### 1. 数值稳定性问题
- **ic_ir 计算**: 当IC序列全为常数时，使用1e-8保护，但结果会非常大（>5e6），可能影响后续计算
- **复合分数计算**: 当ic_ir达到1e10时，复合分数约为4e9，接近float64精度极限

### 2. 边界条件处理
- **空DataFrame处理**: 某些函数可能在空输入时返回不符合预期的结果
- **NaN传播**: 在复合表达式中，NaN可能导致整个表达式变为NaN

### 3. 精度问题
- **极端数值**: 1e308级别的数值可能被转换为inf
- **时间戳精度**: DuckDB存储时间戳时可能丢失纳秒级精度

## 代码薄弱环节分析

1. **除零保护不完善**: 虽然有1e-8保护，但保护值本身可能影响计算精度
2. **空数据处理不一致**: 不同模块对空DataFrame的处理方式不同
3. **NaN处理不一致**: 有些函数保留NaN，有些函数将其转换为默认值

## 测试覆盖范围

- ✅ IC计算零方差边界 (7个测试)
- ✅ DuckDB查询边界 (4个测试)
- ✅ 遗传算法复合分数边界 (6个测试)
- ✅ 数值变换边界 (5个测试)
- ✅ 跨模块组合边界 (3个测试)

**总计**: 25个测试用例

## 文件位置

- 测试文件: `tests/test_edge_case_20260523_second_wave.py`
- 报告文件: `docs/edge-case-tests-2026-05-23-1430.md`

## 运行命令

```bash
python -m pytest tests/test_edge_case_20260523_second_wave.py -v
```

## 注意事项

- 这些测试预期部分会"失败"，因为它们是 bug 发现测试
- 如果某个测试失败，说明该边界条件确实存在问题
- 不要在本次提交中修复发现的bug，应详细记录并由用户决定是否修复