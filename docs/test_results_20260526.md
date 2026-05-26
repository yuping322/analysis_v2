# 测试结果分析报告

**运行日期**: 2026-05-26
**测试总数**: 约2000+
**失败/错误总数**: 100+

---

## 一、失败/错误汇总

### 按错误类型分类

| 错误类型 | 数量 | 主要原因 |
|----------|------|----------|
| **ImportError** | ~25 | 缺少导出的类/函数（重命名或删除后未更新导出） |
| **TypeError** | ~15 | API签名变更（参数缺失或新增参数） |
| **AssertionError** | ~30 | 业务逻辑/预期值不匹配 |
| **AttributeError** | ~10 | 缺少类方法（API变更） |
| **Failed** | ~8 | 测试断言失败 |
| **ValueError** | ~8 | 数据形状不匹配 |
| **KeyError** | ~4 | 缺少列/索引 |

---

## 二、分类问题详情

### 1. ImportError 类问题（缺少导出）

#### 问题描述
多个类/函数被重命名或移动，但 `__init__.py` 未更新导出。

| 文件 | 缺失导入 | 可能位置 |
|------|----------|----------|
| `test_edge_case_20260526.py` | `PositionSide` | `analysis_v2.core.types` |
| `test_edge_case_20260526_final.py` | `align_panels` | `analysis_v2.factor_batch.panel_utils` |
| `test_edge_case_20260526_final.py` | `FactorExpressionEvaluator` | `analysis_v2.factor_batch.expr_evaluator` |
| `test_edge_case_20260526_late.py` | `rank_panel` | `analysis_v2.factor_batch.panel_utils` |
| `test_edge_case_20260526_刁钻角度_final.py` | `FactorExpressionEvaluator` | `analysis_v2.factors.expression.evaluator` |
| `test_edge_case_factor_batch_20260523.py` | `BatchEngine` | 需确认位置 |
| `test_numerical_stability_20260525.py` | `stoch` | `analysis_v2.indicators.indicators` |
| `test_api_contract_audit_20260523.py` | `get_index_components` | `analysis_v2.data` |

#### 解决方案
1. 检查目标模块，确认类/函数是否存在
2. 更新 `__init__.py` 添加导出
3. 或修复测试中的导入路径

---

### 2. TypeError 类问题（API签名变更）

#### 问题描述
函数/类的 `__init__` 签名发生变化，新增参数或必需参数。

| 文件 | 测试 | 问题 |
|------|------|------|
| `test_edge_case_20260525.py` | `TestLimitUpDownSignalEdgeCases` | `LimitUpDownSignal.__init__()` 不接受 `window` 参数 |
| `test_edge_case_20260525.py` | `TestExpressionEvaluatorEdgeCases` | `ExprEvaluator.__init__()` 缺少 `panel` 参数 |
| `test_equivalence_style_quality.py` | `maximum_margin` | 返回 `Series` 而非预期格式 |
| `contract/test_api_contract_audit_20260524.py` | `test_compute_batch_signature_matches_factor_base` | `compute_batch()` 签名不匹配 |
| `contract/test_api_contract_audit_20260524.py` | `test_factor_base_init_accepts_kwargs` | 不接受 `dependencies` 参数 |
| `contract/test_api_contract_audit_20260525.py` | `TushareDataSource` 5个方法 | 缺少必需参数 |
| `test_edge_case_factor_batch_20260523.py` | `TestDataCacheEdgeCases` | `SessionDataSource.__init__()` 缺少参数 |
| `test_edge_case_20260524_anomaly.py` | `test_holdings_snapshot_zero_shares_after_sell` | `get_stock_daily` 签名变更 |

#### 解决方案
1. 确认正确的函数签名
2. 更新测试以匹配新API
3. 或恢复原有的API设计

---

### 3. AssertionError 类问题（预期值不匹配）

#### 问题描述
测试期望的值与实际值不符。

| 文件 | 测试 | 问题 |
|------|------|------|
| `test_edge_case_surgical_20260523.py` | `test_zscore_divide_by_zero` | 除以0应产生NaN |
| `test_equivalence_barra_events.py` | `cumulative_range`, `historical_sigma` | 数值精度差异（1e-17级别） |
| `test_equivalence_financials_1.py` | `PEG` | 值差异大（2e+02） |
| `test_equivalence_financials_2.py` | `long_term_predicted_earnings_growth` | 值差异（3e-01） |
| `test_equivalence_misc.py` | `analyst_eps_growth`, `analyst_consensus_strength` | 值差异（nan, 9e-02） |
| `test_equivalence_style_quality.py` | `MLEV`, `roa_ttm_8y` | 值差异 |
| `backtesting/test_rolling_window.py` | 3个rolling测试 | 断言失败 |
| `evaluation/test_factor_evaluation.py` | IC/IR相关4个测试 | 值不匹配 |
| `test_factor_batch.py` | `test_defaults` | workers默认值5而非2 |
| `test_guosheng_factors.py` | 5个测试 | 因子数量/名称不匹配 |
| `test_numerical_stability_20260525.py` | NaN/inf传播相关4个测试 | 数值传播行为不符合预期 |

#### 解决方案
1. 数值精度问题：使用 `np.isclose()` 或放宽容差
2. 业务逻辑问题：确认正确的预期值
3. API变更问题：更新测试以匹配新实现

---

### 4. AttributeError 类问题（缺少类方法）

#### 问题描述
类缺少某些方法。

| 文件 | 测试 | 缺失方法 |
|------|------|----------|
| `test_edge_case_20260526_late.py` | `TestSignalAccumulatorEdgeCases` | `add_signal`, `get_state` |
| `test_edge_case_20260523_v2.py` | `TestPanelContextMemoryEdgeCases` | `put` |
| `test_edge_case_20260523_v3.py` | `TestPanelContextMemoryEdgeCases` | `put` (6个测试) |
| `test_edge_case_20260523_v3.py` | `TestConcurrentFactorAccess` | `put` (2个测试) |

#### 解决方案
1. 确认 `PanelContext` 和 `SignalAccumulator` 是否有该方法
2. 更新测试或添加缺失的方法

---

### 5. SignalAccumulator API变更

多个测试期望 `SignalAccumulator` 有 `add_signal()` 方法，但实际不存在。

```
tests/test_edge_case_20260526_late.py:
- test_signal_accumulator_rapid_updates_same_key
- test_signal_accumulator_update_after_finalize
- test_signal_accumulator_memory_growth
- test_signal_accumulator_empty_state
```

---

### 6. PanelContext API变更

测试期望 `PanelContext` 有 `put()` 方法，但实际不存在。

```
tests/test_edge_case_20260523_v2.py:
- test_cache_key_collision_between_dates

tests/test_edge_case_20260523_v3.py:
- test_cache_key_collision_between_dates
- test_cache_memory_growth_with_large_data
- test_clear_cache_thread_safety
- test_concurrent_put_operations
- test_simultaneous_factor_compute_requests
- test_cache_invalidation_race_condition
```

---

### 7. FactorExpressionEvaluator 导入问题

多个测试文件尝试从旧路径导入 `FactorExpressionEvaluator`：

| 文件 | 导入路径 |
|------|----------|
| `test_edge_case_20260526_final.py` | `analysis_v2.factor_batch.expr_evaluator` |
| `test_edge_case_20260526_刁钻角度_final.py` | `analysis_v2.factors.expression.evaluator` |

---

### 8. 数值稳定性问题

| 测试 | 问题 |
|------|------|
| `test_numerical_stability_20260525.py::test_nan_in_returns` | NaN传播行为不符合预期 |
| `test_numerical_stability_20260525.py::test_inf_in_returns` | inf传播行为不符合预期 |
| `test_numerical_stability_20260525.py::test_inf_propagation_in_ma` | MA中inf传播不符合预期 |
| `test_numerical_stability_20260525.py::test_cumulative_return_precision` | 累积收益精度不匹配 |
| `test_edge_case_20260523_final.py::test_float_overflow_detection` | 浮点溢出检测失败 |
| `test_edge_case_20260523_v2.py::test_float_overflow_detection` | 浮点溢出检测失败 |
| `test_edge_case_20260523_v3.py::test_multiply_extreme_magnitude_factors` | 极值乘法产生inf/nan |

---

### 9. Guosheng因子配置问题

| 测试 | 问题 |
|------|------|
| `test_guosheng_factors.py::test_total_factor_count` | 期望59个因子，实际63个 |
| `test_guosheng_factors.py::test_no_extra_unexpected_factors` | 发现意外因子 |
| `test_guosheng_factors.py::test_all_expected_in_guosheng` | 缺少 `current_ratio`, `roe` |
| `test_guosheng_factors.py::test_all_proxy_targets_exist` | 缺少 `amihud_illiquidity` |
| `test_guosheng_factors.py::test_no_proxy_self_reference` | 引用未知因子 |

---

### 10. 其他问题

| 文件 | 测试 | 问题 |
|------|------|------|
| `test_edge_case_20260524_刁钻角度.py` | `test_rsi_divergence_single_extremum_only` | RSI背离检测失败 |
| `test_edge_case_20260524_刁钻角度.py` | `test_safe_divide_with_inf_in_numerator` | inf/finite应返回inf |
| `test_edge_case_20260524_刁钻角度.py` | `test_factor_computer_with_nan_in_index` | 索引长度不匹配 |
| `test_edge_case_20260525.py` | `test_group_rolling_constant_values` | 断言失败 |
| `test_edge_case_20260525.py` | `test_ic_ir_with_single_value` | IR不应为NaN |
| `test_edge_case_20260526_late.py` | `test_multiindex_with_nan_in_level` | 断言 `31 == 30` 失败 |
| `test_edge_case_20260526_late.py` | `test_fdr_negative_pvalues` | 负p值应报错 |
| `test_edge_case_20260526_刁钻角度_final.py` | `test_panel_single_row_per_stock` | Series真值歧义 |
| `test_edge_case_20260526_刁钻角度_final.py` | `test_panel_identical_values_across_stocks` | 断言失败 |
| `test_edge_case_20260526_刁钻角度_final.py` | `test_cumulative_sum_overflow` | 累积和应溢出到inf |
| `test_edge_case_20260526_刁钻角度_final.py` | `test_log_of_zero_and_negative` | 缺少 `isna` 方法 |
| `test_edge_case_backtesting_deep_20260526.py` | `test_rank_with_inf_values` | 断言失败 |

---

## 三、按文件统计

| 文件 | 失败数 | 主要问题类型 |
|------|--------|--------------|
| `tests/contract/test_api_contract_audit_20260524.py` | 4 | TypeError, AssertionError |
| `tests/contract/test_api_contract_audit_20260525.py` | 8 | TypeError, AssertionError |
| `tests/test_edge_case_20260526.py` | 1 | ImportError |
| `tests/test_edge_case_20260524_anomaly.py` | 1 | ImportError |
| `tests/test_edge_case_20260524_刁钻角度.py` | 3 | AssertionError, ValueError |
| `tests/test_edge_case_20260525.py` | 10 | TypeError, AssertionError |
| `tests/test_edge_case_20260526_final.py` | 7 | ImportError |
| `tests/test_edge_case_20260526_late.py` | 10 | ImportError, AttributeError, Failed |
| `tests/test_edge_case_20260526_刁钻角度_final.py` | 10 | ImportError, AssertionError, NameError |
| `tests/test_edge_case_backtesting_deep_20260526.py` | 1 | Failed |
| `tests/test_edge_case_surgical_20260523.py` | 1 | AssertionError |
| `tests/test_equivalence_barra_events.py` | 2 | Failed (数值精度) |
| `tests/test_equivalence_financials_1.py` | 1 | Failed |
| `tests/test_equivalence_financials_2.py` | 1 | Failed |
| `tests/test_equivalence_misc.py` | 2 | Failed |
| `tests/test_equivalence_style_quality.py` | 4 | Failed, AttributeError |
| `tests/test_edge_case_20260510.py` | 1 | AssertionError |
| `tests/test_edge_case_20260518.py` | 1 | AssertionError |
| `tests/test_edge_case_20260523_final.py` | 4 | AssertionError, ValueError |
| `tests/test_edge_case_20260523_v2.py` | 4 | AssertionError, AttributeError |
| `tests/test_edge_case_20260523_v3.py` | 9 | AssertionError, AttributeError, IndexError |
| `tests/test_edge_case_bar_builder_20260523.py` | 1 | AssertionError |
| `tests/test_edge_case_evaluation_20260523.py` | 3 | TypeError, KeyError, AssertionError |
| `tests/test_edge_case_factor_batch_20260523.py` | 16 | ValueError, TypeError, ImportError |
| `tests/test_edge_case_final_20260523.py` | 5 | ValueError, AssertionError, TypeError |
| `tests/test_edge_case_ic_stability_20260523.py` | 2 | ValueError |
| `tests/test_edge_case_ml_batch_mining.py` | 2 | AssertionError |
| `tests/test_edge_case_signal_accumulator_20260523.py` | 1 | AssertionError |
| `tests/backtesting/test_rolling_window.py` | 3 | AssertionError |
| `tests/evaluation/test_factor_evaluation.py` | 4 | AssertionError |
| `tests/test_api_contract.py` | 1 | AssertionError |
| `tests/test_api_contract_audit_20260523.py` | 1 | ImportError |
| `tests/test_factor_batch.py` | 1 | AssertionError |
| `tests/test_guosheng_factors.py` | 5 | AssertionError, ValueError |
| `tests/test_numerical_stability_20260525.py` | 5 | AssertionError, ImportError |

---

## 四、根本原因分析

### 1. 主要原因：重构后未同步更新

- **ImportError (25+)**: 类/函数被重命名或移动到新模块，但：
  - 旧模块的 `__init__.py` 未更新导出
  - 测试未更新导入路径

- **TypeError (15+)**: API签名变更但测试未同步更新
  - `SessionDataSource.__init__()` 参数变化
  - `TushareDataSource` 多个方法签名变更
  - `ExprEvaluator.__init__()` 新增必需参数
  - `LimitUpDownSignal.__init__()` 移除 `window` 参数

- **AttributeError (10+)**: 类方法被重命名或移除
  - `PanelContext.put()` → 未知方法名
  - `SignalAccumulator.add_signal()` → 未知方法名

### 2. 次要原因：测试预期值与实现不符

- **数值稳定性测试**: 测试期望特定的NaN/inf传播行为，但实现不同
- **精度测试**: 数值精度差异（通常在1e-15级别，可接受）
- **业务逻辑测试**: 预期值（如VaR、RSI）可能需要重新验证

### 3. 根因：测试与代码不同步

1. 代码重构时未更新相关测试
2. 测试文件与主代码分开维护，导致不一致
3. 部分测试是"探索性"的，在代码变更后未及时清理

---

## 五、建议修复优先级

### P0 - 阻塞性问题（需要立即修复）

1. **ImportError - 缺失导出**
   - 修复 `PositionSide`, `align_panels`, `rank_panel`, `FactorExpressionEvaluator` 的导出
   - 位置：`analysis_v2.factor_batch.panel_utils`, `analysis_v2.factor_batch.expr_evaluator`

2. **TypeError - TushareDataSource方法签名**
   - 5个方法缺少必需参数定义

### P1 - 高优先级问题

3. **AttributeError - SignalAccumulator.add_signal()**
   - 4个测试失败

4. **AttributeError - PanelContext.put()**
   - 8个测试失败

5. **TypeError - ExprEvaluator缺少panel参数**
   - 3个测试失败

### P2 - 中优先级问题

6. **数值稳定性测试**
   - NaN/inf传播行为不一致

7. **精度测试**
   - 考虑使用 `np.isclose()` 放宽容差

### P3 - 低优先级问题

8. **Guosheng因子配置**
   - 需要更新预期值

9. **其他业务逻辑断言**
   - 需要review确认预期值是否正确

---

## 六、详细失败清单

### 完整失败列表（按文件分组）

#### tests/contract/test_api_contract_audit_20260524.py
```
1. test_commercial_factors_return_series_not_dataframe - AssertionError
2. test_expression_factor_validates_expression_syntax - AssertionError (SyntaxError vs ValueError)
3. test_factor_base_init_accepts_kwargs - TypeError (unexpected keyword argument 'dependencies')
4. test_compute_batch_signature_matches_factor_base - TypeError (missing arguments)
```

#### tests/contract/test_api_contract_audit_20260525.py
```
5. test_full_impl_adapter_has_required_methods[get_stock_daily-tushare] - TypeError
6. test_full_impl_adapter_has_required_methods[get_financial-tushare] - TypeError
7. test_full_impl_adapter_has_required_methods[get_valuation-tushare] - TypeError
8. test_full_impl_adapter_has_required_methods[get_market_spot-tushare] - TypeError
9. test_full_impl_adapter_has_required_methods[get_trading_calendar-tushare] - TypeError
10. test_baostock_partial_implementation_awareness - AssertionError
11. test_baostock_get_index_components_return_type - AssertionError
12. test_tushare_get_market_spot_returns_dataframe - AssertionError
```

#### tests/test_edge_case_20260526.py
```
13. COLLECTION ERROR - cannot import 'PositionSide' from 'analysis_v2.core.types'
```

#### tests/test_edge_case_20260526_final.py
```
14. test_panel_utils_single_row - ImportError (align_panels)
15. test_panel_utils_single_column - ImportError
16. test_panel_utils_all_nan - ImportError
17. test_panel_utils_mismatched_dates - ImportError
18. test_expression_division_by_small_number - ImportError
19. test_expression_very_deep_nesting - ImportError
20. test_expression_unknown_function - ImportError
```

#### tests/test_edge_case_20260526_late.py
```
21. test_multiindex_with_nan_in_level - Failed
22. test_multiindex_mismatched_levels - ValueError
23. test_signal_accumulator_rapid_updates_same_key - AttributeError (no add_signal)
24. test_signal_accumulator_update_after_finalize - AttributeError
25. test_signal_accumulator_memory_growth - AttributeError
26. test_signal_accumulator_empty_state - AttributeError (no get_state)
27. test_fdr_negative_pvalues - Failed
28. test_factor_rank_with_duplicate_values_at_boundary - ImportError
```

#### tests/test_edge_case_20260526_刁钻角度_final.py
```
29. test_panel_single_row_per_stock - Failed
30. test_panel_identical_values_across_stocks - AssertionError
31. test_expression_unknown_factor_reference - ImportError
32. test_expression_division_by_zero_series - NameError
33. test_expression_extreme_nesting_depth - ImportError
34. test_expression_empty_parentheses - ImportError
35. test_expression_case_sensitivity - ImportError
36. test_expression_whitespace_extremes - ImportError
37. test_cumulative_sum_overflow - AssertionError
38. test_log_of_zero_and_negative - Failed
```

#### tests/test_edge_case_backtesting_deep_20260526.py
```
39. test_rank_with_inf_values - Failed
```

#### tests/test_edge_case_surgical_20260523.py
```
40. test_zscore_divide_by_zero - AssertionError
```

#### tests/test_equivalence_barra_events.py
```
41. test_barra_events_equivalence[cumulative_range] - Failed (max_diff=1.7e-17)
42. test_barra_events_equivalence[historical_sigma] - Failed (max_diff=6.9e-18)
```

#### tests/test_equivalence_financials_1.py
```
43. test_financials_1_equivalence[PEG] - Failed (max_diff=2.1e+02)
```

#### tests/test_equivalence_financials_2.py
```
44. test_financials_2_equivalence[long_term_predicted_earnings_growth] - Failed
```

#### tests/test_equivalence_misc.py
```
45. test_misc_equivalence[analyst_eps_growth] - Failed
46. test_misc_equivalence[analyst_consensus_strength] - Failed
```

#### tests/test_equivalence_style_quality.py
```
47. test_style_quality_equivalence[MLEV] - Failed
48. test_style_quality_equivalence[maximum_margin] - AttributeError
49. test_style_quality_equivalence[roa_ttm_8y] - Failed
```

#### tests/test_edge_case_20260510.py
```
50. test_var_95_constant_prices_returns_nan - AssertionError
```

#### tests/test_edge_case_20260518.py
```
51. test_panel_expression_with_unsafe_code_rejected - AssertionError
```

#### tests/test_edge_case_20260523_final.py
```
52. test_rsi_with_identical_prices - AssertionError
53. test_exposure_with_no_holdings - AssertionError
54. test_float_overflow_detection - AssertionError
55. test_ir_with_zero_ic_std - Failed
```

#### tests/test_edge_case_20260523_v2.py
```
56. test_multiply_extreme_magnitude_factors - AssertionError
57. test_var_95_constant_prices_returns_nan - AssertionError
58. test_float_overflow_detection - AssertionError
59. test_cache_key_collision_between_dates - AttributeError (no put)
```

#### tests/test_edge_case_20260523_v3.py
```
60. test_cache_key_collision_between_dates - AttributeError (no put)
61. test_cache_memory_growth_with_large_data - AttributeError (no put)
62. test_clear_cache_thread_safety - AttributeError (no put)
63. test_concurrent_put_operations - AssertionError
64. test_simultaneous_factor_compute_requests - AttributeError (no put)
65. test_cache_invalidation_race_condition - AttributeError (no put)
66. test_all_zero_weights_hhi_calculation - IndexError
```

#### tests/test_edge_case_20260524_刁钻角度.py
```
67. test_rsi_divergence_single_extremum_only - AssertionError
68. test_factor_computer_with_nan_in_index - ValueError
69. test_safe_divide_with_inf_in_numerator - AssertionError
```

#### tests/test_edge_case_20260525.py
```
70. test_group_rolling_constant_values - AssertionError
71. test_limit_up_signal_20_consecutive_days - TypeError (no window param)
72. test_limit_down_signal_recovery - TypeError
73. test_limit_signal_with_zero_volume - TypeError
74. test_limit_signal_st_stock - TypeError
75. test_limit_signal_single_day_data - TypeError
76. test_expr_evaluator_with_string_index - TypeError (missing panel)
77. test_expr_evaluator_deep_nesting - TypeError
78. test_expr_evaluator_missing_columns - TypeError
79. test_ic_ir_with_single_value - AssertionError
```

#### tests/test_edge_case_bar_builder_20260523.py
```
80. test_decreasing_price_tick - AssertionError
```

#### tests/test_edge_case_evaluation_20260523.py
```
81. test_quantize_factor_single_row - TypeError
82. test_cross_sectional_ic_duplicate_index - KeyError
83. test_ic_ir_with_all_identical - AssertionError
```

#### tests/test_edge_case_factor_batch_20260523.py
```
84. test_panelstore_empty_symbol_list - ValueError (Unknown table)
85. test_panelstore_nonexistent_symbol - ValueError
86. test_panelstore_single_symbol - ValueError
87. test_panelstore_inverted_date_range - AssertionError
88. test_panelstore_as_of_out_of_range - ValueError
89. test_panelstore_duplicate_symbols_in_list - ValueError
90. test_panelstore_special_characters_in_symbols - ValueError
91. test_expression_circular_reference - KeyError
92. test_cache_key_with_special_characters - TypeError
93. test_cache_concurrent_read_write - TypeError
94. test_cache_memory_leak_under_load - TypeError
95. test_cache_ttl_expiration_behavior - TypeError
96. test_cache_none_values_handling - TypeError
97. test_batch_engine_empty_symbol_list - ImportError
98. test_batch_engine_all_invalid_symbols - ImportError
99. test_batch_engine_mixed_valid_invalid_symbols - ImportError
```

#### tests/test_edge_case_final_20260523.py
```
100. test_zero_spread_std_in_cointegration - ValueError
101. test_zero_aware_with_all_negative_quantiles - AssertionError
102. test_quantize_factor_single_unique_value - TypeError
103. test_quantize_factor_mixed_nan_and_values - TypeError
104. test_compute_mean_returns_spread_missing_quantile - ValueError
105. test_consecutive_zero_division_in_cointegration - ValueError
```

#### tests/test_edge_case_ic_stability_20260523.py
```
106. test_compute_daily_ic_all_identical_factor_values - ValueError
107. test_mutation_produces_constant_only_factor - ValueError
```

#### tests/test_edge_case_ml_batch_mining.py
```
108. test_lightgbm_predict_wrong_feature_names - AssertionError
109. test_crossover_produces_unbalanced_parentheses - AssertionError
```

#### tests/test_edge_case_signal_accumulator_20260523.py
```
110. test_decimal_decay_precision_loss - AssertionError
```

#### tests/backtesting/test_rolling_window.py
```
111. test_rolling_correlation_aligned - AssertionError
112. test_rolling_mean_std - AssertionError
113. test_rolling_std_aligned - AssertionError
```

#### tests/evaluation/test_factor_evaluation.py
```
114. test_factor_evaluation_ic_values - AssertionError
115. test_factor_evaluation_rank_ic_values - AssertionError
116. test_factor_evaluation_r_values - AssertionError
117. test_factor_evaluation_ir - AssertionError
```

#### tests/test_api_contract.py
```
118. test_session_cache_max_daily_lookback_is_500 - AssertionError (got 400)
```

#### tests/test_api_contract_audit_20260523.py
```
119. test_data_source_context_initialization - ImportError
```

#### tests/test_factor_batch.py
```
120. test_defaults - AssertionError (workers=5, expected 2)
```

#### tests/test_guosheng_factors.py
```
121. test_total_factor_count - AssertionError (59 vs 63)
122. test_no_extra_unexpected_factors - AssertionError
123. test_all_expected_in_guosheng - AssertionError
124. test_all_proxy_targets_exist - AssertionError
125. test_no_proxy_self_reference - ValueError
```

#### tests/test_numerical_stability_20260525.py
```
126. test_nan_in_returns - AssertionError
127. test_inf_in_returns - AssertionError
128. test_inf_propagation_in_ma - AssertionError
129. test_cumulative_return_precision - AssertionError
130. test_stoch_kdj_zero_denominator - ImportError
```

#### tests/test_edge_case_20260524_anomaly.py
```
131. test_holdings_snapshot_zero_shares_after_sell - ImportError
```

---

**总计**: 131个失败/错误