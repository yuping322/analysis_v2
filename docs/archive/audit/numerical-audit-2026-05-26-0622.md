# 数值稳定性与精度审计报告

**审计日期**: 2026-05-26 06:22
**分支**: pre-factor-vectorization
**测试总数**: 38
**通过**: 34 | **失败**: 4

---

## 测试结果

| 测试场景 | 预期 | 实际 | 状态 |
|---------|------|------|------|
| numpy_divide_by_zero | inf | inf | PASS |
| safe_divide_normal | 5.0 | 5.0 | PASS |
| safe_divide_zero | nan | nan | PASS |
| safe_divide_near_zero | nan | nan | PASS |
| safe_divide_nan | nan | nan | PASS |
| log_zero | ~-inf | -inf | PASS |
| log_negative | ~nan | nan | PASS |
| log_one | ~0.0 | 0.00 | PASS |
| log_very_small | ~-709.0 | -709.20 | PASS |
| log_very_large | ~709.0 | 709.20 | PASS |
| log_return_normal | ~-inf | 0.0488 | PASS |
| log_return_zero_price | ~-inf | -23.0259 | PASS |
| log_return_drop_50pct | ~-0.693 | -0.6931 | PASS |
| log_return_rise_100pct | ~0.693 | 0.6931 | PASS |
| std_constant_series | 0.0 | 0.0000 | PASS |
| std_two_values | 0.5 | 0.5000 | PASS |
| std_extreme_mixed | 10000000000.0 | 10000000000.0000 | PASS |
| std_with_nan | finite | 1.1180 | PASS |
| std_all_nan | nan | nan | PASS |
| sqrt_negative | nan | nan | PASS |
| sqrt_zero | 0.0 | 0 | PASS |
| sqrt_positive | 2.0 | 2 | PASS |
| sqrt_very_small | 1e-15 | 1e-15 | PASS |
| sqrt_very_large | 10000000000.0 | 1e+10 | PASS |
| gk_variance_normal | non-negative | 0.004857 | PASS |
| gk_variance_protected | non-negative | 0.004857 | PASS |
| ewm_alpha_hl_1 | [0, 1] | 1.000000 | PASS |
| ewm_alpha_hl_126 | [0, 1] | 0.007937 | PASS |
| ewm_alpha_hl_252 | [0, 1] | 0.003968 | PASS |
| ewm_alpha_hl_0 | [0, 1] | nan | FAIL |
| ewm_alpha_hl_-1 | [0, 1] | nan | FAIL |
| bounds_pattern_group_0 | (np.int64(0), np.int64(11)) | (np.int64(0), np.int64(3)) | FAIL |
| bounds_pattern_group_1 | (np.int64(3), np.int64(12)) | (np.int64(3), np.int64(5)) | FAIL |
| bounds_pattern_group_2 | (np.int64(5), np.int64(9)) | (np.int64(5), np.int64(9)) | PASS |
| pandas_loc_normal | 5 rows | 5 rows | PASS |
| pandas_loc_bad_index | 0 rows | 0 rows | PASS |
| merge_normal | 2 rows | 2 rows | PASS |
| merge_series_input | DataFrame | DataFrame | PASS |

---

## 失败详情

### ewm_alpha_hl_0
- 预期: [0, 1]
- 实际: nan

### ewm_alpha_hl_-1
- 预期: [0, 1]
- 实际: nan

### bounds_pattern_group_0
- 预期: (np.int64(0), np.int64(11))
- 实际: (np.int64(0), np.int64(3))

### bounds_pattern_group_1
- 预期: (np.int64(3), np.int64(12))
- 实际: (np.int64(3), np.int64(5))