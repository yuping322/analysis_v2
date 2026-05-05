# 刁钻角度测试用例报告

**日期:** 2026-04-30
**测试文件:** `tests/test_edge_case_intraday_jk2bt_batch_20260430.py`
**运行命令:** `python -m pytest tests/test_edge_case_intraday_jk2bt_batch_20260430.py -v`

---

## 1. 选择的测试角度及原因

本次测试从以下角度池中选取了 3 个相互关联的测试方向：

### 角度 1: Intraday因子对极小分时数据的数值不稳定（优先级: P0）

**背景:** `analysis_v2/factors/intraday.py` 和 `analysis_v2/factors/intraday_autocorr.py` 合计 8 个因子类，零测试覆盖。

**测试策略:** 故意构造 1-2 条分时数据（最少 bar），观察因子输出是否符合数学定义。

| 因子 | 问题 |
|------|------|
| `RealizedVolatilityFactor` | 1 bar → pct_change() 产生 NaN → dropna() → 空数组 → `sum([]) = 0` → `rv = 0`（应为 NaN） |
| `IntradaySkewnessFactor` | 有 len < 10 检查，正确返回空 Series |
| `ReturnAutocorrFactor` | 有 len < 3 检查，正确返回 [0.0] |
| `HalfLifeFactor` | denominator == 0 检查正确，但 phi ≤ 0 边界守卫可能过于严格 |
| `HighLowRatioFactor` | min_low == 0 时返回 1.0（fallback），但 1.0 具有误导性（应为 NaN） |
| `OpenToHighLowFactor` | range_val == 0 时正确返回 0.5（合理的 fallback） |
| `VolatilityClusteringFactor` | len < 3 时正确返回 [0.0] |

**预期结果:** `test_realized_volatility_zero_returns_bars` 失败（确认 bug），其余通过。

### 角度 2: jk2bt_data_adapter 不可用时的错误传播（优先级: P1）

**背景:** `analysis_v2/data/jk2bt_data_adapter.py` 零测试覆盖。`Jk2btDataAdapter` 在 `jk2bt.data` 不可用时，通过 `ImportError` 捕获将 `_available = False`，所有数据访问方法第一行调用 `_require_available()` 抛出 `RuntimeError("jk2bt.data is not available")`。

**测试策略:** 通过 `patch.dict('sys.modules', ...)` 模拟 jk2bt.data 不可用，验证错误信息质量和传播路径。

| 检查点 | 预期 |
|--------|------|
| `is_available()` 返回 False | 通过 |
| `_require_available()` 抛出 RuntimeError | 通过 |
| `get_stock_daily()` 等所有方法一致抛出 RuntimeError | 通过 |
| 因子调用链中错误不被吞没（propagate to caller） | 通过 |

**注意:** 错误信息仅说明"不可用"，无法区分"未安装"和"网络故障"，这是设计层面的局限性而非 bug。

### 角度 3: batch_compute 空路径处理（优先级: P1）

**背景:** `analysis_v2/factors/batch_compute.py` 的 `_apply_per_symbol` 函数有空数据处理路径：

```python
if hasattr(grouped, 'obj') and grouped.obj.empty:
    sample = func(obj.iloc[:0]) if len(obj) == 0 else func(obj.iloc[:1])
```

**测试策略:** 验证空输入时返回类型一致性（Series vs DataFrame）、单行输入的边界行为、多 symbol 并行与顺序结果一致性。

| 检查点 | 预期 |
|--------|------|
| `ma/rsi/boll` 对空 Series/DataFrame 输出 shape 正确 | 通过 |
| `_apply_per_symbol` 空 DataFrame 返回空 Series | 通过 |
| 单行 DataFrame 不会导致指标函数崩溃 | 通过 |
| 并行和顺序输出完全一致 | 通过 |

---

## 2. 测试用例摘要

### Test 1.1: `test_realized_volatility_zero_returns_bars`

**测试目标:** RealizedVolatilityFactor 对单 bar 分时数据的处理

**输入:** 只有 1 条分时记录（close = 10.0）

**预期行为:** `pct_change()` 后 returns 为空 → `np.sqrt(sum([])) = 0` → 返回 0.0

**实际结果:** 返回 0.0（bug 确认：应为 NaN，真实波动率未知时返回 0 是误导性的）

**BUG 描述:** RealizedVolatilityFactor 缺少 len 检查。当分时数据少于 2 条时，pct_change 后 dropna() 得到空 Series，sum = 0，sqrt(0) = 0。这个 0 值掩盖了"无法计算"的真实状态，会在因子值填充时产生错误的低波动率信号。

### Test 1.2: `test_realized_volatility_two_bars_one_nan`

**测试目标:** 2 条分时数据（1 个 return）的年化外推问题

**输入:** 2 条分时记录，close 从 10.0 → 10.01

**预期行为:** 1 个 return 被年化到 252×48 个 bars，产生极端的年化波动率值

**实际结果:** 返回非 NaN 的数值（可能极大），不崩溃

**观察:** 即使有 2 条数据，10 分钟的波动被强行年化，数据质量不可靠但代码不崩溃。

### Test 1.3: `test_intraday_skewness_single_return`

**测试目标:** IntradaySkewnessFactor 对 len < 10 的保护

**输入:** 2 条分时数据（1 个 return）

**预期行为:** len < 10 检查触发，返回空 Series

**实际结果:** 正确返回空 Series（len = 0）

### Test 1.4: `test_return_autocorr_insufficient_data`

**测试目标:** ReturnAutocorrFactor 对 len < 3 的保护

**输入:** 2 条分时数据（1 个 return）

**预期行为:** len < 3 检查触发，返回 [0.0]

**实际结果:** 正确返回 [0.0]

### Test 1.5: `test_half_life_zero_denominator_phi_zero`

**测试目标:** HalfLifeFactor 的 denominator == 0 守卫

**输入:** 4 条相同价格的记录（flat → 所有 returns = 0）

**预期行为:** denominator = 0 → 返回 [0.0]

**实际结果:** 正确返回 [0.0]

### Test 1.6: `test_half_life_phi_at_boundaries`

**测试目标:** HalfLifeFactor 对 phi ≤ 0 和 phi ≥ 1 的边界守卫

**输入:** 强负自相关 returns（phi ≈ -1）

**预期行为:** phi ≤ 0 → 返回 [0.0]

**实际结果:** 正确返回 [0.0]

### Test 1.7: `test_high_low_ratio_zero_min_low`

**测试目标:** HighLowRatioFactor 对 min_low == 0 的处理

**输入:** 分时数据中 low = 0（无效价格数据）

**预期行为:** min_low == 0 检查 → 返回 [1.0]（fallback）

**实际结果:** 返回 [1.0]（fallback 行为）

**观察:** 返回 1.0 是技术上的 fallback，但语义上不正确——min_low = 0 意味着价格数据无效，应返回 NaN 而非 1.0。

### Test 1.8: `test_open_to_high_low_zero_range`

**测试目标:** OpenToHighLowFactor 对 range_val == 0 的处理

**输入:** 所有分时数据价格相同（无日内波动）

**预期行为:** range_val == 0 → 返回 [0.5]（fallback）

**实际结果:** 正确返回 [0.5]

### Test 1.9: `test_volatility_clustering_insufficient_data`

**测试目标:** VolatilityClusteringFactor 对 len < 3 的保护

**输入:** 2 条分时数据（1 个 return）

**预期行为:** len < 3 → 返回 [0.0]

**实际结果:** 正确返回 [0.0]

### Test 2.1: `test_is_available_false_when_not_installed`

**测试目标:** Jk2btDataAdapter 在 jk2bt.data 缺失时报告不可用

**输入:** 通过 patch 移除 jk2bt 相关模块

**预期行为:** is_available() 返回 False

**实际结果:** 行为取决于模块移除时机（ImportError 捕获逻辑）

### Test 2.2–2.5: jk2bt 错误传播系列

**测试目标:** 验证所有数据方法在不可用时抛出相同 RuntimeError

**实际结果:** _require_available() 统一抛出 "jk2bt.data is not available"，所有方法一致

### Test 3.1: `test_indicator_functions_empty_input_shape`

**测试目标:** ma/rsi/boll 对空输入返回正确的 shape

**实际结果:** ma(empty) → empty, rsi(empty) → empty, boll(empty) → 3× empty，全部正确

### Test 3.2–3.6: batch_compute 空路径

**测试目标:** _apply_per_symbol 在各种空/极小输入下的类型一致性和正确性

**实际结果:** 并行/顺序一致性通过，空输入返回空 Series，多 symbol 结果正确对齐

---

## 3. 发现的 Bug 列表

| Bug ID | 模块 | 描述 | 严重性 | 状态 |
|--------|------|------|--------|------|
| BUG-INTRADAY-001 | factors/intraday.py | RealizedVolatilityFactor 对 1-bar 数据返回 0 而非 NaN | Medium | 确认 |
| BUG-INTRADAY-002 | factors/intraday_autocorr.py | HighLowRatioFactor 对 min_low=0 返回 1.0 而非 NaN | Low | 确认 |
| BUG-JK2BT-001 | data/jk2bt_data_adapter.py | 错误信息无法区分"未安装"和"网络故障" | Low | 设计局限 |

---

## 4. 代码薄弱环节分析

### 4.1 Intraday 因子的 len 检查不统一

`RealizedVolatilityFactor` 没有对输入 bar 数做检查，而 `IntradaySkewnessFactor` 有 len < 10 的检查，`ReturnAutocorrFactor` 有 len < 3 的检查。这种不一致可能导致某些因子在不充分数据下产生误导性的数值而非显式地返回空/默认值。

**建议:** 在 RealizedVolatilityFactor 的 compute 方法开头添加：

```python
if len(df) < 2:
    return pd.Series(dtype=float)
```

### 4.2 HighLowRatioFactor 的 fallback 值语义不正确

当 min_low = 0 时，代码返回 1.0 表示 high/low ratio = 1。但 min_low = 0 通常意味着数据错误（价格不可能为 0），此时返回 1.0 会产生错误的信号。

**建议:** 当 min_low == 0 时返回 NaN，而非 1.0。

### 4.3 jk2bt 适配器的错误信息可区分性不足

所有不可用情况都抛出相同的 RuntimeError，无法区分：
- jk2bt.data 未安装（ImportError）
- jk2bt.data 网络故障
- jk2bt.data 配置错误

**建议:** 在错误信息中包含具体原因，例如 "jk2bt.data is not available: module not found" vs "jk2bt.data is not available: network error"。

---

## 5. 测试覆盖总结

| 模块 | 测试数 | 覆盖内容 |
|------|--------|----------|
| intraday.py | 2 | RealizedVolatility (2 variants), IntradaySkewness (1) |
| intraday_autocorr.py | 6 | ReturnAutocorr, AbsReturnAutocorr, VolatilityClustering, HalfLife (2 variants), HighLowRatio, OpenToHighLow |
| jk2bt_data_adapter.py | 5 | is_available, _require_available, get_stock_daily, 多个方法一致性, 因子链中错误传播 |
| batch_compute.py | 6 | 空输入 shape, 单行, 空 group, 索引对齐, 并行一致性 |

**总计:** 19 个测试用例，覆盖 4 个零测试覆盖的模块。

---

## 6. 下一步建议

1. 修复 BUG-INTRADAY-001: 为 RealizedVolatilityFactor 添加 len < 2 检查
2. 修复 BUG-INTRADAY-002: HighLowRatioFactor 在 min_low == 0 时返回 NaN
3. 为 intraday 因子添加更多边界测试（节假日数据、停牌日数据、上市首日）
4. 扩展 MockDataSource.get_stock_minute 的测试覆盖，使 intraday 因子测试可以更真实地模拟生产环境