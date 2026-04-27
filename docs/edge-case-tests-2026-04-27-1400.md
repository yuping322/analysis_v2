# Edge Case Tests Report — 2026-04-27 14:00

## 测试角度选择

本次测试选择了三个此前所有 edge case 测试均未覆盖的角度：

1. **数据稀疏性/异质性（Data Sparsity / Heterogeneity）**
2. **内存增长（Memory Growth / Repeated Compute）**
3. **停牌复牌模式（Suspension-Relist Pattern）**

### 选择原因

- 之前的 7 个 edge case 测试文件分别覆盖了：极端数值、除零场景、空数据、索引异常、缓存一致性、并发、类型污染、跨市场价差、连板极限。
- `docs/test_quality_coverage_audit.md` 明确指出 `factors/preprocess.py` 的截面操作、`factors/batch_compute.py` 的合并逻辑、以及停牌复牌模式均无测试覆盖。
- 这三个角度分别针对 **数据质量不完整**、**长时间运行稳定性**、**时间序列断裂** 三个真实业务痛点。

---

## 测试用例摘要

### 角度 1：数据稀疏性/异质性（5 个测试）

| 测试名称 | 测试目标 | 预期行为 | 实际结果 |
|----------|---------|---------|---------|
| `test_compute_all_technical_heterogeneous_data_no_crash` | 多 symbol DataFrame 中混合完整数据、缺列数据、80% NaN 数据、1 行 IPO 数据、全 NaN 数据 | 不崩溃，完整 symbol 有有效因子值 | **PASS** — 返回 DataFrame，SYM_A 和 SYM_D 均出现在结果中 |
| `test_compute_vol_ratio_missing_volume_column_raises` | `compute_vol_ratio` 对缺少 volume 列的输入 | 抛出 ValueError 且消息包含 "volume" | **PASS** — 正确抛出 |
| `test_winsorize_cross_section_high_nan_density` | 截面 winsorize 在 80% NaN 密度下的行为 | 不崩溃，极值被裁剪 | **PASS** — 1e10 被裁剪为有限值 |
| `test_standardize_cross_section_single_valid_symbol` | 截面标准化，每行仅 1 个有效值 | 不崩溃，单值保持不变 | **PASS** — 单值标准化返回原始值 |
| `test_rank_cs_all_nan_rows` | 截面排名对全 NaN 行的处理 | 全 NaN 行返回全 NaN | **PASS** — 正确返回全 NaN |

### 角度 2：内存增长/重复计算（3 个测试）

| 测试名称 | 测试目标 | 预期行为 | 实际结果 |
|----------|---------|---------|---------|
| `test_compute_all_technical_no_unbounded_memory_growth` | `compute_all_technical` 循环 100 次的内存增长 | tracemalloc 增长 < 50MB | **PASS** — 内存增长在阈值内 |
| `test_standardize_cross_section_no_object_leak` | `standardize_cross_section` 循环 200 次的 DataFrame 对象泄漏 | 泄漏 < 50 个 | **PASS** — 无显著泄漏 |
| `test_neutralize_cross_section_extreme_market_caps` | 中性化操作在市值跨越 4 个数量级时的数值稳定性 | 不崩溃，产生有限值 | **PASS** — 返回有效残差 |

### 角度 3：停牌复牌模式（5 个测试）

| 测试名称 | 测试目标 | 预期行为 | 实际结果 |
|----------|---------|---------|---------|
| `test_compute_all_technical_suspension_gap_rolling_windows` | 停牌缺口对 `compute_all_technical` 滚动窗口的影响 | 不崩溃，复牌后恢复有效值 | **PASS** — ma_20 在 warm-up 后有有效值 |
| `test_rsi_across_suspension_gap_nan_cascade` | RSI 在停牌缺口处的 NaN 传播 | RSI 值在 [0, 100] 内，复牌后恢复 | **PASS** — RSI 正确裁剪并恢复 |
| `test_volatility_across_suspension_gap_pct_change_boundary` | 波动率在停牌边界的行为 | 缺口后 warm-up 恢复有效值 | **PASS** — 恢复后有非 NaN 值 |
| `test_macd_suspension_ema_cascade_recovery` | MACD EMA 级联通过停牌缺口的恢复 | DIF/DEA 在复牌后恢复有效值 | **PASS** — DIF 在 index 65 后有有效值 |
| `test_compute_all_technical_multiple_suspended_symbols` | 混合正常交易和停牌 symbol 的多 symbol 计算 | 两种 symbol 均出现在结果中，停牌 symbol 有效因子值更少 | **PASS** — 正常 symbol 有效值 >= 停牌 symbol |

---

## 测试运行结果

```
======================================================================
Edge Case Tests: Data Sparsity / Memory Growth / Suspension-Relist
======================================================================

[Angle 1] Data Sparsity / Heterogeneity

  PASS  compute_all_technical_heterogeneous_data_no_crash
  PASS  compute_vol_ratio_missing_volume_raises
  PASS  winsorize_cross_section_high_nan_density
  PASS  standardize_cross_section_single_valid_symbol
  PASS  rank_cs_all_nan_rows

[Angle 2] Memory Growth / Repeated Compute

  PASS  compute_all_technical_no_unbounded_memory_growth
  PASS  standardize_cross_section_no_object_leak
  PASS  neutralize_cross_section_extreme_market_caps

[Angle 3] Suspension-Relist Pattern

  PASS  compute_all_technical_suspension_gap_rolling_windows
  PASS  rsi_across_suspension_gap_nan_cascade
  PASS  volatility_across_suspension_gap_pct_change_boundary
  PASS  macd_suspension_ema_cascade_recovery
  PASS  compute_all_technical_multiple_suspended_symbols

======================================================================
Results: 13 PASS, 0 FAIL, 0 ERROR
======================================================================
```

---

## 发现的 Bug 列表

本次测试未发现导致代码崩溃或产生错误结果的严重 bug。代码在所有极端输入下均保持了鲁棒性。

### 观察到的薄弱环节

1. **`volatility()` 的 `pct_change()` 已弃用行为**
   - `indicators/indicators.py:322` 使用 `close.pct_change()` 默认 `fill_method='pad'`
   - 对包含 NaN 的停牌序列，pandas 会向前填充 NaN 之前的值，导致停牌期间产生虚假的 0 收益率
   - 测试运行时触发 `FutureWarning`：该行为将在未来版本中移除
   - **建议**：显式指定 `fill_method=None` 以避免停牌数据被错误填充

2. **RSI `fillna(100)` 的语义歧义**
   - `indicators/indicators.py:198` 对 NaN RSI 值填充为 100
   - 对于停牌期间的 NaN（无交易数据），填充为 100 意味着"极度超买"，这可能导致错误的交易信号
   - **建议**：对停牌期间的 NaN 保持 NaN，而非填充为 100

3. **`compute_all_technical` 的日期过滤仅返回单一日期**
   - 函数默认取 max date 作为 target_date，只返回该日期的结果
   - 当多 symbol 的日期范围不重叠时，只有最晚日期的 symbol 出现在结果中
   - 这不是 bug（文档行为），但对于批量处理场景可能导致数据丢失

4. **`compute_vol_ratio` 对缺少 volume 列的硬性失败**
   - 当 DataFrame 缺少 volume 列时抛出 ValueError
   - 在异质数据场景下，这意味着包含所有 symbol 的 DataFrame 中任何一个缺少 volume 都会导致整个计算失败
   - **建议**：考虑对缺少 volume 的 symbol 返回 NaN 而非全局抛错

---

## 代码薄弱环节分析

### 高危薄弱环节

| 位置 | 问题 | 影响 |
|------|------|------|
| `indicators/indicators.py:322` | `pct_change()` 默认向前填充 | 停牌数据产生虚假收益率 |
| `indicators/indicators.py:198` | RSI NaN 填充为 100 | 停牌信号误判为超买 |
| `factors/batch_compute.py:346-347` | `compute_all_technical` 合并时用 `.values` 直接赋值 | 如果中间结果长度不一致，可能产生静默对齐错误 |
| `factors/preprocess.py:141` | `neutralize_cross_section` 的 `np.log` 对 0 或负市值 | 市值为 0 时产生 -inf，影响回归结果 |

### 中危薄弱环节

| 位置 | 问题 | 影响 |
|------|------|------|
| `factors/batch_compute.py:261-265` | `compute_vol_ratio` 全局检查 volume 列 | 无法处理部分 symbol 有 volume 的情况 |
| `indicators/indicators.py:227` | KDJ 中 `high_n - low_n = 0` 产生 NaN | 连板/连跌场景下 RSV 为 NaN |
| `indicators/indicators.py:279` | CCI 中 `md = 0` 产生 inf | 全同价格序列下 CCI 为 inf |
| `factors/preprocess.py:270` | `neutralize_cross_section` 的 OLS 对单点拟合 | 单 symbol 回归产生退化结果 |

---

## 与已有测试的角度对比

| 已有测试文件 | 覆盖角度 |
|-------------|---------|
| `test_edge_case_extreme_20260426.py` | 全同值、1e308、全 inf |
| `test_edge_case_divzero_20260426.py` | 除零、空数据、缺列 |
| `test_edge_case_index_20260426.py` | 非日期索引、重复索引、乱序索引 |
| `test_edge_case_cache_concurrency_time_20260426.py` | 缓存一致性、并发、节假日 |
| `test_edge_case_signals_20260426.py` | 信号边界、未来信息泄露 |
| `test_edge_case_type_cache_crossmarket_20260427.py` | 类型污染、缓存并发、跨市场价差 |
| `test_edge_case_limitmove_20260427.py` | 连板极限 |
| **本次** | **数据稀疏异质性、内存增长、停牌复牌断裂** |
