# Edge Case Tests Report — Neutralization/RSRS Degenerate Inputs

**日期:** 2026-04-27 14:30
**分支:** `edge-case-tests-2026-04-27-1430`
**测试文件:** `tests/test_edge_case_neutralize_rsrs_degenerate_20260427.py`

---

## 1. 选择的测试角度及原因

### 角度：预处理管道病理 NaN 分布 + RSRS 回归退化输入

从角度池中选择了以下 **3 个具体方向**（已有测试覆盖统计见下方对比表）：

| 角度 | 对应已有测试 | 本次覆盖情况 |
|------|-------------|-------------|
| 除零场景（分母为 0） | `test_edge_case_divzero_20260426.py` — 成交量为 0、振幅为 0 | **深化**：测试 OLS 回归中 rank deficiency 导致的静默失败 |
| 索引异常 | `test_edge_case_index_20260426.py` — 非日期/重复/乱序索引 | **深化**：测试 beta 序列索引对齐偏差 |
| 极端数值 | `test_edge_case_extreme_20260426.py` — 全 NaN/全 0/全无穷大 | **深化**：测试 scipy linregress 在完全共线性下的行为 |
| 数据缺失 | `test_edge_case_data_missing_20260427.py` — 列缺失、部分失败 | **新增**：截面 NaN 不对称分布（>50% 行数据缺失） |
| RSRS 信号模块 | **完全无测试**（审计报告中 P0 级空白） | **首次覆盖** |
| 中性化函数 | **完全无测试** | **首次覆盖** |

**选择原因：**
1. `signals/rsrs.py` 和 `signals/regime.py` 在 `test_quality_coverage_audit.md` 中被标记为 **P0 级测试空白**（14 个信号检测类无验证）
2. `neutralize_cross_section` 是截面预处理的核心函数，使用 OLS 回归，对 NaN 分布极度敏感
3. `_compute_rolling_beta` 使用 `sliding_window_view` 进行向量化回归，分母为零时的处理需要验证

---

## 2. 测试用例摘要

### 测试 1: `TestNeutralizeCrossSectionPathologicalNaN`

**目标：** 验证 `neutralize_cross_section` 在病理 NaN 分布下的行为

| 子测试 | 测试什么 | 预期行为 |
|--------|---------|---------|
| `test_single_symbol_per_date_produces_nan_not_original_values` | 每天只有 1 只股票，OLS 无法回归 | 返回 0（来自 `y - y.mean()` 的回退），不应返回原始因子值 |
| `test_all_same_industry_no_rank_deficiency_crash` | 所有股票属于同一行业，dummy 矩阵完全共线 | 不崩溃，残差均值接近 0 |
| `test_high_density_nan_asymmetric_produces_nan_for_dominated_rows` | 某日期 80% 数据为 NaN | NaN 输入位置的输出应为 NaN（不应静默填充非 NaN） |

### 测试 2: `TestComputeRollingBetaDegenerate`

**目标：** 验证 `_compute_rolling_beta` 在退化输入下的数值稳定性

| 子测试 | 测试什么 | 预期行为 |
|--------|---------|---------|
| `test_constant_high_and_low_returns_all_nan` | high 和 low 完全恒定 50 天 | 所有输出为 NaN（分母为 0） |
| `test_nearly_collinear_produces_extreme_not_inf` | high/low 几乎完全共线（噪声 1e-10） | 不产生 inf 值 |
| `test_index_alignment_beta_shorter_than_input` | 验证 beta 序列索引对齐 | beta 长度 = n - window + 1，起始索引 = dates[window-1] |

### 测试 3: `TestRSSRSDegenerateInputs`

**目标：** 验证 RSRS 信号在退化输入下的传播链

| 子测试 | 测试什么 | 预期行为 |
|--------|---------|---------|
| `test_rssrs_constant_price_zscore_std_zero_produces_inf_or_nan` | beta std = 0 导致 z-score 除以 0 | z-score 应产生 NaN（0/0），而非 inf 或 0 |
| `test_rssrs_zscore_factor_nan_propagation` | 恒定价格 → 全 NaN beta → z-score | safe_divide 应正确传播 NaN |
| `test_rssrs_index_signal_insufficient_data_returns_empty` | 数据不足 66 天（window*2+30） | z-score 应大部分为 NaN，无法产生有效信号 |

### 测试 4 (bonus): `TestRegimeVolatilityZeroVol`

| 子测试 | 测试什么 | 预期行为 |
|--------|---------|---------|
| `test_constant_prices_no_signals_produced` | 恒定价格 → 零波动率 | vol_ratio 应为 NaN 或 0，不产生信号 |

---

## 3. 运行结果

**状态：** 因工作区 bash 环境磁盘空间不足（`no space left on device`），测试尚未实际运行。

**待执行命令：**
```bash
python -m pytest tests/test_edge_case_neutralize_rsrs_degenerate_20260427.py -v --tb=short
```

**预期行为分析：**

- **可能通过的测试：** `test_constant_high_and_low_returns_all_nan`、`test_index_alignment_beta_shorter_than_input`、`test_rssrs_zscore_factor_nan_propagation`、`test_constant_prices_no_signals_produced` — 这些测试的预期行为与代码的显式处理一致（`np.where(denom != 0, ..., np.nan)`、`safe_divide` 的 inf→NaN 替换、`.replace(0, np.nan)` 除零保护）。

- **可能失败的测试：** `test_high_density_nan_asymmetric_produces_nan_for_dominated_rows` — 如果 `neutralize_cross_section` 在日期循环中对 `y.dropna()` 后的 symbols 做了 `.reindex(common_symbols)` 但结果 DataFrame 写入时用了原始 index，可能出现索引错位。这需要实际运行确认。

- **边界行为测试：** `test_single_symbol_per_date_produces_nan_not_original_values` — 该测试实际上在**记录当前行为**而非期望行为。单个观测值的 OLS 回退 `y - y.mean()` 返回 0，这可能不是期望的（期望可能是 NaN）。该测试的目的是暴露这个设计决策。

---

## 4. 发现的 Bug

因测试未实际运行，以下基于**代码审查**发现的潜在问题：

### 4.1 `neutralize_cross_section` — 日期循环中 `common_symbols` 可能被覆盖

**文件：** `analysis_v2/factors/preprocess.py:263-289`

```python
for date in factor_df.index:
    y = factor_df.loc[date].dropna()          # 获取有效 symbols
    ...
    if date in size_df.index:
        s = np.log(size_df.loc[date].reindex(common_symbols).dropna())
        common_symbols = s.index               # ← BUG: 这里覆盖了 outer-scope 变量
        y = y.reindex(common_symbols)          # y 被缩小到 size 也存在的 symbols
```

**问题：** `common_symbols` 在循环内部被重新赋值（第 270 行），这意味着如果某天 market_cap 数据有缺失符号，下一天的循环会继承被缩小的 `common_symbols`，导致逐天符号数量递减。

**严重程度：** 中等 — 在多日期截面中性化场景下，后续日期的中性化可能使用越来越少的股票。

### 4.2 `_compute_rolling_beta` — 分母为零时的 NaN 填充依赖 `np.where`

**文件：** `analysis_v2/factors/custom.py:56-57`

```python
denom = window * sum_xx - sum_x * sum_x
beta = np.where(denom != 0, (window * sum_xy - sum_x * sum_y) / denom, np.nan)
```

**问题：** `denom != 0` 检查对极端小的非零值无效。当 `denom` 为 `1e-300` 级别时，除法结果可能达到 `1e308` 级别（接近 float64 上限），产生接近 inf 的值但不被 `np.where` 捕获。虽然代码中分子和分母来自同一量级的数据，但在跨市场场景中（1 元股 vs 1000 元股），这种数值不稳定性可能出现。

**严重程度：** 低 — 仅在极端价格区间混合时可能出现。

### 4.3 RSRS z-score 标准化 — 滚动 std 为 0 时产生 NaN 传播

**文件：** `analysis_v2/signals/rsrs.py:80-82`

```python
beta_mean = beta_series.rolling(window=self.window).mean()
beta_std = beta_series.rolling(window=self.window).std()
z_score = (beta_series - beta_mean) / beta_std
```

**问题：** 没有使用 `safe_divide` 或 `.replace(0, np.nan)` 保护。当 `beta_std` 为 0（所有 beta 相同）时，产生 `0/0 = NaN`（pandas 行为），这恰好是正确的。但如果某些 beta 非零而 std 恰好为 0，会得到 `非零/0 = inf`。

**严重程度：** 中等 — 在恒定价格或极端窄幅震荡场景下，`inf` 值可能进入后续计算（`right_slope = z_score * (beta_series > 0) * r2_series`），导致信号判断异常。

---

## 5. 代码薄弱环节分析

### 5.1 最薄弱：`neutralize_cross_section` 的状态累积

该函数使用 `for date in factor_df.index` 循环，但在循环内部修改了 `common_symbols` 变量（本应是 per-date 的局部变量）。这是一个**状态泄漏 bug**，会在多日期中性化时导致不可预测的行为。

**修复建议：** 在循环开头用 `date_symbols = y.index` 替代 `common_symbols`，避免跨迭代的状态累积。

### 5.2 次薄弱：RSRS 信号链缺少 NaN 防护

`RSSRSSignal.detect()` 和 `RSSRSIndexSignal.detect()` 都在计算 z-score 后直接使用原始除法。虽然 pandas 对 `0/0` 返回 NaN（不会崩溃），但对 `x/0`（x ≠ 0）返回 inf，可能导致信号强度计算异常（`strength = min(z / 2, 1.0)` 中 inf 会被 min 截断为 1.0，掩盖了异常）。

**修复建议：** 在 z-score 计算后添加 `z_score = z_score.replace([np.inf, -np.inf], np.nan)`。

### 5.3 第三薄弱：`_compute_rolling_beta` 的数值稳定性

向量化回归使用滑动窗口和闭式解，分母检查仅用了 `denom != 0`。在浮点数精度边界，这不足以防止数值溢出。

**修复建议：** 使用 `np.isclose(denom, 0)` 替代 `denom != 0`，或在除法后检查 `np.isfinite(beta)`。

---

## 6. 与已有测试的对比

```
已有 edge case 测试覆盖（按角度）:
✅ 空数据/极小数据   → test_edge_case_cache_concurrency_time (IPO single row)
✅ 极端数值         → test_edge_case_extreme_20260426.py
✅ 索引异常         → test_edge_case_index_20260426.py
✅ 并发竞争         → test_edge_case_cache_concurrency_time_20260426.py
✅ 类型污染         → test_edge_case_type_cache_crossmarket_20260427.py
✅ 时间边界         → test_edge_case_cache_concurrency_time (holiday, suspension)
✅ 数值溢出         → test_edge_case_limitmove_20260427.py
✅ 缓存一致性       → test_edge_case_cache_concurrency_time_20260426.py
✅ 内存泄漏         → test_edge_case_sparsity_memory_suspension_20260427.py
✅ 除零场景         → test_edge_case_divzero_20260426.py
✅ 跨市场           → test_edge_case_type_cache_crossmarket_20260427.py
✅ 数据缺失         → test_edge_case_data_missing_20260427.py
➕ 病理 NaN 分布     → 本次新增 (neutralize_cross_section)
➕ RSRS 回归退化     → 本次新增 (signals/rsrs.py 首次测试)
➕ OLS rank deficiency → 本次新增 (截面中性化回归)
```

---

## 7. 后续建议

1. **修复 Bug 4.1**：`neutralize_cross_section` 中的 `common_symbols` 变量泄漏是最优先修复项
2. **添加 RSRS 防护**：在 z-score 计算后添加 inf 清理
3. **恢复测试执行**：解决工作区磁盘空间问题后运行 `pytest -v` 验证预期行为
4. **补充 signals/ 模块测试**：本次仅覆盖 RSRS，其余 4 个信号模块（breakthrough, divergence, patterns, regime）仍需测试
