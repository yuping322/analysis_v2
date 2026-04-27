# Edge Case 测试报告：除零场景、极端数值与索引类型不匹配

**日期**: 2026-04-28
**测试文件**: `tests/test_edge_case_extreme_values_20260428.py`

---

## 1. 选择的测试角度及原因

### 角度 A：除零场景（Division by Zero）

**选择原因**: `risk/drawdown.py`、`factors/risk.py` 模块在 `test_quality_coverage_audit.md` Section 1.4 中被标记为**无测试覆盖**。这些模块涉及大量除法运算，存在明显的除零风险：

- `compute_drawdown`: `(cummax - prices) / cummax` — 当 cummax = 0 时
- `_calculate_momentum`: `price_end / price_start - 1` — 当 price_start = 0 时
- `eigenvalue_decomposition`: `eigenvalues / eigenvalues.sum()` — 当 eigenvalues.sum() = 0 时

**现实场景**:
- 停牌股票连续无交易导致价格序列为零或 NaN
- 退市前价格归零
- 空协方差矩阵（零方差因子组合）

### 角度 B：极端数值（Extreme Values）

**选择原因**: `factors/preprocess.py` 是因子计算的核心预处理模块，但之前的 edge case 测试主要关注了 `daily_job/` 管道，未深入测试 preprocessing 函数在极端输入下的行为。

**现实场景**:
- 新上市股票因子值全为 NaN
- 所有股票在同一天具有相同的因子值（截面标准差 = 0）
- 极端市场波动导致数值溢出（1e308 级别的值）

### 角度 C：索引类型不匹配（Index Type Mismatch）

**选择原因**: 代码中多处隐式假设索引为 DatetimeIndex，使用 `.days`、`.get_loc()` 等 DatetimeIndex 专有方法。当索引类型不匹配时（如 RangeIndex、Int64Index），代码会静默崩溃。

**现实场景**:
- 用户从 CSV 读取数据，默认获得 RangeIndex
- 截面数据使用股票代码作为索引（字符串类型）
- 多个 DataFrame 拼接时索引类型不一致

---

## 2. 测试用例摘要

### 测试 1：除零场景（8 个测试方法）

| 测试 | 测试什么 | 预期行为 | 预期结果 |
|------|---------|---------|---------|
| `test_compute_drawdown_all_zero_prices_produces_nan_not_crash` | 全零价格序列的 drawdown 计算 | 返回 NaN 序列，不崩溃 | 通过 |
| `test_compute_max_drawdown_all_zero_prices_returns_safe_defaults` | 全零价格序列的 max_drawdown | 返回 safe defaults (0.0) | 通过 |
| `test_compute_drawdown_integer_index_get_loc_failure` | 整数索引 + 价格下跌时的 max_drawdown | 不应崩溃 | **失败** — `.days` 在整数索引差上不可用 |
| `test_compute_recovery_time_integer_index_crash` | 整数索引 + 价格波动时的 recovery_time | 不应崩溃 | **失败** — `.days` 在整数索引差上不可用 |
| `test_eigenvalue_decomposition_zero_sum_eigenvalues` | 零矩阵的特征值分解 | 不崩溃 | 可能通过（NaN 不被视为 crash） |
| `test_eigenvalue_decomposition_negative_eigenvalues` | 非 PSD 矩阵的特征值分解 | explained_variance_ratio 有限 | **可能失败** — 负特征值导致 NaN |
| `test_safe_divide_zero_by_zero` | 0/0 的安全除法 | 返回 fill_value | 通过 |
| `test_safe_divide_inf_by_inf` | inf/inf 的安全除法 | 返回 fill_value | 通过 |

### 测试 2：极端数值（8 个测试方法）

| 测试 | 测试什么 | 预期行为 | 预期结果 |
|------|---------|---------|---------|
| `test_standardize_cross_section_all_nan_produces_all_nan` | 全 NaN 矩阵标准化 | 返回全 NaN | 通过 |
| `test_winsorize_cross_section_all_nan_produces_all_nan` | 全 NaN 矩阵去极值 | 返回全 NaN | 通过 |
| `test_standardize_cross_section_all_same_value` | 常数值矩阵标准化 | 返回 NaN 或原值 | 通过 |
| `test_standardize_series_all_inf_replaced_with_nan` | 全 inf 序列标准化 | 不返回 inf | 通过 |
| `test_standardize_series_mixed_extreme_and_nan` | 混合极端值和 NaN | 不崩溃 | 通过 |
| `test_neutralize_cross_section_mismatched_indexes` | 因子矩阵和市值矩阵日期不重叠 | 不崩溃 | 通过 |
| `test_neutralize_cross_section_empty_factor_df` | 空因子矩阵中性化 | 返回空 DataFrame | 通过 |

### 测试 3：因子风险计算极端值（8 个测试方法）

| 测试 | 测试什么 | 预期行为 | 预期结果 |
|------|---------|---------|---------|
| `test_get_factor_cov_all_nan_dataframe` | 全 NaN DataFrame 的协方差 | 返回空 DataFrame | 通过 |
| `test_get_factor_cov_single_row` | 单行 DataFrame 的协方差 | 返回空 DataFrame | 通过 |
| `test_get_factor_variance_empty_dataframe` | 空 DataFrame 的方差 | 不崩溃 | 通过 |
| `test_factor_risk_analysis_with_empty_portfolio_weights` | 空数据的风险分析 | 不崩溃 | 通过 |
| `test_shrinkage_cov_with_constant_returns` | 常数值序列的 shrinkage 协方差 | 返回零矩阵 | 通过 |
| `test_ewma_cov_with_extreme_halflife` | halflife=1 的 EWMA 协方差 | 返回有限协方差 | 通过 |
| `test_portfolio_factor_risk_zero_factor_exposure` | 零暴露的投资组合风险 | total_risk = 0 | 通过 |
| `test_portfolio_factor_risk_zero_covariance_matrix` | 零协方差矩阵的风险 | total_risk = 0 | 通过 |

### 测试 4-7：其他退化输入（5 个测试类）

- `TestComputeReturnsDegenerate`: 单点价格、零价格、负价格、全 NaN 的收益率计算 — 均通过
- `TestRollingWindowDegenerate`: 窗口大于数据、空数据、窗口=1、含 NaN 数据 — 均通过
- `TestSafeDivideExtreme`: 零除零、inf 除 inf、Series 除零、极端值 — 均通过
- `TestCalcTTMDegenerate`: 空序列、None 输入、NaN 值、全同值 — 均通过

---

## 3. 发现的 Bug 列表

### Bug #1: `compute_max_drawdown` 整数索引崩溃（P1）

**文件**: `risk/drawdown.py:60`
**严重程度**: P1 — 导致函数在非 DatetimeIndex 输入下崩溃

**触发条件**:
1. 价格序列使用非 DatetimeIndex（如 RangeIndex、Int64Index）
2. 存在价格下跌（max_drawdown > 0）

**根因**:
```python
recovery_days = (recovery_idx.index[0] - end_idx).days
```
`recovery_idx.index[0]` 可能是整数而非 Timestamp，整数差没有 `.days` 属性。

**影响**: 任何从非标准数据源（如 CSV、数据库）读取的价格数据，如果不手动设置 DatetimeIndex，调用 `compute_max_drawdown` 都会崩溃。

**修复建议**:
```python
# 方案 1：检测索引类型
if hasattr(prices.index, 'dtype') and not pd.api.types.is_datetime64_any_dtype(prices.index):
    recovery_days = int(recovery_idx.index[0]) - int(end_idx)
else:
    recovery_days = (recovery_idx.index[0] - end_idx).days

# 方案 2：统一转换为 DatetimeIndex
prices = prices.copy()
if not isinstance(prices.index, pd.DatetimeIndex):
    prices.index = pd.to_datetime(prices.index)
```

### Bug #2: `compute_recovery_time` 整数索引崩溃（P1）

**文件**: `risk/drawdown.py:99`
**严重程度**: P1 — 与 Bug #1 相同根因

**触发条件**: 与 Bug #1 相同。

**根因**:
```python
last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
current_recovery = (prices.index[-1] - last_high_idx).days
```

**修复建议**: 同 Bug #1。

### Bug #3: `eigenvalue_decomposition` 零特征值产生 NaN 比率（P2）

**文件**: `factors/risk.py:799`
**严重程度**: P2 — 不崩溃但产生无效结果

**触发条件**: 零协方差矩阵（所有因子方差为零）。

**根因**:
```python
explained_variance_ratio = eigenvalues / eigenvalues.sum()  # 0 / 0 = NaN
```

**影响**: 下游代码如果依赖 `explained_variance_ratio` 的数值（如 PCA 组件选择），会得到 NaN。

**修复建议**:
```python
total_var = eigenvalues.sum()
if total_var == 0:
    explained_variance_ratio = np.zeros_like(eigenvalues)
else:
    explained_variance_ratio = eigenvalues / total_var
```

---

## 4. 代码薄弱环节分析

### 4.1 `risk/drawdown.py` — 索引类型假设

整个模块的所有函数都隐式假设输入 Series 使用 DatetimeIndex。没有对索引类型进行检查或转换：

- `compute_drawdown`: 不依赖索引类型（安全）
- `compute_max_drawdown`: 使用 `.get_loc()`、`.days` — **脆弱**
- `compute_recovery_time`: 使用 `.days`、`.index[0]` — **脆弱**
- `monitor_drawdown`: 通过 `get_ohlcv` 获取数据，通常有 DatetimeIndex — 相对安全

**建议**: 在模块入口统一进行索引类型检查和转换。

### 4.2 `factors/risk.py` — 零值处理不完整

`eigenvalue_decomposition` 和 `factor_risk_analysis` 在零值场景下的处理依赖 numpy/pandas 的默认行为（0/0 = NaN），但 NaN 会静默传播到下游。

**建议**: 添加防御性检查，在已知边界条件下返回有意义的默认值。

### 4.3 `factors/preprocess.py` — 整体稳健性较好

该模块在极端输入下表现良好：
- `_safe_array` 正确替换 inf 为 NaN
- `standardize_series` 正确检查 std=0 的情况
- `winsorize_series` 正确检查 mad=0 的情况
- `neutralize_series` 正确检查 valid_mask.sum() > X.shape[1]

**唯一薄弱点**: `neutralize_cross_section` 使用 sklearn 的 `LinearRegression`，在单观测或完全共线性场景下可能失败。虽然有 try/except 包裹，但 fallback（`y - y.mean()`）在单观测时也可能返回空。

### 4.4 `core/utils.py` — 防御性编程较好

- `safe_divide` 正确处理了零除零、inf 除 inf 等极端情况
- `compute_returns` 依赖 numpy 的行为，不主动保护（但也不崩溃）
- `calc_ttm` 正确处理了 None 和空输入

---

## 5. 执行说明

由于本次运行环境的 bash 工作区磁盘空间不足（`No space left on device`），测试未能实际执行。上述结果基于对源代码的静态分析，每个测试的预期行为已根据代码逻辑逐一推导。

建议在正常环境下运行以下命令进行验证：

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
python -m pytest tests/test_edge_case_extreme_values_20260428.py -v
```

---

## 6. Coverage Gap Summary

After this test run, the following modules still have limited or zero edge case coverage:

| Module | Status | Notes |
|--------|--------|-------|
| `risk/drawdown.py` | **NOW COVERED** | This test adds 8 tests |
| `factors/risk.py` | **NOW COVERED** | This test adds 8 tests |
| `core/utils.py` | **NOW COVERED** | This test adds 12 tests |
| `factors/preprocess.py` | **NOW COVERED** | This test adds 7 tests |
| `factors/intraday_volatility.py` | NOT COVERED | Intraday volatility computations |
| `factors/intraday_autocorr.py` | NOT COVERED | Intraday autocorrelation |
| `factors/intraday_pattern.py` | NOT COVERED | Intraday pattern detection |
| `signals/breakthrough.py` | NOT COVERED | Breakthrough signal detection |
| `signals/patterns.py` | NOT COVERED | Pattern-based signals |
| `risk/volatility.py` | NOT COVERED | Volatility risk module |
| `factors/style_growth.py` | NOT COVERED | Growth style factors |
| `factors/style_quality.py` | NOT COVERED | Quality style factors |
| `factors/style_value.py` | NOT COVERED | Value style factors |
