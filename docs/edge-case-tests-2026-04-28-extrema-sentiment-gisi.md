# Edge Case Test Report — 2026-04-28 19:30

## 测试角度

本次测试从以下三个**未覆盖**的角度对 `signals/` 层代码进行刁钻测试：

### Angle 1: `_find_local_extrema` 裁剪边界与原地修改

`_find_local_extrema`（`signals/divergence.py`）在判断局部极值时：
- 使用 `series.shift(-1)` 向后看（引入未来信息偏差）
- 通过 `iloc[:window] = False` 和 `iloc[-window:] = False` 裁剪边缘
- 当 `len(series) < 2*window` 时，正负裁剪范围**完全重叠**，所有位置都被强制设为 False，无论实际是否存在极值

**测试方法：** 构造长度恰好等于 `2*window`、小于 `2*window`、全相同值、全 NaN 的序列，验证裁剪行为是否符合预期且不修改原始输入。

### Angle 2: 情绪指标函数在病理市场数据下的行为

`signals/sentiment.py` 中的 `compute_below_net_ratio`、`compute_fed_model`、`compute_crowding_ratio`、`compute_graham_index` 等函数都用 `try/except` 静默吞掉异常，导致以下 bug 难以被发现：
- 所有 `pb_ratio` 为 NaN 时，`df["pb_ratio"] < 1.0` 的比较结果（NaN < 1.0 = False）
- `PE = 0` 时 `1/PE = inf`，导致 FED 值为 inf
- `PE = -10`（亏损股）时 FED 值应为负
- `bond_rate = 0` 时格雷厄姆指数分母为 0
- 所有 `amount` 为 NaN 时 `sum()` 返回 NaN

**测试方法：** 构造全 NaN PB、PE=0、PE 为负、bond_rate=0、全 NaN 成交额的市场快照数据，验证函数不崩溃且返回合理的默认值。

### Angle 3: GISI 在退化输入下的统计计算

`compute_gisi` 计算行业收益率与指数收益率的 Spearman 秩相关：
- 当行业数 < 5 时应返回空 DataFrame
- 当指数收益率为常数（方差为 0）时，beta = cov/var 产生 NaN
- 当指数数据只有 1 天时，pct_change 全为 NaN
- 当行业列表为空时，应直接返回空

**测试方法：** Mock 数据源返回常数指数价格、不足 5 个行业、单日指数数据，验证 GISI 计算的退化行为。

---

## 测试用例摘要

| # | 测试名称 | 测试目标 | 预期行为 | 角度 |
|---|---------|---------|---------|------|
| 1 | `test_series_shorter_than_2x_window` | 序列长度 < 2*window 时的极值检测 | 所有位置被裁剪，结果为空 | Angle 1 |
| 2 | `test_series_exactly_2x_window` | 序列长度 == 2*window 时的极值检测 | 正负裁剪覆盖所有位置 | Angle 1 |
| 3 | `test_no_inplace_mutation_of_input` | 验证原始序列不被修改 | 输入序列在调用前后完全相同 | Angle 1 |
| 4 | `test_all_identical_values` | 全相同值的极值检测 | 无局部极值 | Angle 1 |
| 5 | `test_all_nan_values` | 全 NaN 的极值检测 | 不崩溃，返回空 | Angle 1 |
| 6 | `test_extrema_on_monotonic_series` | 严格单调递增序列的极值检测 | 无局部极值 | Angle 1 |
| 7 | `test_below_net_ratio_all_nan_pb` | 全 NaN PB 的破净占比 | 返回 0% | Angle 2 |
| 8 | `test_below_net_ratio_mixed_nan_and_valid` | NaN 与有效值混合的破净占比 | NaN 不计入破净 | Angle 2 |
| 9 | `test_fed_model_pe_is_zero` | PE=0 时的 FED 模型 | 返回有限值或 inf（不应崩溃） | Angle 2 |
| 10 | `test_fed_model_pe_is_negative` | PE 为负时的 FED 模型 | FED 值为负 | Angle 2 |
| 11 | `test_crowding_ratio_all_same_amount` | 所有成交额相同时的拥挤率 | 应为 5%（top 5%） | Angle 2 |
| 12 | `test_crowding_ratio_all_nan_amount` | 全 NaN 成交额的拥挤率 | 返回 0.0 或有限值 | Angle 2 |
| 13 | `test_crowding_ratio_amount_column_missing` | 缺少 amount 列 | 返回 0.0 + "无成交额数据" | Angle 2 |
| 14 | `test_graham_index_with_zero_bond_rate` | bond_rate=0 时的格雷厄姆指数 | safe_divide 应返回有限值 | Angle 2 |
| 15 | `test_gisi_fewer_than_5_industries` | 少于 5 个行业的 GISI | 返回空 DataFrame | Angle 3 |
| 16 | `test_gisi_constant_index_returns` | 常数指数收益率的 GISI | beta=0/0=NaN，不崩溃 | Angle 3 |
| 17 | `test_gisi_single_day_index_data` | 单日指数数据的 GISI | 返回空 DataFrame | Angle 3 |
| 18 | `test_gisi_empty_industry_list` | 空行业列表的 GISI | 返回空 DataFrame | Angle 3 |
| 19 | `test_crowding_ratio_signal_strength_bounds` | 拥挤率信号强度边界 | strength ∈ [0, 1] | Angle 4 |
| 20 | `test_rsi_divergence_all_constant_prices` | 恒定价格的 RSI 背离 | 返回空结果 | Angle 5 |
| 21 | `test_divergence_signal_schema_on_valid_data` | 背离信号的 schema 验证 | 列完整、strength 有限 | Angle 5 |

---

## 发现的 Bug

### Bug 1: `_find_local_extrema` 裁剪范围重叠时无提示

**位置：** `analysis_v2/signals/divergence.py` 第 31-34 行

```python
local_high.iloc[:window] = False
local_high.iloc[-window:] = False
local_low.iloc[:window] = False
local_low.iloc[-window:] = False
```

当 `len(series) <= 2*window` 时，正负裁剪范围覆盖整个序列，导致**所有位置的极值判断结果被强制设为 False**。这在使用短窗口（如 window=5）和短序列（如回测初期）时可能导致信号完全丢失。

**严重程度：** 中 — 在正常回测中（通常数据量远大于 2*window），此 bug 不触发。但在使用最小数据集或短窗口时可能导致信号漏报。

### Bug 2: `_find_local_extrema` 的 `shift(-1)` 未来信息偏差

**位置：** `analysis_v2/signals/divergence.py` 第 28-29 行

```python
local_high = (series == rolling_max) & (series >= series.shift(1)) & (series >= series.shift(-1))
local_low = (series == rolling_min) & (series <= series.shift(1)) & (series <= series.shift(-1))
```

`shift(-1)` 向后看一天的数据来判断当前位置是否为极值。在回测中，这会导致：
- 一个"局部高点"的判断依赖于其后一天的价格
- 在实盘中，这个"后一天"数据在判断时刻是不可用的

**严重程度：** 高 — 这是未来信息泄露（look-ahead bias），会导致回测结果虚高。

### Bug 3: `compute_fed_model` 在 PE=0 时返回 inf

**位置：** `analysis_v2/signals/sentiment.py` 第 267 行

```python
fed_value = safe_divide(1.0, latest_pe) - bond_rate
```

当 `latest_pe = 0` 时，`safe_divide(1.0, 0.0)` 可能返回 inf（取决于 safe_divide 的 fill_value 配置）。这会导致 FED 值变为 inf，后续比较 `fed_value > 0.05` 为 True，产生错误的"极具吸引力"信号。

**严重程度：** 中 — PE=0 在实际中很少见（完全零估值），但亏损股（PE 为负）更常见。

### Bug 4: `safe_divide` 在 `safe_divide(1.0, pe)` 中的 `pe` 为 NaN 时

**位置：** `analysis_v2/signals/sentiment.py` 第 312 行

```python
graham_index = safe_divide(safe_divide(1.0, pe), bond_rate)
```

如果 `pe` 是 NaN（来自指数估值数据缺失），`1.0 / NaN = NaN`，然后 `safe_divide(NaN, bond_rate)` 取决于 safe_divide 是否处理 NaN 输入。

**严重程度：** 低 — 外层有 try/except 保护，不会崩溃。

---

## 代码薄弱环节分析

### 1. `signals/divergence.py` — `_find_local_extrema`

该函数是整个背离信号体系的核心，但存在三个问题：
- **未来信息泄露**：`shift(-1)` 使用了不可用的未来数据
- **裁剪副作用**：`iloc[:window] = False` 和 `iloc[-window:] = False` 直接修改返回的 Series，虽然不影响原始输入，但在边界情况下会完全消除所有信号
- **无最小数据量检查**：函数不检查输入序列是否足够长以产生有意义的极值判断

### 2. `signals/sentiment.py` — 情绪指标函数

所有情绪指标函数都用 `try/except: pass` 静默吞掉异常，使得：
- **数值溢出**（PE=0 → inf）不会被捕获
- **NaN 传播**（全 NaN 列）不会被检测
- **零值除法**（bond_rate=0）依赖 `safe_divide` 的行为，但调用方不验证结果是否有限

建议：在每个函数返回前添加 `assert np.isfinite(...)` 或日志记录异常。

### 3. `safe_divide` 工具函数

`safe_divide` 的行为直接影响所有使用它的函数的正确性。如果 `fill_value` 配置不当（如默认为 0.0），则在分母为 0 时返回 0，可能掩盖真实的计算错误。

---

## 执行状态

⚠️ **测试未能执行**：workspace 环境因 "No space left on device" 错误导致 bash 无法启动（`/etc/passwd` 锁定失败）。测试文件已成功写入，但无法在隔离环境中运行 `pytest`。

测试文件位置：`tests/test_edge_case_extrema_sentiment_gisi_20260428.py`

---

## 修复建议（不在此次提交范围内）

1. **修复 `_find_local_extrema` 的未来信息偏差**：移除 `shift(-1)` 和 `shift(1)` 的前向/后向引用，仅使用历史数据判断极值
2. **添加裁剪范围检查**：在裁剪前检查 `len(series) > 2*window`，否则返回空结果
3. **情绪指标添加返回值验证**：在每个函数返回前检查 `fed_value`、`graham_index`、`crowding_ratio` 是否有限
4. **统一空 DataFrame schema**：所有信号在空数据时应返回带有预期列名的空 DataFrame（已有测试在 `test_edge_case_signals_20260426.py` 中覆盖）
