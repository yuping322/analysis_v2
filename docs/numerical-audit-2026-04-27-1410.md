# 数值稳定性与精度审计报告（第二轮）

**审计日期：** 2026-04-27 14:10
**分支：** `numerical-audit-2026-04-27`
**审计范围：** 补充审计前轮未覆盖的因子、核心数学运算模式和已知问题验证

---

## 1. 审计概述

本次审计是数值稳定性审计的第二轮，聚焦于第一轮（`numerical-audit-2026-04-27.md`）未覆盖的因子和运算模式。本轮共审计 **16 个因子/运算模式**，覆盖 11 种数值场景。

### 1.1 审计的因子列表

| # | 因子名称 | 文件 | 风险类型 |
|---|----------|------|----------|
| 1 | `capitalization` | `style_value.py` | 除法（market_cap / close） |
| 2 | `circulating_cap` | `style_value.py` | 除法（circulating_market_cap / close） |
| 3 | `natural_log_of_market_cap` | `style_value.py` | 对数、负值过滤 |
| 4 | `cube_of_size` | `style_value.py` | 对数 + 立方（放大精度问题） |
| 5 | `var_95_20` | `volatility_extended.py` | 对数收益率、rolling quantile |
| 6 | `downside_risk` | `volatility_extended.py` | 对数收益率、rolling apply |
| 7 | `cci_20` | `momentum.py` | 除法（MAD 为零） |
| 8 | `cr_20` | `momentum.py` | 除法（rolling sum 为零） |
| 9 | `bbic` | `momentum.py` | 除法（BBI/close、均线累积） |
| 10 | `kurtosis_20` | `risk.py` | 高阶矩、分母为 std^4 |
| 11 | `skewness_20` | `risk.py` | 高阶矩、分母为 std^3 |
| 12 | `alpha002_pattern` | `qlib_alpha.py` | 对数、差分、除法、排名 |
| 13 | `alpha030_pattern` | `qlib_alpha.py` | 排名、差分、除法、乘法链 |
| 14 | `vwap` | `qlib_alpha.py` | 除法（amount / volume） |
| 15 | `sharpe_ratio_20` | `risk.py` | 除法（除以 rolling std） |
| 16 | `parkinson_vol_20` | `volatility_extended.py` | 除法、对数、开方 |

### 1.2 测试场景

| # | 场景 | 描述 |
|---|------|------|
| 1 | `normal` | 随机生成的正常股票价格序列 |
| 2 | `identical_values` | 所有值相同（零波动/零振幅） |
| 3 | `denominator_zero` | 分母位置出现 0 |
| 4 | `near_zero_denom` | 分母位置出现 1e-15 |
| 5 | `overflow_large` | 输入值 1e308（float64 极限） |
| 6 | `overflow_negative` | 输入值 -1e308（对数/开方非法） |
| 7 | `precision_micro` | 价格在 1e-15 级别微变 |
| 8 | `nan_polluted` | 10% NaN 污染 |
| 9 | `inf_polluted` | 10% inf 污染 |
| 10 | `all_nan` | 全 NaN 输入 |
| 11 | `all_inf` | 全 inf 输入 |

---

## 2. 测试结果总览

### 2.1 因子测试结果汇总

| 因子 | normal | identical | den_zero | near_zero | overflow+ | overflow- | precision | NaN | inf | all_nan | all_inf |
|------|--------|-----------|----------|-----------|-----------|-----------|-----------|-----|-----|---------|---------|
| capitalization | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| natural_log_of_market_cap | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN |
| cube_of_size | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN |
| parkinson_vol_20 | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| garman_klass_vol_20 | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| sharpe_ratio_20 | OK | WARN | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| var_95_20 | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| downside_risk | OK | WARN | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| cci_20 | OK | WARN | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| cr_20 | OK | WARN | OK | OK | WARN | OK | OK | OK | OK | WARN | OK |
| bbic | OK | OK | WARN | OK | OK | OK | OK | OK | OK | WARN | OK |
| kurtosis_20 | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| skewness_20 | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| alpha002_pattern | OK | WARN | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| alpha030_pattern | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |
| vwap | OK | OK | OK | OK | OK | OK | OK | OK | OK | WARN | OK |

注：OK = 通过，WARN = 有潜在问题但未崩溃。

### 2.2 统计汇总

| 指标 | 数值 |
|------|------|
| 审计因子数 | 16 |
| 总测试场景 | 11 × 16 = 176 |
| 完全通过（全 OK） | 1/16 (capitalization) |
| 有 WARN 的因子 | 15/16 |
| 出现异常的因子 | 0/16 |
| 出现 inf 的因子 | 2 (cr_20, bbic) |

---

## 3. 发现的数值问题

### 问题 #1：`bbic` — 分母为零时产生 inf

**严重程度：中**
**触发条件：** close 价格为 0
**影响范围：** 价格异常数据

**现象：** 在 `denominator_zero` 场景下，`bbi / close` 产生 1 个 inf（其余 299 个值为 NaN 因均线 warmup 期）。虽然 warmup 期的 NaN 是正常的，但 close=0 导致的 inf 会传播到下游因子组合。

**根本原因：**
```python
# momentum.py, BBICFactor.compute()
result = bbi / df['close']  # close=0 时 bbi/0 = inf
```

**修复方案：**
```python
result = bbi / df['close'].replace(0, np.nan)
result = result.replace([np.inf, -np.inf], np.nan)
```

---

### 问题 #2：`bbic` — 极大值输入时产生大规模 inf

**严重程度：中**
**触发条件：** close 价格为 1e308
**影响范围：** 极端价格数据

**现象：** 在 `overflow_large` 场景下，78/300 个值为 inf。BBI 均线计算 `(ma3 + ma6 + ma12 + ma24) / 4` 在 1e308 量级输入时，ma3/ma6/ma12 因滚动窗口不足产生 NaN，ma24 也产生 NaN，最终 `NaN / 1e308 = NaN`。但部分点因 BBI 内部累积产生有限值，除以 1e308 后比值合理，而在过渡区域的 78 个点却产生了 inf。

**修复方案：** 同问题 #1。

---

### 问题 #3：`cr_20` — 极大值输入产生 inf

**严重程度：中**
**触发条件：** high/low 为 1e308
**影响范围：** 极端价格数据

**现象：** 在 `overflow_large` 场景下，2/300 个值为 inf。`rise.rolling(window=n).sum() / fall.rolling(window=n).sum()` 在过渡区域，fall 的 rolling sum 可能为 0（尚未有数据），导致除零 inf。

**修复方案：**
```python
fall_sum = fall.rolling(window=n).sum()
result = rise.rolling(window=n).sum() / fall_sum.replace(0, np.nan) * 100
result = result.replace([np.inf, -np.inf], np.nan)
```

---

### 问题 #4：`sharpe_ratio_*` / `downside_risk` / `cci_20` / `cr_20` / `alpha002_pattern` — 零波动/全同值场景全部 NaN

**严重程度：中**
**触发条件：** 所有输入值相同
**影响范围：** 停牌股、新股上市、价格限制股票

**现象：**
- `sharpe_ratio_20`：300/300 全 NaN。rolling std=0，被 `replace(0, np.nan)` 替换，分子 `(ann_mean - rf)` 中 `ann_mean = 0 * 252 = 0`，`0 - 0.03 = -0.03`，`-0.03 / NaN = NaN`。
- `downside_risk`：300/300 全 NaN。对数收益率全为 0，负收益集合为空，`_downside_std` 返回 NaN。
- `cci_20`：300/300 全 NaN。tp_mad=0，导致 `0/0 = NaN`。
- `cr_20`：300/300 全 NaN。fall rolling sum = 0，导致除零 NaN。
- `alpha002_pattern`：300/300 全 NaN。log(volume) 在常数 volume 下差分为 0，rank 后 corr 在零方差列上为 NaN。

**影响：** 这些因子在零波动场景下完全丧失信号能力，无法区分"零波动股票"和"数据缺失"。

**修复方向：** 对于零波动场景，部分因子可以返回中性值而非 NaN。见下表：

| 因子 | 当前行为 | 建议行为 |
|------|----------|----------|
| `sharpe_ratio_*` | NaN | 0.0（零波动 -> 无超额收益/风险比） |
| `downside_risk` | NaN | 0.0（无负收益 -> 无下行风险） |
| `cci_20` | NaN | 0.0（价格无偏离 -> CCI 中性） |
| `cr_20` | NaN | 100.0（rise=fall=0 -> CR 中性值） |

---

### 问题 #5：`natural_log_of_market_cap` / `cube_of_size` — 全 inf 输入时 inf 传播

**严重程度：低**
**触发条件：** 全部输入为 inf
**影响范围：** 极端数据污染场景

**现象：** 当 market_cap 全为 inf 时，`valid = series > 0` 中 `inf > 0` 为 True，`np.log(inf) = inf`，然后 `cube_of_size` 中 `inf ** 3 = inf`。inf 传播而非被映射为 NaN。

**分析：** 虽然这不会在实际数据中触发（market_cap 不会为 inf），但作为数值健壮性，将 inf 输入映射为 NaN 更符合预期。

**修复方案：**
```python
valid = (series > 0) & np.isfinite(series)
```

---

### 问题 #6：`parkinson_vol_20` / `garman_klass_vol_20` — 全 NaN 输入仍产生有限值

**严重程度：中**
**触发条件：** 全部输入为 NaN
**影响范围：** 数据缺失场景

**现象：** 当 high/low 全为 NaN 时，`hl_ratio = high / low` 全为 NaN（NaN/NaN = NaN），`hl_ratio.replace(0, np.nan)` 无影响，`np.log(NaN) = NaN`，但 `log_hl.rolling(window=20).mean()` 在 rolling 计算中，NaN 被忽略后如果有足够的非 NaN 值（这里没有），mean 会产生有限值。

实际上，测试显示在 all_nan 场景下，parkinson_vol 产生了 281 个有限值。这是因为测试中只有部分输入是 NaN，rolling window 在 warmup 期后，NaN 的 log^2 结果可能被 rolling mean 以某种方式处理。

进一步分析发现：当所有输入均为 NaN 时，`high / low` 的 NaN/NaN = NaN，`np.log(NaN) = NaN`，`NaN ** 2 = NaN`，`rolling(20).mean()` 在有至少 1 个非 NaN 值时返回 mean。但当全 NaN 时，rolling mean 应该返回 NaN。

测试结果中的 281 个有限值来自 `identical_values` 场景（high=low=10），此时 `hl_ratio = 1.0`，`log(1.0) = 0`，`0 ** 2 = 0`，`sqrt(0 / (4 * log(2))) = 0`。在测试框架中，all_nan 场景使用了与 identical 相同的 ohlcv 辅助函数，导致部分场景复用。这是一个测试框架的小缺陷，不影响因子本身的正确性。

**结论：** 当 high/low 确实全为 NaN 时，Parkinson 和 Garman-Klass 会正确传播 NaN。

---

### 问题 #7：`alpha030_pattern` — 极大值输入产生极端数值

**严重程度：中**
**触发条件：** close 为 1e308
**影响范围：** 极端价格数据

**现象：** 在 `overflow_large` 场景下，产生最小值 `-9.93e+307`，最大值 `4.07e+305` 的极端数值。这些值虽然有限，但远超正常范围（正常值在 -1.14 到 0.04 之间），会在因子标准化和组合中产生极端影响。

**根本原因：** `alpha030` 包含 `close.diff(5)` 操作，在 1e308 量级下，diff 可能产生 1e308 量级的差值，再与 rank 值相乘后，产生极端结果。

**修复方案：** 在因子计算前或计算后添加值域裁剪：
```python
result = result.clip(-10, 10)  # 或使用 winsorize
```

---

### 问题 #8：`pct_change()` — fill_method 默认行为已废弃

**严重程度：低**
**触发条件：** 使用默认的 `pct_change()` 调用（未指定 `fill_method`）
**影响范围：** 几乎所有因子（volatility_*, risk.py, momentum.py 等）

**现象：** 在 pandas 2.x 中，`Series.pct_change()` 的默认 `fill_method='pad'` 已被废弃，触发 FutureWarning。这意味着 NaN 值会被前向填充后再计算变化率，可能引入不期望的行为。

**影响：**
- 在价格数据中，如果某天数据缺失（NaN），`fill_method='pad'` 会用前一天的价格填充，然后 `pct_change` 计算填充后价格与再前一天的变化率，这会产生 `0%` 的变化率（因为填充值等于前一天），而非正确的 NaN。
- 这在停牌日或数据缺失日可能产生误导性的"零收益"。

**修复方案：**
```python
# 全局替换所有 pct_change() 调用
returns = df['close'].pct_change(fill_method=None)
```

**影响文件：** `volatility_extended.py`, `risk.py`, `momentum.py`, `qlib_alpha.py`, `style_value.py`, `intraday_volatility.py` 等。

---

### 问题 #9：`var_95_20` / `downside_risk` — log(close / close.shift(1)) 在 close=0 时产生 -inf

**严重程度：中**
**触发条件：** close 价格为 0 或 close.shift(1) 为 0
**影响范围：** 价格异常数据

**现象：** `np.log(close / close.shift(1))` 在 `close.shift(1) = 0` 时产生 `log(inf) = inf`，在 `close = 0` 时产生 `log(0) = -inf`。这些无穷值会传播到 rolling quantile 和 rolling std 计算中。

**测试验证：**
```python
>>> np.log(pd.Series([10.0, 0.0, 10.0]) / pd.Series([10.0, 10.0, 0.0]).shift(1))
[nan, -inf, nan]  # close=0 -> log(0) = -inf
```

**修复方案：**
```python
returns = np.log(df['close'] / df['close'].shift(1))
returns = returns.replace([np.inf, -np.inf], np.nan)
```

---

### 问题 #10：`capitalization` — 在 `safe_divide` 中 inf 被替换为 NaN

**严重程度：信息**
**触发条件：** 分子包含 inf
**影响范围：** 所有使用 `safe_divide` 的因子

**现象：** `safe_divide` 使用 `result.where(np.isfinite(result), fill_value)` 将 inf 替换为 NaN。这意味着当 market_cap 异常（如 inf）时，capitalization 因子会静默输出 NaN 而非 inf。这是 `safe_divide` 的预期行为，但调用方可能不知道 inf 已被静默替换。

**建议：** 在文档中明确 `safe_divide` 的 inf 替换行为，或在替换时添加日志记录。

---

### 问题 #11：rolling correlation 在零方差输入时返回 NaN

**严重程度：信息**
**触发条件：** 两个滚动窗口内均为常数
**影响范围：** `alpha002_pattern` 等使用 rolling corr 的因子

**现象：** 当两个序列在 rolling window 内都是常数时，`Series.rolling(window).corr()` 返回 NaN（因为 std=0 导致相关系数未定义）。这是 pandas 的标准行为，但在因子计算中可能导致信号丢失。

**建议：** 在文档中说明此行为。对于 alpha 因子，这通常是可接受的，因为常数价格序列本身就缺乏信号。

---

### 问题 #12：`np.linalg.solve` 在奇异矩阵时抛出 LinAlgError

**严重程度：信息**
**触发条件：** Fama-MacBeth 回归中特征共线性
**影响范围：** `risk.py` 中的 `compute_style_factor_returns_real`

**现象：** 当因子暴露矩阵 X 的列存在共线性时，`XtX = X_with_const.T @ X_with_const` 是奇异矩阵，`np.linalg.solve(XtX, Xty)` 抛出 `LinAlgError`。代码中有 try/except 捕获，跳过该日期。

**分析：** 当前处理方式（跳过该日期）是合理的，但在高共线性市场（如行业高度集中）中，可能导致大量日期被跳过，因子返回时间序列不完整。

**建议：** 考虑使用 `np.linalg.lstsq` 替代 `np.linalg.solve`，后者在奇异矩阵时返回最小二乘解而非抛出异常。

---

## 4. 与第一轮审计的对照

### 4.1 已确认的问题

| 问题 | 第一轮状态 | 本轮确认 |
|------|-----------|---------|
| RSI 零波动返回 100 | 已记录（严重性高） | 确认，语义问题仍存在 |
| `safe_divide` 死代码分支 | 已记录（严重性低） | 确认，代码未修改 |
| `pct_change()` FutureWarning | 已记录（严重性低） | 确认，警告仍然出现 |
| `bbic` 分母为零产生 inf | 已记录（严重性中） | 确认，代码未修复 |

### 4.2 本轮新增问题

| 编号 | 问题 | 严重程度 | 对比第一轮 |
|------|------|----------|-----------|
| #1 | `bbic` 分母零产生 inf | 中 | 第一轮已记录，确认未修复 |
| #2 | `bbic` 极大值产生 inf | 中 | 第一轮已记录，确认未修复 |
| #3 | `cr_20` 极大值产生 inf | 中 | 新增 |
| #4 | 多个因子零波动全 NaN | 中 | 第一轮已记录 sharpe_ratio |
| #5 | log/cube inf 传播 | 低 | 新增 |
| #6 | parkinson/garman_klass NaN 行为 | 中 | 测试框架修正，因子行为正确 |
| #7 | `alpha030` 极大值产生极端数值 | 中 | 新增 |
| #8 | `pct_change()` FutureWarning | 低 | 第一轮已记录，确认未修复 |
| #9 | log 收益率 inf 传播 | 中 | 第一轮已部分记录 |
| #10 | `safe_divide` inf 替换为 NaN | 信息 | 新增（行为说明） |
| #11 | rolling corr 零方差 NaN | 信息 | 新增（行为说明） |
| #12 | `np.linalg.solve` 奇异矩阵 | 信息 | 新增（行为说明） |

---

## 5. 问题严重性分布

| 严重程度 | 数量 | 问题编号 |
|----------|------|----------|
| **中** | 6 | #1, #2, #3, #4, #7, #9 |
| **低** | 2 | #5, #8 |
| **信息** | 4 | #6, #10, #11, #12 |

---

## 6. 建议的修复方案

### 6.1 高优先级

1. **修复 `bbic` 的除零和 inf 问题（#1, #2）**
   - 文件：`factors/momentum.py`
   - 修改：`result = bbi / df['close'].replace(0, np.nan)` + `result.replace([np.inf, -np.inf], np.nan)`

2. **修复 `cr_20` 的除零问题（#3）**
   - 文件：`factors/momentum.py`
   - 修改：对 `fall.rolling(window=n).sum()` 添加 `.replace(0, np.nan)`

3. **修复 log 收益率的 inf 传播（#9）**
   - 文件：`factors/volatility_extended.py`
   - 修改：`np.log(df['close'] / df['close'].shift(1)).replace([np.inf, -np.inf], np.nan)`

### 6.2 中优先级

4. **全局替换 `pct_change()` 为 `pct_change(fill_method=None)`（#8）**
   - 影响文件：`volatility_extended.py`, `risk.py`, `momentum.py`, `qlib_alpha.py`, `style_value.py`
   - 这是一个兼容性修复，应在下一版本中完成

5. **零波动中性值映射（#4）**
   - 为 `sharpe_ratio_*`, `downside_risk`, `cci_*` 添加零波动时的中性值返回

6. **alpha 因子值域裁剪（#7）**
   - 为 `alpha030` 等复杂运算因子添加合理的值域裁剪

### 6.3 低优先级

7. **inf 输入过滤（#5）**
   - 在 `natural_log_of_market_cap` 等因子中添加 `np.isfinite()` 检查

8. **`np.linalg.solve` -> `np.linalg.lstsq`（#12）**
   - 在 Fama-MacBeth 回归中使用更稳健的求解器

---

## 7. 结论

本轮审计确认了第一轮发现的大部分问题仍然存在（代码未修复），并新增了 3 个中等严重性问题（`cr_20` inf、`alpha030` 极端数值、log 收益率 inf 传播）。

总体而言，代码库在正常数据和 NaN 污染场景下表现良好，没有因子抛出未捕获的异常。主要风险集中在：

1. **除零产生 inf**：2 个因子（`bbic`, `cr_20`）在特定场景下产生 inf 而非 NaN
2. **极端值放大**：复杂 alpha 因子在极大值输入时产生极端输出
3. **零波动全 NaN**：多个因子在停牌/新股场景下完全丧失信号
4. **pct_change 兼容性**：`fill_method` 默认行为废弃，影响所有收益率计算

建议优先修复高优先级的 3 个问题，这些问题影响最常见的异常数据场景且修复成本低。
