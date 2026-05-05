# 数值稳定性与精度审计报告

**审计日期：** 2026-04-27
**分支：** `numerical-audit-2026-04-27`
**审计范围：** 因子计算模块和核心技术指标的数值稳定性

---

## 1. 审计概述

本次审计对 analysis_v2 代码库中的 14 个因子和 9 个核心指标进行了全面的数值稳定性测试，覆盖 11 种数值场景：正常数据、全同值、分母为零、分母接近零、极大值溢出、负极大值溢出、微小差异精度、NaN 污染、无穷值污染、全无穷值、全 NaN。

### 1.1 审计的因子列表

| # | 因子名称 | 文件 | 风险类型 |
|---|----------|------|----------|
| 1 | `atr_norm` | `volatility_extended.py` | 除法（ATR/close） |
| 2 | `parkinson_vol_20` | `volatility_extended.py` | 对数、除法、开方 |
| 3 | `garman_klass_vol_20` | `volatility_extended.py` | 对数、开方、clip |
| 4 | `downside_risk` | `volatility_extended.py` | 对数收益率、rolling std |
| 5 | `sharpe_ratio_20` | `risk.py` | 除法（除以 std=0） |
| 6 | `sharpe_ratio_60` | `risk.py` | 除法（除以 std=0） |
| 7 | `sharpe_ratio_120` | `risk.py` | 除法（除以 std=0） |
| 8 | `variance_20` | `risk.py` | 方差、年化 |
| 9 | `kurtosis_20` | `risk.py` | 高阶矩、分母为 std³ |
| 10 | `skewness_20` | `risk.py` | 偏度、分母为 std² |
| 11 | `cci_10` | `momentum.py` | 除法（除以 mean deviation） |
| 12 | `cr_20` | `momentum.py` | 除法（除以 rolling sum） |
| 13 | `trix_5` | `momentum.py` | 除法（除以 shifted EMA） |
| 14 | `bbic` | `momentum.py` | 除法（BBI/close） |

### 1.2 审计的指标列表

| # | 指标名称 | 文件 | 风险类型 |
|---|----------|------|----------|
| 1 | `rsi_14` | `indicators.py` | 除法（gain/loss=0） |
| 2 | `kdj_9` | `indicators.py` | 除法（high-low=0） |
| 3 | `wr_14` | `indicators.py` | 除法（high-low=0） |
| 4 | `cci_14` | `indicators.py` | 除法（MD=0） |
| 5 | `boll_20` | `indicators.py` | std 计算溢出 |
| 6 | `adx_14` | `indicators.py` | 除法（smoothed_tr=0） |
| 7 | `mfi_14` | `indicators.py` | 除法（negative_mf=0） |
| 8 | `roc_12` | `indicators.py` | 除法（shifted close=0） |
| 9 | `bias_10` | `indicators.py` | 除法（MA=0） |

---

## 2. 测试结果总览

### 2.1 因子测试结果

| 因子 | 正常 | 全同值 | 分母零 | 分母近零 | 极大值 | 负极大值 | 精度 | NaN | 无穷 | 全无穷 | 全NaN |
|------|------|--------|--------|----------|--------|----------|------|-----|------|--------|-------|
| atr_norm | W⚠️ | OK | W⚠️ inf | W⚠️ 大值 | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| parkinson_vol_20 | W⚠️ | OK | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| garman_klass_vol_20 | W⚠️ | OK | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| downside_risk | W⚠️ | W⚠️ NaN | W⚠️ NaN | W⚠️ NaN | W⚠️ NaN | W⚠️ NaN | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN |
| sharpe_ratio_20 | W⚠️ | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| sharpe_ratio_60 | W⚠️ | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| sharpe_ratio_120 | W⚠️ | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| variance_20 | W⚠️ | OK | W⚠️ NaN | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| kurtosis_20 | W⚠️ | OK | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN |
| skewness_20 | W⚠️ | OK | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN |
| cci_10 | W⚠️ | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| cr_20 | W⚠️ | OK | OK | OK | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| trix_5 | W⚠️ | OK | OK | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| bbic | W⚠️ | OK | W⚠️ inf | W⚠️ 大值 | W⚠️ inf | W⚠️ inf | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |

注：W⚠️ = WARNING（有潜在问题），OK = 通过。

### 2.2 指标测试结果

| 指标 | 正常 | 全同值 | 分母零 | 分母近零 | 极大值 | 负极大值 | 精度 | NaN | 无穷 | 全无穷 | 全NaN |
|------|------|--------|--------|----------|--------|----------|------|-----|------|--------|-------|
| rsi_14 | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| kdj_9 | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| wr_14 | W⚠️ | W⚠️ NaN | OK | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| cci_14 | W⚠️ | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| boll_20 | W⚠️ | OK | OK | OK | W⚠️ 大值 | W⚠️ 大值 | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| adx_14 | W⚠️ | W⚠️ NaN | OK | OK | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| mfi_14 | W⚠️ | W⚠️ NaN | W⚠️ NaN | OK | W⚠️ NaN | W⚠️ NaN | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| roc_12 | W⚠️ | OK | OK | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |
| bias_10 | W⚠️ | OK | OK | OK | OK | OK | OK | OK | OK | W⚠️ NaN | W⚠️ NaN |

---

## 3. 发现的数值问题

### 问题 #1：`atr_norm` — 分母为零时产生 inf

**严重程度：中**
**触发条件：** close 价格为 0 时，`atr_val / df['close']` 产生无穷大
**影响范围：** 停牌股恢复首日、新上市股票、价格异常数据

**现象：** 当分母 `close` 为 0 时（298/300 个 NaN，2/300 个 inf），产生无意义的无穷大值。下游因子组合会因 inf 污染而失效。

**修复方案：**
```python
# volatility_extended.py, ATRNormFactor.compute()
result = atr_val / df['close'].replace(0, np.nan)
result = result.replace([np.inf, -np.inf], np.nan)
```

---

### 问题 #2：`bbic` — 极大值输入产生大规模 inf

**严重程度：高**
**触发条件：** close 价格为 1e308 时，BBI 均线累积产生 inf
**影响范围：** 所有使用极大值价格的场景（加密资产、高通胀货币）

**现象：** 在 `overflow_large` 场景下，276/300 个值为 inf。BBI 均线 `(ma3 + ma6 + ma12 + ma24) / 4` 在除以接近 float64 max 的 close 时，虽然除法本身没问题，但如果 close 本身是 1e308，任何微小波动都会导致 overflow。

**修复方案：**
```python
# momentum.py, BBICFactor.compute()
result = bbi / df['close'].replace(0, np.nan)
result = result.replace([np.inf, -np.inf], np.nan)
```

---

### 问题 #3：`sharpe_ratio_*` — 全同值（零波动）时全部输出 NaN

**严重程度：高**
**触发条件：** 所有收盘价相同（零波动），std=0
**影响范围：** 停牌股、新股上市初期、价格限制股票

**现象：** `sharpe_ratio_20/60/120` 在全同值场景下 300/300 个值为 NaN。虽然用 `replace(0, np.nan)` 处理了分母，但 `returns.rolling(window=20).std()` 本身就是 0（因为 pct_change 全为 0），被替换为 NaN 后整个结果全是 NaN。这意味着这些因子无法区分"无波动股票"和"数据缺失"。

**修复方案：**
```python
# risk.py, SharpeRatio*Factor.compute()
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
# 当 std 为 0（零波动）时，返回中性值 0 而非 NaN
ann_std_safe = ann_std.copy()
ann_std_safe = ann_std_safe.where(ann_std_safe > 0, np.nan)
result = (ann_mean - rf) / ann_std_safe
# 可选：对零波动情况单独处理
result = result.fillna(0.0)  # 零波动 -> Sharpe = 0（中性）
```

---

### 问题 #4：`downside_risk` — 多数场景全部输出 NaN

**严重程度：高**
**触发条件：** 全同值、分母为零、近零分母、极大值、负极大值、微小精度
**影响范围：** 所有零波动或极端值场景

**现象：** `downside_risk` 在 7/11 个场景下全部返回 NaN。原因在于 `np.log(df['close'] / df['close'].shift(1))` 在 close 不变时为 `log(1) = 0`，所有收益为 0，负收益集合为空（`len(negative) < 2`），始终返回 NaN。更严重的是，即使有正常的 NaN 污染（10% NaN），也只产出 17/300 个有效值，因子可用性极低。

**修复方案：**
```python
# volatility_extended.py, DownsideRiskFactor.compute()
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0  # 无负收益 -> 下行风险为 0，而非 NaN
    return negative.std()
```

---

### 问题 #5：`kurtosis_20` / `skewness_20` — 微小精度场景全部输出 NaN

**严重程度：中**
**触发条件：** 价格差异在 1e-14 级别
**影响范围：** 高精度价格数据

**现象：** 当价格差异仅为 1e-14 时，`pct_change()` 产生的值太小，rolling 计算的 std 接近 0，导致 kurtosis/skewness 分母 `std^3` 或 `std^2` 接近机器精度极限，全部产生 NaN。这是高阶矩计算的固有问题，但在高精度数据场景下更容易触发。

**修复方案：**
```python
# risk.py, Kurtosis*Factor / Skewness*Factor
returns = df['close'].pct_change()
# 在计算高阶矩前检查 std 是否过小
rolling_std = returns.rolling(window=20).std()
# 如果 std 过小，跳过计算或返回 0
result = returns.rolling(window=20).kurt()
result = result.where(rolling_std > 1e-12, 0.0)
```

---

### 问题 #6：`bbic` — 分母为零时产生 inf

**严重程度：中**
**触发条件：** close 价格为 0
**影响范围：** 价格异常数据

**现象：** 1/300 个值为 inf（其余 299/300 为 NaN），分母 close=0 时 `bbi / df['close']` 产生 inf。

**修复方案：** 同问题 #2。

---

### 问题 #7：`cci_*` — 全同值和高值输入全部输出 NaN

**严重程度：中**
**触发条件：** 全同值、极大值、负极大值
**影响范围：** 停牌股、极端价格数据

**现象：** CCI 在 `identical_values`、`overflow_large`、`overflow_negative` 场景下全部返回 NaN。原因是 `tp_mad`（mean absolute deviation）在常数值输入时为 0，导致除法 `0/0 = NaN`。极大值场景下，tp 计算本身不溢出，但后续的 `(tp - ma_tp)` 在浮点精度下可能产生 NaN。

**修复方案：**
```python
# momentum.py, _cci()
return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))
# 改为
tp_mad_safe = tp_mad.where(tp_mad > 1e-12, np.nan)
return (tp - tp_mean) / (0.015 * tp_mad_safe)
```

---

### 问题 #8：`parkinson_vol_20` / `garman_klass_vol_20` — 分母为零时全部输出 NaN

**严重程度：中**
**触发条件：** high/low 为 0 导致 log(0) = -inf
**影响范围：** 价格异常数据（价格为 0）

**现象：** 虽然代码使用 `hl_ratio.replace(0, np.nan)` 处理了除零，但 `np.log(NaN) = NaN`，后续所有计算都传播 NaN。在 `denominator_zero` 场景下 300/300 个值为 NaN。

**修复方案：** 当前处理方式（替换 0 为 NaN）是合理的，但应在文档中明确说明此行为。

---

### 问题 #9：`pct_change()` FutureWarning — fill_method 废弃

**严重程度：低**
**触发条件：** 使用默认的 `pct_change()` 调用
**影响范围：** 所有使用 `pct_change()` 的因子和指标

**现象：** pandas 已废弃 `pct_change()` 的默认 `fill_method='pad'` 参数。如果不显式指定 `fill_method=None`，未来版本会改变行为。

**修复方案：**
```python
# 所有 pct_change() 调用
returns = df['close'].pct_change(fill_method=None)
```

---

### 问题 #10：`kdj` — 全同值输入产生全 NaN

**严重程度：中**
**触发条件：** high == low（零振幅）
**影响范围：** 停牌股、新股上市

**现象：** `rsv = (close - low_n) / (high_n - low_n) * 100` 在 `high_n == low_n` 时产生 `0/0 = NaN`。k、d、j 三个输出全部为 NaN。虽然 NaN 传播不会 crash，但下游信号模块可能产生误判。

**修复方案：**
```python
# indicators.py, kdj()
rsv = (close - low_n) / (high_n - low_n).replace(0, np.nan) * 100
# 或更明确地：
denom = (high_n - low_n).where(high_n != low_n, 1.0)
rsv = (close - low_n) / denom * 100
rsv = rsv.where(high_n != low_n, 50.0)  # 零振幅 -> RSV=50（中性）
```

---

### 问题 #11：`mfi_14` — 全同值和分母为零时全部输出 NaN

**严重程度：中**
**触发条件：** 价格无变化（positive_mf = negative_mf = 0）
**影响范围：** 停牌股、低波动股

**现象：** MFI 在 `identical_values`、`denominator_zero`、`overflow_large`、`overflow_negative` 场景下全部返回 NaN。`positive_mf / negative_mf` 在两者都为 0 时产生 NaN。

**修复方案：**
```python
# indicators.py, mfi()
ratio = positive_mf / negative_mf.replace(0, np.nan)
mfi_value = 100 - (100 / (1 + ratio))
# 当 positive_mf 和 negative_mf 都为 0 时，MFI 应为 50（中性）
mfi_value = mfi_value.fillna(50.0)
```

---

### 问题 #12：`rsi` — 零波动时 fillna(100) 的语义问题

**严重程度：高（已在 correctness 审计中记录，此处确认）**
**触发条件：** 价格无变化窗口 >= 14 天
**影响范围：** 停牌股恢复、新股上市

**现象：** RSI 在零波动时通过 `fillna(100)` 填充为 100，但零波动的含义是"市场无交易意愿"，不等于"极端超买"。此问题在 `data_integrity_calculation_correctness.md` 中已详细记录。

**修复方案：** 参考 correctness 审计文档中的建议。

---

## 4. 统计总结

### 4.1 因子模块统计

| 指标 | 数值 |
|------|------|
| 审计因子数 | 14 |
| 总测试场景 | 11 × 14 = 154 |
| 完全通过（全 OK） | 0 |
| 部分通过 | 14 |
| 发现 inf 问题 | 3 个因子 |
| 发现 NaN 传播问题 | 11 个因子 |
| 发现精度问题 | 2 个因子 |
| 发现大值溢出 | 2 个因子 |

### 4.2 指标模块统计

| 指标 | 数值 |
|------|------|
| 审计指标数 | 9 |
| 总测试场景 | 11 × 9 = 99 |
| 完全通过（全 OK） | 1（RSI） |
| 部分通过 | 8 |
| 全同值场景全 NaN | 5 个指标 |
| 极大值场景全 NaN | 3 个指标 |

### 4.3 问题严重性分布

| 严重程度 | 数量 | 问题编号 |
|----------|------|----------|
| **高** | 4 | #2, #3, #4, #12 |
| **中** | 7 | #1, #5, #6, #7, #8, #10, #11 |
| **低** | 1 | #9 |

---

## 5. 建议的修复方案

### 5.1 统一除零处理

在 `analysis_v2/core/utils.py` 中增强 `safe_divide` 函数，并确保所有因子和指标使用统一的安全除法：

```python
def safe_divide(numerator, denominator, fill_value=np.nan):
    """统一安全除法，处理除零、inf、NaN。"""
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(denominator, (pd.Series, pd.DataFrame)):
            denom_safe = denominator.replace(0, np.nan)
        elif isinstance(denominator, np.ndarray):
            denom_safe = np.where(denominator == 0, np.nan, denominator)
        else:
            denom_safe = denominator if denominator != 0 else np.nan

        result = numerator / denom_safe

        if isinstance(result, (pd.Series, pd.DataFrame)):
            result = result.replace([np.inf, -np.inf], fill_value)
        elif isinstance(result, np.ndarray):
            result = np.where(np.isfinite(result), result, fill_value)

        return result
```

### 5.2 零波动中性值映射

对于在零波动时应返回中性值而非 NaN 的因子：

| 因子 | 当前行为 | 建议行为 |
|------|----------|----------|
| `sharpe_ratio_*` | NaN | 0.0（中性夏普比率） |
| `downside_risk` | NaN | 0.0（无下行风险） |
| `kdj` | NaN | 50.0（RSI 中性） |
| `mfi` | NaN | 50.0（资金流中性） |
| `rsi` | 100 | 50.0（修正 fillna 语义） |

### 5.3 高阶矩精度保护

对于 kurtosis/skewness，添加 std 阈值检查：

```python
def safe_rolling_stat(returns, window, stat_fn, min_std=1e-12):
    rolling_std = returns.rolling(window).std()
    result = returns.rolling(window).apply(stat_fn, raw=True)
    return result.where(rolling_std > min_std, 0.0)
```

### 5.4 填充 FutureWarning

全局替换 `pct_change()` 为 `pct_change(fill_method=None)`。

---

## 6. 与已知问题的对照

本次审计确认了 `docs/data_integrity_calculation_correctness.md` 中记录的以下问题：

- **问题 #2（RSI 零波动返回 100）**：本次测试确认了 RSI 在所有场景下通过（因 `fillna(100)` 保护），但语义错误依然存在。
- **问题 #7（strength 边界错误）**：本次未覆盖 signal 模块，但因子模块中类似的边界问题（如 `bbic` inf）已确认。

本次审计**新增**了以下之前未记录的问题：

- `atr_norm` 分母为零产生 inf
- `bbic` 极大值输入产生大规模 inf
- `sharpe_ratio_*` 零波动全部 NaN
- `downside_risk` 多数场景全部 NaN
- `kurtosis_*`/`skewness_*` 精度场景全部 NaN
- `pct_change()` FutureWarning

---

## 7. 结论

analysis_v2 因子计算模块在**正常数据**和**NaN 污染**场景下表现良好，但在以下场景存在显著数值稳定性风险：

1. **零波动场景**（停牌股、新股）是最常见的触发场景，影响 5 个因子和 5 个指标
2. **极端价格场景**（1e308）下，部分因子（`bbic`）产生大规模 inf
3. **分母为零场景**下，2 个因子（`atr_norm`、`bbic`）产生 inf 而非 NaN
4. **高阶矩计算**（kurtosis、skewness）在精度场景下完全失效

建议优先处理**高严重性**的 4 个问题（#2、#3、#4、#12），这些问题影响最常见的零波动场景且可能导致因子值完全失效。
