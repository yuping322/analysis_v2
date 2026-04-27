# 数值稳定性审计报告

**日期：** 2026-04-27 17:00
**分支：** numerical-audit-2026-04-27-1700
**审计范围：** 因子计算模块的数值稳定性、精度、除零、溢出、NaN 传播

---

## 1. 审计方法

### 1.1 测试场景

对每个选定因子，测试以下数值场景：

| 场景 | 描述 |
|------|------|
| `constant_prices` | 所有价格相同（波动率为零） |
| `zero_close` | 收盘价为 0 |
| `zero_volume` | 成交量为 0 |
| `extreme_prices` | 价格 ~1e300（接近 float64 上限） |
| `extreme_returns` | 收益率包含 1e100~1e150 极值 |
| `zero_hl_range` | 最高价 = 最低价 |
| `identical_returns` | 所有收益率完全相同 |
| `tiny_diff` | 价格差异仅在小数点后 10 位 |

### 1.2 审计目标因子

| # | 因子 | 文件 | 关注点 |
|---|------|------|--------|
| 1 | `garman_klass_vol_20` | `volatility_extended.py` | 方差可负、log(close/open) |
| 2 | `parkinson_vol_20` | `volatility_extended.py` | log(high/low)、零高低价差 |
| 3 | `atr_norm` | `volatility_extended.py` | 除以收盘价（可能为零） |
| 4 | `sharpe_ratio_*` | `risk.py` | 零标准差除法 |
| 5 | `kurtosis_*`, `skewness_*` | `risk.py` | 极值下的偏度/峰度精度 |
| 6 | `vol_ratio` | `technical.py` | 除以滚动成交量均值 |
| 7 | `boll_width` | `technical.py` | 除以布林带中轨（可能为零） |
| 8 | `intermittency` | `intraday_volatility.py` | (sum(r²))² / sum(r⁴) 溢出 |
| 9 | `cci` | `momentum.py` | 除以 MAD（可能为零） |
| 10 | `cr_20` | `momentum.py` | 除以 fall 累加和（可能为零） |
| 11 | `mass` | `momentum.py` | ema1/ema2 比率（两者皆零） |
| 12 | `breakout_strength_20` | `price_position.py` | 除以 ATR（可能为零） |
| 13 | `max_drawdown_20` | `price_position.py` | 除以 cummax（可能为零） |
| 14 | `log_return_*` | `return_derived.py` | log(0)、log(NaN) |
| 15 | `plrc_*` | `momentum.py` | polyfit 在常量输入下的行为 |
| 16 | `variance_*` | `risk.py` | 微小差异的精度 |
| 17 | `_ledoit_wolf_shrinkage` | `risk.py` | 相关矩阵全 NaN 时的 delta |
| 18 | `_ewma_cov` | `risk.py` | 零收益率下的协方差 |

---

## 2. 测试结果总览

| 因子 | 场景 | 结果 | 说明 |
|------|------|------|------|
| rolling_std (volatility) | constant_prices | PASS | 标准差返回 0，滚动窗口前为 NaN（符合预期） |
| rolling_skew | extreme_values | PASS | 无 inf 产生，有 NaN（符合预期） |
| rolling_kurtosis | extreme_values | PASS | 无 inf，max_abs=3.0，有 NaN |
| division_by_rolling_sum | zero_volume | PASS | 返回 NaN（安全） |
| pct_change | constant_prices | PASS | 首个值为 NaN，后续为 0 |
| ewm (EMA) | extreme_prices | PASS | 1e308 值未导致 NaN |
| safe_divide utility | zero_division | SKIP | 测试环境缺少 akshare 依赖 |
| garman_klass_variance | mixed_hl_range | ⚠️ 需注意 | 288/300 个体值为负，281/300 滚动均值为负 |
| sharpe_ratio | constant_prices | PASS | 零标准差时返回 NaN |
| intermittency | extreme_returns | **FAIL** | r⁴ 溢出至 inf，比率返回 inf |
| polyfit_slope (plrc) | constant_prices | PASS | slope≈5.5e-18（接近 0，非 NaN） |
| cci | constant_prices | PASS | MAD=0 时返回 NaN |
| cr20 | constant_prices | ⚠️ 需注意 | fall=0 时返回 NaN（缺少安全除法） |
| mass_factor | constant_prices | ⚠️ 需注意 | ema1=ema2=0 时返回 NaN |
| parkinson_volatility | zero_hl_range | PASS | 返回 0.0（数学正确） |
| log_return | zero_price | PASS | 返回 NaN（安全） |
| boll_width | constant_prices | PASS | replace(0, nan) 有效 |
| max_drawdown | zero_prices | PASS | 返回 NaN（安全） |
| breakout_strength_20 | zero_atr | PASS | 1e-12 保护有效 |
| ewma_covariance | zero_returns | PASS | 返回全零矩阵 |
| ledoit_wolf_shrinkage | identical_returns | **FAIL** | 相关矩阵全 NaN，delta=NaN |
| variance_annualization | tiny_diff | PASS | 1e-22 级别差异仍可检测 |

---

## 3. 发现的数值问题

### 3.1 [严重] Intermittency 因子 — 溢出导致无穷值

**文件：** `analysis_v2/factors/intraday_volatility.py` — `IntermittencyFactor`

**代码：**
```python
r2_sum = float(np.sum(returns**2))
r4_sum = float(np.sum(returns**4))

if r4_sum == 0.0:
    return pd.Series(dtype=float)

intermittency = (r2_sum**2) / r4_sum
```

**问题：**

- 当输入包含极端收益率（如 1e150）时，`returns**4` 溢出为 `inf`
- `r4_sum` 变为 `inf`，`r2_sum` 约为 1e300
- `(r2_sum**2)` 本身也溢出为 `inf`
- `inf / inf` 在浮点运算中返回 `NaN`，但在某些中间路径下也可能返回 `inf`
- 当前仅检查 `r4_sum == 0.0`，未处理 `r4_sum == inf`

**测试结果：** 输入包含 1e150 收益率时，ratio = inf

**修复建议：**
```python
if r4_sum == 0.0 or not np.isfinite(r4_sum) or not np.isfinite(r2_sum):
    return pd.Series(dtype=float)  # 或返回 NaN
```

---

### 3.2 [严重] Ledoit-Wolf Shrinkage — 恒等输入导致 NaN 传播

**文件：** `analysis_v2/factors/risk.py` — `_ledoit_wolf_shrinkage`

**代码：**
```python
X_centered = X - X.mean(axis=0)
stds = X_centered.std(axis=0, ddof=1)
stds = np.where(stds < 1e-12, 1, stds)  # ← 防御
X_std = X_centered / stds

sample_corr = np.corrcoef(X_std.T)  # ← 全 NaN 当 X_centered 全 0

target = np.eye(p)
delta = np.sum((sample_corr - target) ** 2) / p  # ← delta = NaN
```

**问题：**

- 当所有收益率完全相同时，`X_centered` 全为零
- 虽然 `stds` 被替换为 1，但 `X_std` 仍全为零
- `np.corrcoef` 对全零输入返回全 NaN 矩阵
- `delta` 计算涉及 NaN，最终结果为 NaN
- `shrinkage = phi / delta` 在 `delta = NaN` 时返回 NaN
- 该 NaN 会传播到整个 shrinkage 协方差矩阵

**测试结果：** delta = NaN（不是 0）

**修复建议：**
```python
sample_corr = np.corrcoef(X_std.T)
if not np.isfinite(sample_corr).all():
    # 退化情况：返回对角矩阵（无协方差）
    return 1.0  # 完全 shrinkage 到对角

delta = np.sum((sample_corr - target) ** 2) / p
if delta <= 0 or not np.isfinite(delta):
    return 0.0
```

---

### 3.3 [中等] Garman-Klass 方差 — 大量负值依赖 clip

**文件：** `analysis_v2/factors/volatility_extended.py` — `GarmanKlassVol20Factor`

**代码：**
```python
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = gk_mean.clip(lower=0)  # ← 关键保护
result = np.sqrt(gk_mean) * np.sqrt(252)
```

**问题：**

- GK 公式假设 `0.5 * log(H/L)² >= (2*log(2)-1) * log(C/O)²`
- 当日内高低价差极小（log_hl ≈ 0）但收盘价相对开盘价波动较大时，`gk` 为负
- 测试中 288/300（96%）个体值为负，281/300（94%）滚动均值为负
- 这意味着在多数常见场景下，GK 方差为负，完全依赖 `.clip(lower=0)` 保护
- clip 后将方差设为 0，导致波动率为 0，这可能掩盖了数据质量问题

**修复建议：**
- 当 `gk_mean < 0` 时记录警告（而非静默 clip）
- 考虑使用 Yang-Zhang 估计器替代（始终非负）
- 或在数据源层确保 OHLC 数据的一致性

---

### 3.4 [中等] CR20 因子 — 零 fall 导致除 NaN

**文件：** `analysis_v2/factors/momentum.py` — `CR20Factor`

**代码：**
```python
result = rise.rolling(window=n).sum() / fall.rolling(window=n).sum().replace(0, np.nan) * 100
```

**问题：**

- `fall` 为零时（持续上涨行情），除法返回 NaN
- 这是数学正确的行为（CR 趋向无穷），但下游消费者可能未处理 NaN
- 建议添加显式注释或文档说明

---

### 3.5 [中等] MASS 因子 — 零高低价差导致全 NaN

**文件：** `analysis_v2/factors/momentum.py` — `MASSFactor`

**代码：**
```python
ema1 = _safe_ema(df['high'] - df['low'], n1)  # = 0
ema2 = _safe_ema(ema1, n2)                     # = 0
ratio = _safe_divide(ema1, ema2)               # 0 / NaN = NaN
result = ratio.rolling(window=m).sum()         # = NaN
```

**问题：**

- 当 high == low 时，ema1 = ema2 = 0
- `_safe_divide(0, 0)` → `0 / NaN` = NaN
- 整个 MASS 值为 NaN
- `_safe_divide` 在 momentum.py 中定义为 `numerator / denominator.replace(0, np.nan)`
- 当分子分母都为零时，返回 NaN 是正确的数学行为，但应明确文档说明

---

### 3.6 [低] Bollinger Band Width — 零中轨处理

**文件：** `analysis_v2/factors/technical.py` — `BollWidthFactor`

**代码：**
```python
mid_safe = mid.replace(0, np.nan)
result = (upper - lower) / mid_safe
```

**分析：** 当价格全部为零时，布林带中轨为零，`replace(0, nan)` 有效防止除零。当价格为常量非零时，`upper == lower`，分子为零，结果为零（正确）。

---

### 3.7 [低] Breakout Strength — 微小 epsilon 保护

**文件：** `analysis_v2/factors/price_position.py` — `BreakoutStrength20Factor`

**代码：**
```python
result = (df['close'] - prev_high_20) / (atr_val + 1e-12)
```

**分析：** 使用 `+ 1e-12` 防止除零。当 ATR=0 且价格无突破时，分子为零，结果为 0（正确）。当价格有突破但 ATR=0 时，结果会非常大但有限（~1e12），不会溢出。

---

### 3.8 [信息] Parkinson 波动率 — 零高低价差

**文件：** `analysis_v2/factors/volatility_extended.py` — `ParkinsonVol20Factor`

**代码：**
```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**分析：** 当 high == low 时，`hl_ratio = 1.0`，`log(1) = 0`，波动率为 0。这是数学正确的行为（无价格波动 → 无波动率）。测试确认返回 0.0。

---

## 4. 已知问题补充（来自 data_integrity_calculation_correctness.md）

### 4.1 RSI 零波动返回 100

**文件：** `analysis_v2/indicators/indicators.py`

当 `window` 天内无波动时，`gain = 0, loss = 0` → `rs = NaN` → `fillna(100)`。零波动被错误映射为"极端超买"。

### 4.2 `.values` 静默数据错位

**文件：** `analysis_v2/factors/batch_compute.py`

批量计算中使用 `.values` 丢弃索引，假设行序一致。一旦不一致，因子值被分配到错误的股票/日期上。

---

## 5. 建议修复优先级

| 优先级 | 问题 | 文件 | 修复方案 |
|--------|------|------|----------|
| P0 | Intermittency 溢出 | `intraday_volatility.py` | 添加 `np.isfinite()` 检查 |
| P0 | Ledoit-Wolf NaN 传播 | `risk.py` | 检测退化相关矩阵，返回默认值 |
| P1 | Garman-Klass 负方差 | `volatility_extended.py` | 添加警告日志，考虑替代估计器 |
| P1 | RSI 零波动返回 100 | `indicators/indicators.py` | 返回 50（中性值） |
| P2 | CR20 零 fall | `momentum.py` | 添加文档说明 |
| P2 | MASS 零 range | `momentum.py` | 添加文档说明 |
| P3 | `.values` 数据错位 | `batch_compute.py` | 改用 `.join()` 或 `.loc` 赋值 |

---

## 6. 通用数值安全建议

### 6.1 除法安全模式

所有涉及除法的因子应统一使用安全除法模式：

```python
with np.errstate(divide='ignore', invalid='ignore'):
    result = numerator / denominator.replace(0, np.nan)
    result = result.replace([np.inf, -np.inf], np.nan)
```

### 6.2 浮点数比较

使用 `np.isclose()` 而非 `==`：

```python
# 错误
if rv == 0.0:

# 正确
if np.isclose(rv, 0.0, atol=1e-15):
```

### 6.3 NaN/Inf 传播控制

在因子计算的出口处添加验证：

```python
def _sanitize_result(result: pd.Series) -> pd.Series:
    """Replace unexpected inf values with NaN."""
    if isinstance(result, pd.Series):
        result = result.replace([np.inf, -np.inf], np.nan)
    return result
```

### 6.4 对数运算保护

```python
# 在 np.log 前确保输入为正
arg = arg.clip(lower=1e-15)  # 或使用 np.where(arg > 0, arg, np.nan)
result = np.log(arg)
```

---

## 7. 测试环境说明

- 测试脚本在 Python 3.10 环境下执行核心数值测试
- 集成测试（实际因子类调用）因 Python 版本不兼容（项目要求 3.12）未能执行
- 所有核心数值运算测试（rolling、ewm、polyfit、log、corrcoef 等）均在独立环境中验证
- 审计结果基于对因子源码的分析和核心数值运算的测试

---

## 8. 附录：完整测试数据

完整测试数据保存于同目录下的 `audit_results.json` 文件。
