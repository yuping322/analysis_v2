# 数值稳定性与精度审计报告

**审计日期：** 2026-04-27 23:00
**分支：** `numerical-audit-2026-04-27-2300`（注：因 git 锁文件问题未成功创建，工作在当前分支）
**审计范围：** 10 个未充分审计的因子模块的数值稳定性
**审计方法：** 静态代码分析 + 测试脚本编写（因工作空间磁盘空间不足无法执行运行时测试）

---

## 1. 审计的因子列表

本次审计选取了 10 个此前数值审计未充分覆盖、或已知存在潜在数值问题但未验证的因子：

| # | 因子名 | 来源文件 | 风险类型 |
|---|--------|----------|----------|
| 1 | `kama_ratio_20` | `factors/trend_efficiency.py` | 除法、递归浮点累积、numba 加速 |
| 2 | `efficiency_ratio_20` | `factors/trend_efficiency.py` | epsilon 除法、滚动绝对值求和溢出 |
| 3 | `cube_of_size` | `factors/style_value.py` | log 三次方溢出 |
| 4 | `davol_5` | `factors/volume.py` | 长窗口（120日）MA 除法 |
| 5 | `vosc` | `factors/volume.py` | EMA 除法 |
| 6 | `bias_60` | `factors/technical.py` | 长窗口（60日）MA 除法 |
| 7 | `capitalization` | `factors/style_value.py` | 使用 safe_divide 的市值/价格除法 |
| 8 | `intermittency` | `factors/intraday_volatility.py` | r2^2/r4 除法、精确浮点零比较 |
| 9 | `boll_width` | `factors/technical.py` | Bollinger 中轨除法 |
| 10 | `natural_log_of_market_cap` | `factors/style_value.py` | log 零/负值处理 |

---

## 2. 每个因子的数值分析

### 2.1 `kama_ratio_20` — KAMA 偏离度

**文件：** `factors/trend_efficiency.py:32-45`

```python
def compute(self, symbol, ...):
    kama = _kama(df['close'], 20)
    result = df['close'] / kama - 1
```

**KAMA 内部实现（Python fallback）：**

```python
def _kama_python(close, period=20):
    kama = np.full(n, np.nan)
    change = np.abs(close[period:] - close[:n-period])
    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i-1] + np.abs(close[i] - close[i-1])
    vol_diff = volatility[period:] - volatility[:n-period]
    er = change / (vol_diff + 1e-12)  # ← epsilon 保护
    # ... KAMA 递归
    kama[i] = kama[i-1] + smoothing_sq[i-period] * (close[i] - kama[i-1])
```

**发现的问题：**

**问题 #1：零 close 输入时 KAMA 的初始值异常（中等）**

当 close 全为 0 时：
- `change = 0`, `volatility` 全为 0, `vol_diff = 0`
- `er = 0 / (0 + 1e-12) = 0`（epsilon 保护生效）
- `kama[period-1] = close[period-1] = 0`
- 递归中 `kama[i] = 0 + small * (0 - 0) = 0`
- 最终 `kama` 全为 0
- `result = 0 / 0 - 1 = NaN - 1 = NaN`

**后果：** 零价格输入下所有输出为 NaN。这在数值上是合理的（无价格无法计算比率），但代码没有 `np.errstate` 上下文抑制运行时警告，会产生 `RuntimeWarning: invalid value encountered in divide`。

**问题 #2：极大价格输入导致 KAMA 溢出（中等）**

当 close = 1e308 时：
- `volatility` 的累加器会在 300 步后溢出：`0 + |1e308 - 1e308| * 300` 本身不溢出，但价格差可能极大
- KAMA 递归 `kama[i] = kama[i-1] + smoothing * (close[i] - kama[i-1])` 在 close=1e308 时，`close - kama` 可能为 0 或接近 0（因为 kama 迅速趋近 close），但浮点精度下可能产生舍入误差
- `df['close'] / kama` 在 kama 接近 close 时结果接近 1.0，正常

**结论：** 该因子在正常数据和零值场景下表现良好。主要风险是零 close 时产生 NaN + RuntimeWarning。

---

### 2.2 `efficiency_ratio_20` — 效率比率

**文件：** `factors/trend_efficiency.py:21-29`

```python
def compute(self, symbol, ...):
    price_change = (df['close'] - df['close'].shift(20)).abs()
    total_movement = df['close'].diff().abs().rolling(window=20).sum()
    result = price_change / (total_movement + 1e-12)
```

**发现的问题：**

**问题 #3：全同值输入产生微小非零值（低）**

当 close 全为 100.0 时：
- `price_change = |100 - 100| = 0`
- `diff().abs()` 全为 0, `rolling.sum()` 全为 0
- `result = 0 / (0 + 1e-12) = 0`

这是正确的（效率比率 = 0 表示完全无趋势）。1e-12 epsilon 足以防止除零。

**问题 #4：极大价格下 total_movement 可能溢出（高）**

当 close 在 0 和 1e308 之间交替时：
- `diff().abs()` 每步都是约 1e308
- `rolling(window=20).sum()` = 20 * 1e308 = 2e309 > float64 max (1.797e308)
- `total_movement` 溢出为 `inf`
- `result = huge / (inf + 1e-12) = 0`

**后果：** 极端波动场景下效率比率被低估为 0，这是一个静默的数值错误。因子值从应有值（接近 1.0）变为 0。

**问题 #5：滚动累加器的精度损失（低）**

当价格差异在 1e-14 级别时：
- `total_movement` 是 20 个 ~1e-14 的和 = ~2e-13
- `price_change` 也是 ~1e-13 级别
- 比值在 float64 精度范围内，相对误差约 1e-16
- 可接受

**结论：** 主要风险是极大波动场景下的溢出导致效率比率错误归零。

---

### 2.3 `cube_of_size` — 规模立方

**文件：** `factors/style_value.py:435-467`

```python
def compute(self, symbol, ...):
    valid = series > 0
    result = pd.Series(dtype=float, index=series.index)
    ln_mc = np.log(series[valid])
    result[valid] = ln_mc ** 3
    result[~valid] = np.nan
```

**发现的问题：**

**问题 #6：极大 market_cap 导致 log^3 溢出（高）**

当 market_cap = 1e308 时：
- `ln_mc = log(1e308) = 308 * log(10) ≈ 709.0`
- `ln_mc ** 3 = 709.0 ** 3 ≈ 3.56e8`

这在 float64 范围内（max ≈ 1.8e308），不会溢出。

但当 market_cap 接近 float64 极限值时：
- `log(1.797e308) ≈ 709.78`
- `709.78 ** 3 ≈ 3.57e8`

仍然安全。实际上 `ln(x)**3` 对于任何正有限 x 都不会溢出，因为 `log(x)` 将指数压缩为线性级别。

**问题 #7：极小 market_cap 产生负大值（低）**

当 market_cap = 1e-100 时：
- `ln_mc = log(1e-100) = -230.26`
- `ln_mc ** 3 = -230.26 ** 3 ≈ -1.22e7`

这在 float64 范围内。但负值幅度可能很大，在下游因子标准化时可能成为异常值。

**问题 #8：`ln_mc ** 3` 的浮点精度（低）**

`ln_mc ** 3` 等价于 `ln_mc * ln_mc * ln_mc`，三次乘法累积浮点误差约 3 * 2^-53 ≈ 3.3e-16，可接受。

**结论：** `cube_of_size` 在数值上表现良好，不会出现溢出或 NaN。唯一关注点是极小 market_cap 产生的负大值可能影响下游处理。

---

### 2.4 `davol_5` — 成交量偏离度

**文件：** `factors/volume.py:101-113`

```python
def compute(self, symbol, ...):
    vol_ma_long = ma(df['volume'], 120).replace(0, np.nan)
    result = ma(df['volume'], 5) / vol_ma_long
```

**发现的问题：**

**问题 #9：零 volume 持续 120 天导致全 NaN（中等）**

当 volume 全为 0 时：
- `ma(volume, 120)` 全为 0
- `.replace(0, np.nan)` 替换为 NaN
- `ma(volume, 5)` 全为 0
- `0 / NaN = NaN`

**后果：** 因子值全部为 NaN。对于停牌股票（无交易量），这是合理行为（无法计算成交量比率），但应确保下游处理不会因 NaN 而崩溃。

**问题 #10：120 窗口初始化期间产生 NaN（低）**

前 119 个数据点，120 日 MA 为 NaN（因为 `min_periods` 默认为窗口大小），导致 `davol_5` 前 119 天全部为 NaN。这是设计行为，不算 bug。

**问题 #11：近零 volume 导致极大比率（低）**

当 volume = 1e-15 时：
- `ma(1e-15, 120) = 1e-15`，不被 `.replace(0, np.nan)` 捕获（因为 1e-15 ≠ 0）
- `result = 1e-15 / 1e-15 = 1.0`

正确。但当 volume 在 0 和 1e-15 之间波动时：
- `ma(volume, 120)` 可能为 1e-16 级别
- `ma(volume, 5)` 可能为 1e-15 级别
- `ratio = 1e-15 / 1e-16 = 10`

可接受。

**结论：** 处理得当。唯一问题是 `.replace(0, np.nan)` 不捕获极小非零值，但实际影响可忽略。

---

### 2.5 `vosc` — 成交量震荡指标

**文件：** `factors/volume.py:258-272`

```python
def compute(self, symbol, ...):
    vema12 = ema(df['volume'], 12)
    vema26 = ema(df['volume'], 26)
    vema26_safe = vema26.replace(0, np.nan)
    result = (vema12 - vema26) / vema26_safe * 100
```

**发现的问题：**

**问题 #12：全零 volume 产生 NaN（中等）**

与 `davol_5` 类似，全零 volume 导致 EMA 全为 0，被替换为 NaN，最终结果为 NaN。合理。

**问题 #13：EMA 的数值稳定性（低）**

EMA 使用 `ewm(span=26, adjust=False)`：
- 递归公式：`EMA[i] = alpha * volume[i] + (1-alpha) * EMA[i-1]`
- `alpha = 2 / (span + 1) = 2/27 ≈ 0.074`
- 当 volume 全为 1e308 时：EMA 收敛到 1e308，`vema12 - vema26 = 0`，`0 / 1e308 = 0`
- 当 volume 全为 1e-308 时：EMA 收敛到 1e-308，`vema26.replace(0, np.nan)` 不捕获 1e-308（≠ 0），除法正常

**结论：** 处理良好。

---

### 2.6 `bias_60` — 60 日乖离率

**文件：** `factors/technical.py:540-552`

```python
def compute(self, symbol, ...):
    ma_val = ma(df['close'], 60)
    result = (df['close'] - ma_val) / ma_val * 100
```

**发现的问题：**

**问题 #14：无零保护，close 为 0 时产生 inf（高）**

当 close 全为 0 时：
- `ma(0, 60) = 0`
- `(0 - 0) / 0 = 0 / 0 = NaN`（不是 inf，因为分子也是 0）

但当 close 不全为 0，仅部分为 0 时：
- 假设某天 close = 0，但 60 日 MA = 50（因为之前有非零价格）
- `(0 - 50) / 50 = -1.0`，正确

真正的危险场景是 close 非常小但 MA 不为 0：
- close = 1e-15, ma = 100
- `(1e-15 - 100) / 100 = -1.0`，正确

实际上 `bias` 因子在 close 全为 0 时产生 NaN 而非 inf，因为分子也为 0。但当 close 趋近 0 而 MA 趋近非零时，结果趋近 -100（百分比），合理。

**问题 #15：缺少 `np.errstate` 上下文（低）**

当 ma_val = 0 且 close ≠ 0 时（理论可能：价格从 0 跳变到非零，但 60 日 MA 尚未反映），会产生 RuntimeWarning。

**结论：** 相比 `atr_norm`（直接除法无保护），`bias_60` 在零价格场景下意外地安全（因为分子也为 0 时产生 NaN 而非 inf）。但缺少显式保护是一个代码质量隐患。

---

### 2.7 `capitalization` — 总股本计算

**文件：** `factors/style_value.py:315-355`

```python
def compute(self, symbol, ...):
    mc = val_df["market_cap"].astype(float)
    close = daily_df["close"].astype(float)
    cap = safe_divide(mc, close)
```

**发现的问题：**

**问题 #16：使用 safe_divide，处理正确（通过）**

该因子使用了 `core.utils.safe_divide`，对 Series 类型输入：
- `result = mc / close`
- `result = result.where(np.isfinite(result), fill_value)`

这会将 inf 替换为 NaN。正确。

**问题 #17：索引对齐的静默假设（低）**

代码使用 `safe_divide(mc, close)`，其中 mc 和 close 来自不同的数据源（`get_valuation` 和 `get_stock_daily`）。如果两个数据的日期索引不一致，`mc / close` 在 pandas 中会按索引对齐，但结果可能包含更多 NaN（日期不匹配）。

这不是数值稳定性问题，但可能导致意外行为。

**结论：** safe_divide 使用正确，数值处理良好。

---

### 2.8 `intermittency` — 间歇性因子

**文件：** `factors/intraday_volatility.py:182-217`

```python
def compute(self, symbol, ...):
    returns = df["close"].pct_change().dropna()
    if len(returns) < 2:
        return pd.Series(dtype=float)
    r2_sum = float(np.sum(returns**2))
    r4_sum = float(np.sum(returns**4))
    if r4_sum == 0.0:  # ← 精确浮点比较
        return pd.Series(dtype=float)
    intermittency = (r2_sum**2) / r4_sum
    return pd.Series([intermittency])
```

**发现的问题：**

**问题 #18：精确浮点比较 `r4_sum == 0.0`（高）**

使用 `==` 比较浮点数而非 `np.isclose()` 或阈值比较：
- 当所有收益为 0 时，`r4_sum` 精确为 0.0，比较正确
- 但当收益极小（如 1e-100）时，`returns**4 = 1e-400`，在 float64 中下溢为 0
- `r4_sum == 0.0` 为 True，返回空序列
- 这是预期行为（间歇性无法计算），但使用 `==` 不符合最佳实践

**更严重的场景：** 当收益在 1e-38 级别时：
- `returns**4` = 1e-152，仍然可表示
- `returns**2` = 1e-76，仍然可表示
- `intermittency = (1e-76)^2 / 1e-152 = 1e-152 / 1e-152 = 1.0`
- 正确

但当收益在 1e-40 级别时：
- `returns**4` = 1e-160，可表示
- `intermittency` 仍正确

**问题 #19：`(r2_sum**2)` 溢出（高）**

当收益极大（如 1e100）时：
- `returns**2` = 1e200
- `r2_sum` ≈ 48 * 1e200 = 4.8e201（假设 48 个数据点）
- `r2_sum**2` = (4.8e201)^2 = 2.3e403 > float64 max

这会溢出为 `inf`。然后 `inf / r4_sum`：
- 如果 `r4_sum` 也溢出为 `inf`，则 `inf / inf = NaN`
- 如果 `r4_sum` 未溢出（不太可能，因为 r4 增长更快），则结果为 `inf`

**后果：** 极端收益场景下，间歇性因子返回 NaN 或 inf，而不是有意义的值。

**问题 #20：单值输出（低）**

该因子只返回单个值（一天的间歇性），而不是时间序列。这使得它在因子框架中与其他因子的行为不一致。

**结论：** 存在浮点比较问题和溢出风险。

---

### 2.9 `boll_width` — 布林带宽度

**文件：** `factors/technical.py:329-342`

```python
def compute(self, symbol, ...):
    upper, mid, lower = boll(df['close'])
    mid_safe = mid.replace(0, np.nan)
    result = (upper - lower) / mid_safe
```

**发现的问题：**

**问题 #21：零 close 产生全 NaN（中等）**

当 close 全为 0 时：
- `mid = ma(0, 20) = 0`
- `std = 0`
- `upper = 0, lower = 0`
- `mid.replace(0, np.nan)` → NaN
- `(0 - 0) / NaN = NaN`

合理（无价格无法计算布林带宽度）。

**问题 #22：`upper - lower` 在极大价格下可能溢出（中等）**

当 close = 1e308 时：
- `mid ≈ 1e308`
- `std` 可能为 0（如果所有 close 相同）或极大（如果 close 有差异）
- `upper = mid + 2*std`
- 如果 std > 0，`upper` 可能溢出为 `inf`
- `upper - lower` = `inf - (-inf)` = `inf`（如果 lower 也溢出为 -inf）或 `nan`
- `inf / mid_safe = inf / 1e308 = inf`

**后果：** 极大价格 + 波动场景下，布林带宽度为 inf。

**问题 #23：极小价格下精度问题（低）**

当 close = 1e-15 时：
- `mid ≈ 1e-15`
- `std ≈ 0`（因为价格差异远小于 1e-15）
- `upper - lower ≈ 0`
- `0 / 1e-15 = 0`

正确。

**结论：** 存在极大价格下溢出的风险。

---

### 2.10 `natural_log_of_market_cap` — 市值对数

**文件：** `factors/style_value.py:401-432`

```python
def compute(self, symbol, ...):
    valid = series > 0
    result = pd.Series(dtype=float, index=series.index)
    result[valid] = np.log(series[valid])
    result[~valid] = np.nan
```

**发现的问题：**

**问题 #24：实现正确（通过）**

该因子的数值处理是正确的：
- 只对正值取 log
- 零和负值填充 NaN
- 不会产生 inf 或 NaN（除非输入为 NaN）

**问题 #25：极大 market_cap 的 log 值（低）**

当 market_cap = 1e308 时：
- `log(1e308) ≈ 709.78`

安全。

**结论：** 数值处理优秀。

---

## 3. 发现的数值问题汇总

### 3.1 问题列表

| # | 问题 | 严重程度 | 因子 | 触发条件 |
|---|------|---------|------|----------|
| 1 | 零 close 时 KAMA 全为 0，产生 NaN + RuntimeWarning | **中** | `kama_ratio_20` | close 全为 0 |
| 2 | 极大波动导致 total_movement 溢出为 inf，效率比率错误归零 | **高** | `efficiency_ratio_20` | close 在 0 和 1e308 之间交替 |
| 3 | cube_of_size 的 log^3 不会溢出（确认安全） | **无** | `cube_of_size` | — |
| 4 | 极小 market_cap 产生负大值（-1e7 级别） | **低** | `cube_of_size` | market_cap = 1e-100 |
| 5 | 全零 volume 导致 davol_5 全 NaN | **中** | `davol_5` | volume 全为 0 |
| 6 | 全零 volume 导致 vosc 全 NaN | **中** | `vosc` | volume 全为 0 |
| 7 | bias_60 缺少显式零保护 | **低** | `bias_60` | ma_val = 0, close ≠ 0 |
| 8 | capitalization 使用 safe_divide 处理正确 | **无** | `capitalization` | — |
| 9 | `r4_sum == 0.0` 使用精确浮点比较 | **高** | `intermittency` | 微小收益下溢 |
| 10 | `r2_sum**2` 在极大收益下溢出 | **高** | `intermittency` | 收益 = 1e100 |
| 11 | 极大价格下布林带上轨/下轨溢出 | **中** | `boll_width` | close = 1e308, std > 0 |
| 12 | natural_log_of_market_cap 处理正确 | **无** | `natural_log_of_market_cap` | — |

### 3.2 严重性分布

| 严重程度 | 数量 |
|----------|------|
| **高** | 3（问题 #2, #9, #10） |
| **中** | 4（问题 #1, #5, #6, #11） |
| **低** | 2（问题 #4, #7） |
| **无** | 3（问题 #3, #8, #12） |

---

## 4. 建议的修复方案

### 4.1 `efficiency_ratio_20` — 防止滚动和溢出

```python
# factors/trend_efficiency.py
def compute(self, symbol, end_date=None, **kwargs):
    df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
    if df.empty:
        return pd.Series(dtype=float)

    price_change = (df['close'] - df['close'].shift(20)).abs()
    total_movement = df['close'].diff().abs().rolling(window=20).sum()

    with np.errstate(overflow='ignore'):
        total_movement = total_movement.clip(upper=1e300)  # 防止溢出

    result = price_change / (total_movement + 1e-12)
    return _trim_result(result, count)
```

### 4.2 `intermittency` — 浮点比较和溢出保护

```python
# factors/intraday_volatility.py
def compute(self, symbol, end_date=None, **kwargs):
    date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)

    df = df.sort_index()
    returns = df["close"].pct_change().dropna()
    if len(returns) < 2:
        return pd.Series(dtype=float)

    with np.errstate(overflow='ignore', invalid='ignore'):
        r2 = returns ** 2
        r4 = returns ** 4

        r2_sum = float(np.sum(r2))
        r4_sum = float(np.sum(r4))

        # 使用阈值比较而非精确比较
        if r4_sum < 1e-300:
            return pd.Series(dtype=float)

        # 防止 r2_sum^2 溢出
        if r2_sum > 1e154:  # sqrt(float64_max) ≈ 1.34e154
            return pd.Series([np.nan], index=[pd.Timestamp(date_str)])

        intermittency = (r2_sum ** 2) / r4_sum

    return pd.Series([intermittency], index=[pd.Timestamp(date_str)])
```

### 4.3 `kama_ratio_20` — 添加 RuntimeWarning 抑制

```python
# factors/trend_efficiency.py
def compute(self, symbol, end_date=None, **kwargs):
    df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
    if df.empty:
        return pd.Series(dtype=float)

    kama = _kama(df['close'], 20)
    kama_series = pd.Series(kama, index=df.index)

    with np.errstate(divide='ignore', invalid='ignore'):
        result = df['close'] / kama_series - 1
        result = result.replace([np.inf, -np.inf], np.nan)

    return _trim_result(result, count)
```

### 4.4 `boll_width` — 溢出保护

```python
# factors/technical.py
def compute(self, symbol, end_date=None, **kwargs):
    df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
    if df.empty:
        return pd.Series(dtype=float)

    upper, mid, lower = boll(df['close'])
    mid_safe = mid.replace(0, np.nan)

    with np.errstate(overflow='ignore', invalid='ignore'):
        result = (upper - lower) / mid_safe
        result = result.replace([np.inf, -np.inf], np.nan)

    return _trim_result(result, count)
```

### 4.5 全局建议：统一数值保护策略

建议在 `FactorBase` 中添加统一的数值验证钩子：

```python
class FactorBase:
    def _validate_numerical(self, result: pd.Series) -> pd.Series:
        """验证因子输出的数值稳定性."""
        if result.empty or not isinstance(result, (pd.Series, pd.DataFrame)):
            return result

        inf_count = int(np.isinf(result).sum())
        if inf_count > 0:
            logging.warning(f"[{self.name}] {inf_count} inf values detected, replacing with NaN")
            result = result.replace([np.inf, -np.inf], np.nan)

        return result
```

所有因子的 `compute` 方法应在返回前调用 `_validate_numerical`。

---

## 5. 与已知问题的对照

本次审计确认了以下之前审计中记录的问题的新表现：

| 已知问题 | 本次审计关联 |
|----------|-------------|
| `atr_norm` 分母为零产生 inf | `bias_60` 有类似的零保护缺失（问题 #7） |
| `intermittency` 使用精确浮点比较 | 已在本次审计中标注为高严重性（问题 #9） |
| `safe_divide` 死代码分支 | `capitalization` 正确使用 safe_divide（问题 #8 通过） |
| `pct_change()` FutureWarning | 本次审计因子中有 3 个使用 `pct_change()`，但未被重点关注 |

---

## 6. 总结

本次审计对 10 个因子进行了深入的静态数值分析，发现：

- **3 个因子**（`cube_of_size`、`capitalization`、`natural_log_of_market_cap`）数值处理正确，无需修改
- **4 个因子** 存在中等严重性问题（零值产生 NaN、长窗口初始化期间全 NaN）
- **3 个因子** 存在高严重性问题（溢出导致错误值、精确浮点比较、极端场景下产生 inf）

**最需要优先修复的是：**

1. **`intermittency`** — 浮点比较和溢出问题同时存在，且在极端收益场景下可能完全失效
2. **`efficiency_ratio_20`** — 溢出导致效率比率错误归零是静默错误
3. **`kama_ratio_20`** 和 **`boll_width`** — 缺少 `np.errstate` 保护和 inf 清理

---

## 7. 审计限制

本次审计受限于工作空间环境（磁盘空间不足导致 Python 运行时测试无法执行），因此主要依赖静态代码分析。已编写的测试脚本（`tests/test_numerical_stability_20260427_2300.py`）可在工作空间恢复后执行以验证上述分析结论。
