# 数值稳定性与精度审计报告

**日期**: 2026-04-28 15:00
**审计类型**: 静态代码分析 + 边界条件推理
**审计范围**: 因子计算模块中的数值敏感操作

---

## 审计的因子列表

| # | 因子/函数 | 所在文件 | 风险类别 |
|---|----------|---------|---------|
| 1 | `rsi` | `indicators/indicators.py:181` | 除零、语义映射错误 |
| 2 | `kdj` | `indicators/indicators.py:203` | 除零 |
| 3 | `wr` | `indicators/indicators.py:235` | 除零、inf 传播 |
| 4 | `cci` | `indicators/indicators.py:259` | 除零 |
| 5 | `mfi` | `indicators/indicators.py:368` | 除零、NaN 传播 |
| 6 | `vwma` | `indicators/indicators.py:348` | 除零 |
| 7 | `bias` | `indicators/indicators.py:468` | 除零 |
| 8 | `roc` | `indicators/indicators.py:483` | 除零 |
| 9 | `adx` | `indicators/indicators.py:511` | 除零 |
| 10 | `SharpeRatio*` | `factors/risk.py:820-880` | 除零 |
| 11 | `safe_divide` | `core/utils.py:11` | 死代码分支、逻辑覆盖不全 |
| 12 | `compute_returns` (log) | `core/utils.py:143` | log(0)、inf |
| 13 | `ParkinsonVol` | `factors/volatility_extended.py:31` | log(<=0)、负数开方 |
| 14 | `GarmanKlassVol` | `factors/volatility_extended.py:49` | 负数开方 |

---

## 1. RSI — 零波动映射为超买（严重）

**文件**: `indicators/indicators.py:181-200`

```python
rs = gain / loss
rsi_value = 100 - (100 / (1 + rs))
rsi_value = rsi_value.fillna(100)  # ← 问题所在
```

**触发条件**: 股票在 window 天内价格完全不变（停牌、一字板）。

**问题**:
- `gain = 0`, `loss = 0` → `rs = 0/0 = NaN`
- `100 / (1 + NaN) = NaN` → `fillna(100)` 将 NaN 填充为 **100**
- RSI=100 表示"极端超买"，但零波动的含义是"无交易意愿"，两者语义完全不同

**影响**: 停牌股恢复后会被误判为极端超买，被 RSI 筛选因子错误排除。

**严重程度**: **严重** — 语义错误导致因子值完全不正确，且无警告传播。

**修复建议**:
```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    # gain=0 且 loss=0 时返回 50（中性值）
    rs = np.where(loss == 0,
                  np.where(gain == 0, 1.0, np.inf),
                  gain / loss)
    rsi_value = 100 - (100 / (1 + rs))
    return pd.Series(rsi_value, index=close.index).clip(0, 100)
```

---

## 2. KDJ — 高低相同时除零处理正确

**文件**: `indicators/indicators.py:203-232`

```python
denom = high_n - low_n
rsv = pd.Series(np.where(denom == 0, 50, (close - low_n) / denom * 100), ...)
```

**触发条件**: 股票在窗口期内 high == low（一字涨停/跌停）。

**现状**: 使用 `np.where(denom == 0, 50, ...)` 显式处理，RSV 赋值为 50（中性值）。

**评价**: 处理方式正确，但硬编码 50 的语义需要文档说明。

**严重程度**: **低** — 已正确处理。

---

## 3. WR（威廉指标）— 无除零保护（高）

**文件**: `indicators/indicators.py:235-256`

```python
high_n = high.rolling(window=window).max()
low_n = low.rolling(window=window).min()
wr_value = (high_n - close) / (high_n - low_n) * -100  # ← 无保护
```

**触发条件**: `high_n == low_n`（一字板）。

**问题**: 分母 `high_n - low_n = 0`，直接除零产生 **inf**，无任何保护。

**影响**: inf 值传播到下游因子，可能导致排序、筛选错误。

**严重程度**: **高** — 静默产生 inf。

**修复建议**:
```python
wr_value = np.where(
    high_n == low_n,
    -50,  # 中性值
    (high_n - close) / (high_n - low_n) * -100
)
return pd.Series(wr_value, index=close.index)
```

---

## 4. CCI（顺势指标）— MAD 为零时无保护（高）

**文件**: `indicators/indicators.py:259-281`

```python
md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
cci_value = (tp - ma_tp) / (0.015 * md)  # ← md=0 时除零
```

**触发条件**: 典型价格 `tp = (high+low+close)/3` 在窗口内完全不变。

**问题**: `md = 0` → 除零 → **inf**。

**影响**: inf 传播到下游。

**严重程度**: **高**。

**修复建议**:
```python
cci_value = np.where(
    md == 0,
    0,  # 无波动时 CCI 为 0
    (tp - ma_tp) / (0.015 * md)
)
```

在 `momentum.py` 中的 `_cci` 函数同样存在此问题。

---

## 5. MFI（资金流量指标）— 零波动时无处理（中）

**文件**: `indicators/indicators.py:368-395`

```python
positive_mf = mf.where(tp > tp.shift(1), 0).rolling(window=window).sum()
negative_mf = mf.where(tp < tp.shift(1), 0).rolling(window=window).sum()
mfi_value = 100 - (100 / (1 + positive_mf / negative_mf))
```

**触发条件**: 典型价格 `tp` 连续不变（无涨跌）。

**问题**: `positive_mf = 0`, `negative_mf = 0` → ratio = 0/0 = NaN → MFI = NaN。

与 RSI 不同，MFI 没有 `fillna`，NaN 会传播。但这比 RSI 的 fillna(100) 更好——NaN 至少表示了不确定性。

**严重程度**: **中** — NaN 传播是可接受的行为，但建议添加文档说明。

---

## 6. VWMA（成交量加权移动平均）— 零成交量除零（高）

**文件**: `indicators/indicators.py:348-365`

```python
pv = close * volume
return pv.rolling(window=window).sum() / volume.rolling(window=window).sum()
```

**触发条件**: 窗口期内所有 volume = 0（停牌）。

**问题**: `pv_sum = 0`, `vol_sum = 0` → 0/0 = **NaN**。

**影响**: NaN 传播。

**严重程度**: **中** — NaN 是合理的行为（无成交时无法计算 VWMA），但建议显式处理以消除歧义。

---

## 7. BIAS（乖离率）— MA 为零时除零（低）

**文件**: `indicators/indicators.py:468-480`

```python
return (close - ma_window) / ma_window * 100
```

**触发条件**: MA(close) = 0（所有价格为 0）。

**问题**: 现实中股票价格不会为 0，但如果数据源有错误（如前复权过度导致价格为负或零），会产生 inf 或 NaN。

**严重程度**: **低** — 实际场景不太可能触发，但数据错误场景下应防御。

---

## 8. ROC（变动率指标）— 历史价格为零（中）

**文件**: `indicators/indicators.py:483-494`

```python
return (close - close.shift(window)) / close.shift(window) * 100
```

**触发条件**: `close.shift(window) = 0`。

**问题**: 同 BIAS，实际价格不为 0，但前复权可能产生异常值。

**严重程度**: **中** — 前复权数据异常时可能触发。

---

## 9. ADX（平均趋向指标）— 多处分母为零（高）

**文件**: `indicators/indicators.py:511-548`

```python
plus_di = 100 * smoothed_plus_dm / smoothed_tr  # ← smoothed_tr 可能为 0
minus_di = 100 * smoothed_minus_dm / smoothed_tr  # ← 同上
dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)  # ← plus_di + minus_di 可能为 0
```

**触发条件**: 所有 high、low、close 相同 → TR = 0 → smoothed_tr = 0。

**问题**:
- `smoothed_tr = 0` → `plus_di = inf`, `minus_di = inf`
- `plus_di + minus_di = inf + inf = inf` → `dx = NaN` (inf/inf)
- `adx_val = ma(NaN, window)` → NaN

**影响**: 一字板股票的 ADX 值为 NaN，所有相关因子失效。

**严重程度**: **高** — 静默产生 NaN，且链路中无保护。

**修复建议**:
```python
plus_di = np.where(
    smoothed_tr == 0,
    0,
    100 * smoothed_plus_dm / smoothed_tr
)
minus_di = np.where(
    smoothed_tr == 0,
    0,
    100 * smoothed_minus_dm / smoothed_tr
)
dx = np.where(
    (plus_di + minus_di) == 0,
    0,
    100 * abs(plus_di - minus_di) / (plus_di + minus_di)
)
```

---

## 10. Sharpe Ratio — 零标准差处理（中）

**文件**: `factors/risk.py:820-880`

```python
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

**现状**: 使用 `.replace(0, np.nan)` 将 0 替换为 NaN，避免除零产生 inf。

**评价**: 处理正确，NaN 比 inf 更安全。但在夏普比率场景中，零标准差意味着无波动，返回 NaN 比返回 0 更合理（因为分子 `ann_mean - rf` 在无波动时通常接近 `-rf`，除以 0 会放大为 -inf）。

**严重程度**: **低** — 已正确处理。

---

## 11. safe_divide — 死代码分支与逻辑问题（中）

**文件**: `core/utils.py:11-41`

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):  # ← 永远不执行
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result
```

**问题**:
1. 第三个分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 是**死代码**——永远不会执行：
   - 如果 `b` 是 ndarray，第二个分支已捕获
   - 如果 `a` 是 Series 且 `b` 不是 ndarray，第二分支不满足进入第三分支——但此时 `b` 是标量，`a / b` 在 pandas 中本身就安全
2. **遗漏场景**: `a` 是标量且 `b` 是 Series 时，落入 `else` 分支，`a / b` 是标量除以 Series，在 `np.errstate` 中安全，但 `b != 0` 检查在 else 分支中是 Series 比较，会产生布尔数组，不是标量判断

**严重程度**: **中** — 死代码增加维护负担，else 分支在标量/Series 混合场景下可能行为不可预期。

---

## 12. compute_returns (log) — log(0) 和 log(负数)（高）

**文件**: `core/utils.py:143-160`

```python
if method == "log":
    return np.log(prices / prices.shift(1))
```

**触发条件**:
- `prices.shift(1) = 0` → `prices / 0 = inf` → `log(inf) = inf`
- 价格为负 → `prices / prices.shift(1) < 0` → `log(负数) = NaN`

**问题**: 前复权数据异常或数据源错误可能导致价格为 0 或负数，此时 log 返回 inf 或 NaN。

**影响**: inf 和 NaN 无声传播到所有依赖 `compute_returns` 的因子。

**严重程度**: **高** — 数据异常时产生不可预期结果。

**修复建议**:
```python
def compute_returns(prices: pd.Series, method: str = "simple") -> pd.Series:
    if method == "log":
        ratio = prices / prices.shift(1)
        # 将 <= 0 的比率替换为 NaN
        ratio = ratio.where(ratio > 0, np.nan)
        return np.log(ratio)
    else:
        return prices.pct_change()
```

---

## 13. Parkinson 波动率 — log 和负数开方（高）

**文件**: `factors/volatility_extended.py:31-46`

```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**触发条件**:
- `low = 0` → `hl_ratio = inf` → `log(inf) = inf` → `inf**2 = inf`
- `high < low`（数据错误）→ `hl_ratio < 1` → `log(小数) < 0` → 平方后为正，没问题
- 但如果 `high == low` → `hl_ratio = 1` → `log(1) = 0` → 波动率为 0（正确）

**更严重的问题**: `replace(0, np.nan)` 只替换了 `hl_ratio` 中的 0，但 `df['low']` 本身可能为 0，此时 `high / low` 已经产生 inf，`replace(0, np.nan)` 无法捕获。

**严重程度**: **高** — `low = 0` 时产生 inf 波动率。

---

## 14. Garman-Klass 波动率 — 负数开方（高）

**文件**: `factors/volatility_extended.py:49-70`

```python
hl_ratio = df['high'] / df['low']
co_ratio = df['close'] / df['open']
hl_ratio = hl_ratio.replace(0, np.nan)
co_ratio = co_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = gk_mean.clip(lower=0)  # ← 关键保护
result = np.sqrt(gk_mean) * np.sqrt(252)
```

**触发条件**: `0.5 * log_hl - (2*log(2)-1) * log_co < 0`。

**问题**: GK 估计量理论上是半正定的，但实际计算中（特别是高低价和开盘收盘价变化方向不一致时），`gk` 可能为负。`clip(lower=0)` 是必要的保护，已正确实现。

但同 Parkinson，`low = 0` 或 `open = 0` 时 `log(inf) = inf`，`clip(lower=0)` 无法消除 inf。

**严重程度**: **高** — 价格为 0 时产生 inf 波动率。

---

## 汇总

| # | 问题 | 严重程度 | 类型 | 因子 |
|---|------|---------|------|------|
| 1 | RSI 零波动映射为超买(100) | **严重** | 语义错误 | RSI |
| 2 | WR 一字板时除零产生 inf | **高** | 除零 | WR |
| 3 | CCI MAD=0 时除零产生 inf | **高** | 除零 | CCI |
| 4 | ADX 多处分母为零产生 inf/NaN | **高** | 除零 | ADX |
| 5 | compute_returns log(0) 产生 inf | **高** | 除零/log域 | compute_returns |
| 6 | Parkinson Vol low=0 时 log(inf) | **高** | 除零/log域 | ParkinsonVol20 |
| 7 | Garman-Klass Vol open=0/low=0 | **高** | 除零/log域 | GarmanKlassVol20 |
| 8 | safe_divide 死代码分支 | **中** | 死代码 | safe_divide |
| 9 | MFI 零波动产生 NaN（可接受） | **中** | NaN 传播 | MFI |
| 10 | VWMA 零成交量产生 NaN | **中** | 除零 | VWMA |
| 11 | ROC 历史价格为零 | **中** | 除零 | ROC |
| 12 | BIAS MA 为零 | **低** | 除零 | BIAS |
| 13 | Sharpe Ratio 零 std | **低** | 已处理 | SharpeRatio* |
| 14 | KDJ 高低相等 | **低** | 已处理 | KDJ |

---

## 建议的修复优先级

### P0 — 立即修复

**RSI 零波动映射**: 修改 `indicators/indicators.py:198` 的 `fillna(100)` 为零波动时返回 50（中性值）。这是最严重的语义错误。

### P1 — 本轮迭代修复

**WR、CCI、ADX 除零保护**: 这三个因子在一字板场景下静默产生 inf/NaN，应添加显式的除零保护。建议统一使用 `np.where(denom == 0, neutral_value, expr)` 模式。

**compute_returns log 保护**: 将 `prices / prices.shift(1)` 中 <= 0 的比率替换为 NaN，避免 log(inf) 和 log(负数)。

**Parkinson/Garman-Klass 价格为零**: 在计算 `high / low` 和 `close / open` 前，将 low=0 和 open=0 替换为 NaN。

### P2 — 后续迭代修复

**safe_divide 重构**: 删除死代码分支，简化为 Series、ndarray、标量三种情况。添加标量/Series 混合场景的处理。

**VWMA、MFI NaN 传播**: 添加文档说明 NaN 行为的预期。

---

## 通用修复模式建议

为所有因子计算引入统一的数值保护模式：

```python
def _safe_ratio(numerator, denominator, neutral=np.nan):
    """统一的安全比值模式。"""
    result = np.where(
        denominator == 0,
        neutral,
        numerator / denominator
    )
    result = np.where(np.isinf(result), neutral, result)
    return result
```

或者在关键计算函数中统一添加 `np.errstate` 上下文：

```python
with np.errstate(divide='ignore', invalid='ignore', over='warn'):
    # 计算
    result = ...
    result = result.replace([np.inf, -np.inf], np.nan)
```

同时建议在因子预处理管线（`preprocess.py`）的入口处统一处理 inf：
```python
series = series.replace([np.inf, -np.inf], np.nan)
```
