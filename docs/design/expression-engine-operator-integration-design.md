# 表达式引擎算子集成设计方案
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 将 QuantGPT 表达式引擎的 60+ 算子集成到 analysis_v2 的 `factors/expression/` 模块。

---

## 一、背景

QuantGPT 的表达式引擎算子更丰富（60+ 算子，含 `group_rank`、`decay_linear`、`ts_regression` 等高级算子），直接集成可显著提升 analysis_v2 的因子表达能力。

### 1.1 两个引擎的架构差异

| 维度 | analysis_v2 | QuantGPT |
|------|------------|----------|
| 求值上下文 | 单票 DataFrame (`ExpressionFactor.compute(symbol)`) | 面板 DataFrame (所有股票 + `trade_date` + `stock_code`) |
| 时序算子 | 天然 per-stock（单票滚动无需 groupby） | 自动 groupby `stock_code` |
| 截面算子 | 仅 `evaluate_panel_expression` 支持 | 自动 groupby `trade_date` |
| 安全层 | 黑名单 + 白名单双模式 | 算子白名单（wq/local 双模） |
| 解析器 | MyLanguage lexer→parser + Python AST | 自定义递归下降解析器 |

**核心结论**：时序算子直接加函数即可（单票模式天然隔离了股票维度）；截面算子需在 `evaluate_panel_expression` 层面特殊处理。

---

## 二、波及文件与改动范围

| 文件 | 改动量 | 内容 |
|------|:---:|------|
| `factors/expression/functions.py` | +180 行 | 新增 ~25 个函数 + 注册 |
| `factors/expression/evaluator.py` | +60 行 | `build_context` 注入特殊变量；panel `safe_dict` 扩展 |
| `factors/expression/lexer.py` | +14 行 | `FUNCTIONS` set 扩展 |
| `factors/expression/__init__.py` | 0 | 无需改（`EXPRESSION_FUNCS` / `FUNCTIONS` 从子模块 import） |
| `factors/expression/parser.py` | 0 | 无需改（算子为函数名，非特殊语法） |
| `tests/formula/test_expression_functions.py` | +100 行 | 新增算子测试 |

**不改动的文件**：

- `factors/base.py` — `ExpressionFactor` 逻辑不变
- `factors/compound.py` — 复合表达式解析不变
- `factors/expression/compiler.py` — 编译器不变
- `factors/expression/compute.py` — 计算管道不变
- `core/expr_eval.py` / `core/transform.py` — 挖掘引擎独立体系，暂不耦合

---

## 三、集成策略

```
┌─────────────────────────────────────────────────────────┐
│  单票模式 (evaluate_expression / ExpressionFactor)        │
│  → 时序算子：直接可用 (Series 级滚动)                      │
│  → 元素算子：直接可用 (Series 级变换)                      │
│  → 截面算子：降级为 Series 内排名（等同 ts_rank 语义）     │
│  → 特殊变量 (vwap/returns/cap)：注入到 build_context     │
├─────────────────────────────────────────────────────────┤
│  Panel 模式 (evaluate_panel_expression / 回测)             │
│  → 时序算子：逐股票拆解，语义正确                          │
│  → 截面算子：真正 cross-sectional (axis=0)                │
│  → 有状态算子 (trade_when)：暂不在白名单提供              │
└─────────────────────────────────────────────────────────┘
```

---

## 四、逐算子详细设计

### 4.1 元素级单参数算子（+5 个）

纯 `pd.Series → pd.Series`，添加到 `functions.py`：

```python
def sign(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.sign(series)

def exp(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.exp(series.clip(upper=500))

def tanh(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.tanh(series)

def sigmoid(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return 1.0 / (1.0 + np.exp(-series.clip(-500, 500)))

def scale(series: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]"""
    series = _ensure_series(series)
    s_min, s_max = series.min(), series.max()
    return (series - s_min) / (s_max - s_min + 1e-10)
```

### 4.2 单参数时序算子（+8 个）

核心模式：`(pd.Series, int window) → pd.Series`，利用已有 `_to_scalar` / `rolling`：

```python
def ts_shift(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.shift(window)

def ts_delta(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series - series.shift(window)

def decay_linear(series: pd.Series, window: int) -> pd.Series:
    """Linear decay weighted average: weights = [1, 2, ..., N]"""
    window = int(_to_scalar(window))
    def _decay(x):
        n = len(x)
        if n == 0:
            return np.nan
        w = np.arange(1, n + 1)
        return np.dot(x, w) / w.sum()
    return series.rolling(window, min_periods=1).apply(_decay, raw=True)

def ts_product(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(np.prod, raw=True)

def ts_av_diff(series: pd.Series, window: int) -> pd.Series:
    """Deviation from rolling mean: x - ts_mean(x, N)"""
    window = int(_to_scalar(window))
    return series - series.rolling(window, min_periods=1).mean()

def ts_zscore(series: pd.Series, window: int) -> pd.Series:
    """Rolling z-score: (x - mean) / std over N periods"""
    window = int(_to_scalar(window))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return (series - m) / (s + 1e-10)

def ts_argmax(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(
        lambda x: np.argmax(x), raw=True
    )

def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(
        lambda x: np.argmin(x), raw=True
    )
```

**已有等效函数**：`ts_shift` ≈ `REF`，`ts_delta` ≈ `DIFF`。新增的 `ts_*` 版本注册为独立函数，`REF`/`DIFF` 保持不变。

**已有无需新增**：`ts_mean`, `ts_std`, `ts_sum`, `ts_max`, `ts_min`, `ts_rank` 已存在。

### 4.3 双参数时序算子（+2 个）

```python
def ts_corr(series1: pd.Series, series2: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series1.rolling(window, min_periods=1).corr(series2)

def ts_cov(series1: pd.Series, series2: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series1.rolling(window, min_periods=1).cov(series2)
```

### 4.4 二元/三元算子（+4 个）

```python
def sign_power(base: pd.Series, exp: float | pd.Series) -> pd.Series:
    """sign(x) * |x|^exp — preserves sign through power"""
    base = _ensure_series(base)
    return np.sign(base) * (np.abs(base) ** exp)

def power(base: pd.Series, exp: float | pd.Series) -> pd.Series:
    base = _ensure_series(base)
    return base ** exp

def clip(x: pd.Series, lower: float, upper: float) -> pd.Series:
    x = _ensure_series(x)
    return x.clip(lower=float(_to_scalar(lower)), upper=float(_to_scalar(upper)))

def where(condition, true_val, false_val=0.0) -> pd.Series:
    """Conditional selection: where(cond, t, f). 等同于 IF 但语义更通用."""
    condition = _ensure_series(condition)
    if isinstance(true_val, (int, float)):
        true_val = pd.Series(true_val, index=condition.index)
    if isinstance(false_val, (int, float)):
        false_val = pd.Series(false_val, index=condition.index)
    return true_val.where(condition.astype(bool), false_val)
```

**等效关系**：`where` ≈ `IF`，`power` ≈ `POW`。小写版本作为别名注册。

### 4.5 截面算子（+4 个）— 双层实现

#### 4.5.1 单票模式（functions.py）

降级为 Series 内排名（等同 `ts_rank` 语义）：

```python
def rank(series: pd.Series) -> pd.Series:
    """Percentile rank within the series (single-stock context).
    For true cross-sectional rank, use evaluate_panel_expression."""
    series = _ensure_series(series)
    return series.rank(pct=True)

def zscore(series: pd.Series) -> pd.Series:
    """Z-score within the series (single-stock context).
    For true cross-sectional z-score, use evaluate_panel_expression."""
    series = _ensure_series(series)
    m = series.mean()
    s = series.std()
    return (series - m) / (s + 1e-10)
```

#### 4.5.2 Panel 模式（evaluator.py `evaluate_panel_expression` safe_dict）

已有正确的截面实现，保持不动：

```python
# evaluator.py:384-385 — 当前已经正确
"rank": lambda x: x.rank(axis=0, pct=True),          # DataFrame axis=0 = cross-sectional
"zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
```

其中 `x` 是 `pd.DataFrame` (date × symbol)，`axis=0` 即每日期截面排名。

#### 4.5.3 group_rank / group_zscore

在单票模式下降级为普通 `rank`/`zscore`（无 group 列）。panel 模式的真实 `group_rank` 需要分组列数据，由 `CrossSectionalFactor` 类承载，暂不进入 panel 白名单。

### 4.6 特殊算子（+4 个）

```python
def trade_when(condition, alpha, hold_value: float = 0.0) -> pd.Series:
    """Stateful conditional signal.
    When condition is True, use alpha; otherwise hold previous value.
    Initial value = hold_value. Per-stock stateful accumulation."""
    condition = _ensure_series(condition).astype(bool)
    alpha = _ensure_series(alpha)
    hold_value = float(_to_scalar(hold_value))
    result = pd.Series(np.nan, index=condition.index)
    prev = hold_value
    for i in condition.index:
        if condition.loc[i]:
            prev = alpha.loc[i]
        result.loc[i] = prev
    return result

def boll_upper(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    window = int(_to_scalar(window))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return m + num_std * s

def boll_lower(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    window = int(_to_scalar(window))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return m - num_std * s

def boll_mid(series: pd.Series, window: int = 20) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).mean()
```

**等效关系**：`BBANDS` 返回 `(upper, mid, lower)` 三元组，`boll_upper/lower/mid` 作为便捷单值快捷函数。

### 4.7 特殊变量（build_context 注入）

在 `evaluator.py: build_context()` 的 context dict 初始化后注入：

```python
context.update({
    "vwap": df["amount"] / df["volume"].replace(0, np.nan)
            if "amount" in df.columns else df["close"],
    "returns": df["close"].pct_change(),
    "cap": df.get("market_cap",
            df["close"] * df.get("total_shares", 1)),
    "day": pd.Series(
        df.index.day if hasattr(df.index, 'day') else 0,
        index=df.index, dtype=float),
    "weekday": pd.Series(
        df.index.weekday if hasattr(df.index, 'weekday') else 0,
        index=df.index, dtype=float),
    "month": pd.Series(
        df.index.month if hasattr(df.index, 'month') else 1,
        index=df.index, dtype=float),
})
```

`adv{N}` 通过函数支持：

```python
def adv(series: pd.Series, window: int = 20) -> pd.Series:
    """N-day average daily volume."""
    window = int(_to_scalar(window))
    return series.rolling(window=window, min_periods=1).mean()
```

### 4.8 别名注册

```python
_OPERATOR_ALIASES = {
    "ts_shift": REF,          # 等同 REF
    "ts_delta": DIFF,         # 等同 DIFF
    "power": POW,             # 等同 POW
    "where": IF,              # 等同 IF
    "max": MAX,               # 等同 MAX
    "min": MIN,               # 等同 MIN
}
```

---

## 五、EXPRESSION_FUNCS 注册表（最终态）

| 类别 | 序号 | 函数名 | 签名 | 新增/已有 |
|------|:---:|--------|------|:---:|
| **移动平均** | 1 | `SMA` / `MA` | `(series, period)` | 已有 |
| | 2 | `EMA` | `(series, span)` | 已有 |
| | 3 | `DMA` | `(series, alpha)` | 已有 |
| **滚动聚合** | 4 | `SUM` | `(series, n)` | 已有 |
| | 5 | `STD` | `(series, n)` | 已有 |
| | 6 | `AVE` / `MEAN` | `(series, n)` | 已有 |
| | 7 | `HHV` | `(series, n)` | 已有 |
| | 8 | `LLV` | `(series, n)` | 已有 |
| **引用/移位** | 9 | `REF` | `(series, n)` | 已有 |
| | 10 | `DIFF` | `(series, n)` | 已有 |
| | 11 | `SLOPE` | `(series, n)` | 已有 |
| | 12 | `ts_shift` | `(series, n)` | **新增** (=REF) |
| | 13 | `ts_delta` | `(series, n)` | **新增** (=DIFF) |
| **条件/计数** | 14 | `COUNT` | `(cond, n)` | 已有 |
| | 15 | `EVERY` | `(cond, n)` | 已有 |
| | 16 | `EXIST` | `(cond, n)` | 已有 |
| | 17 | `BARSLAST` | `(cond)` | 已有 |
| | 18 | `BARSLASTCOUNT` | `(cond)` | 已有 |
| **交叉/方向** | 19 | `CROSS` | `(x, y)` | 已有 |
| | 20 | `UP` | `(s, n)` | 已有 |
| | 21 | `DOWN` | `(s, n)` | 已有 |
| **条件选择** | 22 | `IF` | `(cond, t, f)` | 已有 |
| | 23 | `BETWEEN` | `(s, lo, hi)` | 已有 |
| | 24 | `where` | `(cond, t, f)` | **新增** (=IF) |
| **元素数学** | 25 | `MAX` | `(a, b)` | 已有 |
| | 26 | `MIN` | `(a, b)` | 已有 |
| | 27 | `ABS` | `(s)` | 已有 |
| | 28 | `SQRT` | `(s)` | 已有 |
| | 29 | `LN` / `LOG` | `(s)` | 已有 |
| | 30 | `POW` | `(s, n)` | 已有 |
| | 31 | `sign` | `(s)` | **新增** |
| | 32 | `exp` | `(s)` | **新增** |
| | 33 | `tanh` | `(s)` | **新增** |
| | 34 | `sigmoid` | `(s)` | **新增** |
| | 35 | `scale` | `(s)` | **新增** |
| **二元** | 36 | `power` | `(base, exp)` | **新增** (=POW) |
| | 37 | `sign_power` | `(base, exp)` | **新增** |
| | 38 | `clip` | `(x, lo, hi)` | **新增** |
| **技术指标** | 39 | `RSI` | `(s, period)` | 已有 |
| | 40 | `MACD` | `(s, fast, slow, signal)` | 已有 |
| | 41 | `ATR` | `(high, low, close, period)` | 已有 |
| | 42 | `OBV` | `(close, volume)` | 已有 |
| | 43 | `BBANDS` | `(s, period, nbdev)` | 已有 |
| | 44 | `CCI` | `(high, low, close, period)` | 已有 |
| | 45 | `ADX` | `(high, low, close, period)` | 已有 |
| | 46 | `KDJ` | `(high, low, close, n, m1, m2)` | 已有 |
| | 47 | `WR` | `(high, low, close, period)` | 已有 |
| | 48 | `WMA` | `(s, period)` | 已有 |
| | 49 | `VWMA` | `(close, volume, period)` | 已有 |
| | 50 | `boll_upper` | `(s, window, num_std)` | **新增** |
| | 51 | `boll_lower` | `(s, window, num_std)` | **新增** |
| | 52 | `boll_mid` | `(s, window)` | **新增** |
| **时序 ts_*** | 53 | `ts_mean` | `(s, window)` | 已有 |
| | 54 | `ts_sum` | `(s, window)` | 已有 |
| | 55 | `ts_std` | `(s, window)` | 已有 |
| | 56 | `ts_max` | `(s, window)` | 已有 |
| | 57 | `ts_min` | `(s, window)` | 已有 |
| | 58 | `ts_rank` | `(s, window)` | 已有 |
| | 59 | `decay_linear` | `(s, window)` | **新增** |
| | 60 | `ts_product` / `product` | `(s, window)` | **新增** |
| | 61 | `ts_av_diff` | `(s, window)` | **新增** |
| | 62 | `ts_zscore` | `(s, window)` | **新增** |
| | 63 | `ts_argmax` | `(s, window)` | **新增** |
| | 64 | `ts_argmin` | `(s, window)` | **新增** |
| | 65 | `ts_corr` | `(s1, s2, window)` | **新增** |
| | 66 | `ts_cov` | `(s1, s2, window)` | **新增** |
| **截面** | 67 | `rank` | `(s)` | **新增** |
| | 68 | `zscore` | `(s)` | **新增** |
| **特殊** | 69 | `trade_when` | `(cond, alpha, hold)` | **新增** |
| **特殊变量** | 70 | `adv` | `(series, window)` | **新增** |

独立实现约 **55 个函数**，含大小写别名后注册表约 **96 个 key**。

---

## 六、lexer.py FUNCTIONS 更新

在 `lexer.py` 的 `FUNCTIONS` set 中新增：

```python
# 时序
"TS_SHIFT", "TS_DELTA", "TS_PRODUCT",
"DECAY_LINEAR", "TS_AV_DIFF", "TS_ZSCORE",
"TS_ARGMAX", "TS_ARGMIN",
"TS_CORR", "TS_COV",
# 截面
"RANK", "ZSCORE",
# 元素
"SIGN", "EXP", "TANH", "SIGMOID", "SCALE",
# 二元 / 特殊
"SIGN_POWER", "CLIP",
"TRADE_WHEN",
# Bollinger 快捷
"BOLL_UPPER", "BOLL_LOWER", "BOLL_MID",
# 特殊变量
"ADV",
```

原有 53 个 → **~72 个**。

---

## 七、evaluate_panel_expression safe_dict 扩展

在 `evaluator.py` 的 `evaluate_panel_expression` 中扩展 `safe_dict`，使 panel 模式也能使用新算子：

```python
safe_dict.update({
    # ── 已有 ──
    "abs": np.abs,
    "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
    "sqrt": lambda x: np.sqrt(np.clip(x, lower=0)),
    "rank": lambda x: x.rank(axis=0, pct=True),              # 截面排名
    "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
    "sma": lambda x, w: x.rolling(w, min_periods=max(1,w//2)).mean(),
    "ts_mean": ..., "ts_std": ..., "ts_sum": ..., "ts_min": ..., "ts_max": ...,

    # ── 新增时序 ──
    "ts_delta": lambda x, w: x - x.shift(w),
    "ts_shift": lambda x, w: x.shift(w),
    "decay_linear": lambda x, w: x.rolling(w, min_periods=max(1,w//2)).apply(
        lambda arr: np.dot(arr, np.arange(1,len(arr)+1)) / np.arange(1,len(arr)+1).sum(),
        raw=True
    ),
    "ts_zscore": lambda x, w: (
        (x - x.rolling(w, min_periods=1).mean()) /
        (x.rolling(w, min_periods=1).std() + 1e-10)
    ),

    # ── 新增元素 ──
    "exp": lambda x: np.exp(x.clip(-500, 500)),
    "sign": np.sign,
    "scale": lambda x: (x - x.min()) / (x.max() - x.min() + 1e-10),
    "sign_power": lambda x, p: np.sign(x) * (np.abs(x) ** p),
    "clip": lambda x, lo, hi: x.clip(lower=lo, upper=hi),

    # ── 新增 Bollinger ──
    "boll_upper": lambda x, w: x.rolling(w, min_periods=1).mean() + 2*x.rolling(w, min_periods=1).std(),
    "boll_lower": lambda x, w: x.rolling(w, min_periods=1).mean() - 2*x.rolling(w, min_periods=1).std(),
    "boll_mid": lambda x, w: x.rolling(w, min_periods=1).mean(),
})
```

**不进入 panel 白名单的算子**：

- `ts_corr` / `ts_cov` — 双参数，panel 模式需 per-stock groupby 处理两个输入
- `ts_argmax` / `ts_argmin` — `raw=True` lambda 在 DataFrame axis=0 上语义不对
- `trade_when` — 有状态算子，panel 模式需 per-stock 遍历

---

## 八、不在集成范围内的算子

以下 QuantGPT 算子依赖 WQ BRAIN 远程服务或需面板级复杂上下文，本次不集成：

| 算子 | 原因 |
|------|------|
| `ts_regression(y,x,d,lag,rettype)` | 滚动回归，性能敏感，后续实现 |
| `vector_neut`, `group_neutralize`, `group_mean`, `group_vector_neut` | 需要 WQ 风险因子库 |
| `humpdecay`, `days_from_last_change`, `last_diff_value` | WQ 专用 |
| `ts_skewness`, `ts_kurtosis`, `ts_ir`, `ts_backfill` | 简单，Phase 2 实现 |
| `normalize`, `quantile`, `pasteurize`, `bucket` | WQ 数据处理 |
| `vec_avg`, `vec_sum` 等 vec_* 族 | WQ 多向量运算 |
| `indneutralize` | 需要行业分类数据，后续 `CrossSectionalFactor` 承载 |
| `group_rank`, `group_zscore` | 已有单票降级实现；panel 真实实现需 `CrossSectionalFactor` |

---

## 九、测试计划

在 `tests/formula/test_expression_functions.py` 中新增：

### 9.1 单元测试

```python
class TestNewOperators:
    def test_elementwise_ops(self):
        """sign, exp, tanh, sigmoid, scale"""
        s = pd.Series([-2, -1, 0, 1, 2], dtype=float)
        assert (sign(s) == pd.Series([-1, -1, 0, 1, 1])).all()
        assert (sigmoid(s).between(0, 1)).all()
        assert scale(s).max() <= 1.0
        assert scale(s).min() >= 0.0

    def test_ts_ops(self):
        """decay_linear, ts_zscore, ts_corr, etc."""
        s = pd.Series(range(20), dtype=float)
        assert not decay_linear(s, 5).isna().all()
        ts_zscore(s, 5)

    def test_cross_sectional_ops(self):
        """rank, zscore in single-stock mode"""
        s = pd.Series([1, 2, 3, 4, 5], dtype=float)
        r = rank(s)
        assert r.iloc[-1] == 1.0
        assert r.iloc[0] == 0.2

    def test_boll_shortcuts(self):
        s = pd.Series(range(30), dtype=float)
        assert boll_upper(s, 10).iloc[-1] >= boll_lower(s, 10).iloc[-1]

    def test_sign_power(self):
        s = pd.Series([-4, -1, 0, 1, 4], dtype=float)
        result = sign_power(s, 0.5)
        assert result.iloc[0] == -2.0

    def test_trade_when(self):
        cond = pd.Series([True, False, True, False, False])
        alpha = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = trade_when(cond, alpha, 0.0)
        expected = pd.Series([1.0, 1.0, 3.0, 3.0, 3.0])
        pd.testing.assert_series_equal(result, expected)
```

### 9.2 ExpressionFactor 集成测试

```python
class TestExpressionFactorIntegration:
    def test_decay_linear_via_expression(self):
        FactorRegistry.register_expression(
            name="test_decay",
            expression="decay_linear(close, 5)",
        )
        factor = FactorRegistry.get("test_decay")
        assert factor is not None
```

---

## 十、风险与注意事项

1. **性能**：`decay_linear` / `ts_product` / `ts_argmax` / `ts_argmin` 使用 `rolling.apply(raw=True)`。在回测大数据量下可能成为瓶颈，后续可用 numba 加速。

2. **`trade_when` for 循环**：单票数据量 ≤ 2000 行，可接受。panel 模式不应使用。

3. **`rank` / `zscore` 语义差异**：
   - 单票模式：Series 内排名（时间序列）
   - Panel 模式：截面排名（跨股票）
   - `ExpressionFactor` docstring 需标注这些截面算子的使用场景限制。

4. **`sign_power` 负数处理**：通过 `sign(x) * |x|^exp` 解决 Python `**` 对负数的复数问题，符合 Alpha101 标准。

5. **`ts_corr` / `ts_cov` 多参数调用**：`EXPRESSION_FUNCS` 注入到 `build_context` 后自然支持 `ts_corr(close, volume, 20)` 多参数调用。

6. **向后兼容**：所有新增函数不影响现有 API。`REF`/`DIFF`/`MAX`/`MIN`/`IF` 等保持不变。

7. **`adv{N}` 模式**：不做模式匹配（如 `adv20` → 自动识别），通过函数 `adv(volume, 20)` 显式调用。如需模式匹配，可在 `CompoundExpressionFactor._build_compound_context` 中添加 `_DERIVED_RE` 模式。

---

## 十一、实施顺序

| Phase | 内容 | 行数变更 | 风险 |
|:---:|------|:---:|:---:|
| 1 | 元素算子 (sign/tanh/sigmoid/exp/scale) + 注册 | +50 行 | 低 |
| 2 | 时序算子 (ts_delta/ts_shift/decay_linear/product/av_diff/zscore/argmax/argmin) | +80 行 | 低 |
| 3 | 双变量/二元算子 (ts_corr/ts_cov/sign_power/clip/where/power) | +40 行 | 低 |
| 4 | 截面降级算子 (rank/zscore) + Bollinger 快捷函数 | +30 行 | 中 |
| 5 | trade_when + 特殊变量注入 + lexer 更新 | +40 行 | 中 |
| 6 | evaluator panel safe_dict 扩展 + 测试 | +100 行 | 低 |

**建议**：Phase 1-3 一次性完成（均为纯函数添加），4-6 确认需求后跟进。
