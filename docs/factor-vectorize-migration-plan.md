# 因子向量化迁移方案

> 从 `compute()` 逐 symbol 串行 → `compute_batch()` 向量化批计算

---

## 第一部分：基础设施架构

### 1.1 整体架构

```
┌──────────────────────────────────────────────────────────────┐
│                   compute_factors_batch()                     │
│                  (factors/base.py:876)                        │
├──────────────────────────────────────────────────────────────┤
│  1. 计算 max_min_history                                      │
│  2. set_batch_ctx_builder(build_fn) → 注册 LazyPanelCtx       │
│  3. 逐个 factor 调用 cls.compute_batch(name, ...)              │
│  4. finally: clear_batch_ctx()                                │
└──────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                  FactorBase.compute_batch()                   │
│                  (factors/base.py:99)                         │
├──────────────────────────────────────────────────────────────┤
│  默认：ThreadPoolExecutor 逐 symbol 循环调用 compute()         │
│  迁移后（override）：                   │
│    ctx = get_or_create_ctx(_ctx, symbols, ...)                │
│    result = ctx.some_method(params)                           │
│    return vec_to_wide(result, ctx, symbols, ...)               │
└──────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                      PanelContext                            │
│              (factor_batch/_panel_context.py)                │
├──────────────────────────────────────────────────────────────┤
│  输入: long-format DataFrame [date, symbol, o, h, l, c, v]    │
│                                                              │
│  Lazy 数据属性（首次访问计算，后续复用）：                        │
│    ctx.close, ctx.high, ctx.low, ctx.open_, ctx.volume        │
│    ctx.gl (pd.factorize group labels)                         │
│                                                              │
│  Cached 中间量（_lazy 模式，thread-safe）：                     │
│    ctx.ma(w)  ctx.ema(s)  ctx.mac(w)  ctx.emac(s)            │
│    ctx.macd() → (dif, dea, hist)                              │
│    ctx.kdj()  → (k, d, j)                                     │
│    ctx.rsi(w)  ctx.true_range()                               │
│    ctx.roc(p)  ctx.bias(w)  ctx.boll(...)  ctx.atr(w)        │
│    ctx.cci(w)  ctx.willr(w)  ctx.aroon(w)                     │
│    ctx.trix(s) ctx.mass()  ctx.sharpe(w)  ctx.sortino(w)     │
│    ... 更多见 §2.2                                            │
└──────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                    _group_rolling                             │
│            (factor_batch/_group_rolling.py)                  │
├──────────────────────────────────────────────────────────────┤
│  25 个 numba 加速函数，按 symbol 分组的矢量滚动计算：             │
│                                                              │
│  rolling_mean   rolling_std    rolling_sum    rolling_var     │
│  rolling_skew   rolling_kurt   rolling_min    rolling_max    │
│  rolling_ewm    rolling_ewm_alpha                           │
│  pct_change     shift                                         │
│  rolling_rank   rolling_dot    rolling_argmax rolling_argmin │
│  rolling_slope  rolling_rsi    rolling_macd  rolling_median  │
│  rolling_corr   rolling_cov    rolling_decay_linear          │
│  rolling_prod   rolling_ols_resid                            │
│                                                              │
│  输入全部是 flat numpy array，按 symbol 排序后 contiguous      │
│  每个 kernel 3 层循环: for group → for row → for window       │
│  无 GroupBy.transform() 开销                                  │
└──────────────────────────────────────────────────────────────┘
```

### 1.2 数据流

```
datasource.get_stock_daily(symbols, ...)
  │
  │  dict[str, pd.DataFrame]  每个 symbol 一个 DataFrame
  ▼
_standardize_daily(df, sym)  → 统一列名 [date, open, high, low, close, volume]
  │
  │  pd.concat + sort_values(["symbol", "date"])
  ▼
PanelContext(daily, count, start_date)
  │
  │  daily 是 long-format DataFrame
  ├── ctx.close → daily["close"].to_numpy(dtype=float)    [N × float]
  ├── ctx.gl → pd.factorize(daily["symbol"])[0]           [N × int]
  │
  │  ctx.ma(5):
  │    _lazy("ma_5", lambda: rolling_mean(close, gl, 5, 1))
  │      → 首次计算，存入 _cache["ma_5"]
  │      → 后续调用直接返回缓存值
  │
  └── 一个 PanelContext 实例在 batch 内所有因子之间共享
      close/high/low 只装箱一次
      ema(12) 只计算一次（被 ema(12), macd(), emac(12) 共用）
```

### 1.3 三级缓存机制

```
┌────────────────┬──────────────────────┬──────────────────────────┐
│ 级别            │ 缓存位置              │ 生命周期                  │
├────────────────┼──────────────────────┼──────────────────────────┤
│ L1: Batch 级    │ _batch_ctx (module    │ compute_factors_batch() │
│                │ global LazyPanelCtx)  │ 一次调用内               │
├────────────────┼──────────────────────┼──────────────────────────┤
│ L2: Context 级  │ PanelContext._cache   │ PanelContext 实例存活期  │
│                │ dict + _cache_lock    │                          │
├────────────────┼──────────────────────┼──────────────────────────┤
│ L3: 属性级      │ self._close,          │ PanelContext 实例存活期  │
│                │ self._high, ...       │                          │
└────────────────┴──────────────────────┴──────────────────────────┘
```

**L1 — LazyPanelCtx 延迟构建**：

```python
class LazyPanelCtx:
    def __init__(self, builder):
        self._builder = builder    # 可调用对象，返回 PanelContext
        self._ctx = None           # 实际实例，初始为空

    def __getattr__(self, name):
        return getattr(self._ensure(), name)

    def _ensure(self):
        if self._ctx is None:
            with self._lock:             # 双检锁
                if self._ctx is None:
                    self._ctx = self._builder()  # 触发真实数据加载
        return self._ctx
```

- `set_batch_ctx_builder(builder)` — 注册 builder，**不加载数据**
- 第一个因子访问 `ctx.ma(5)` → `__getattr__` → `_ensure()` → 真正调用 `get_stock_daily`
- 后续因子得到同一个 `_ctx`，数据只加载一次

**L2 — _lazy 方法**：

```python
def _lazy(self, key: str, fn):
    if key not in self._cache:
        with self._cache_lock:       # 可重入：多线程 compute_batch
            if key not in self._cache:
                self._cache[key] = fn()
    return self._cache[key]
```

**L3 — 属性级 lazy**：`close`、`high`、`low`、`open_`、`volume`、`gl` 在 `__init__` 中初始化为 `None`，首次访问时填充。减少不必要的 `to_numpy()` 调用。

### 1.4 核心函数

#### `get_or_create_ctx` (`factors/_vectorize.py:18`)

```python
def get_or_create_ctx(ctx, symbols, end_date, start_date,
                      data_source, min_history=0, **kwargs):
    if ctx is not None:         # Tier 1: 直接传入的 ctx
        return ctx
    batch_ctx = get_batch_ctx()
    if batch_ctx is not None:   # Tier 2: 全局 batch context
        return batch_ctx
    # Tier 3: 新建 PanelContext
    raw = data_source.get_stock_daily(symbols, end_date=..., count=..., adjust="qfq")
    # ... standardize + concat → PanelContext(panel, count, start_date)
```

#### `vec_to_wide` (`factors/_vectorize.py:70`)

```python
def vec_to_wide(result_vec, ctx, symbols, start_date, name, **kwargs):
    """
    result_vec: np.ndarray，与 ctx.daily 行对齐
    返回: pd.DataFrame(index=date, columns=symbols)
    """
    dates = pd.to_datetime(ctx.daily["date"])
    syms = ctx.daily["symbol"].to_numpy()
    for sym in symbols:
        mask = syms == sym
        out[sym] = pd.Series(result_vec[mask], index=dates[mask])
    frame = pd.DataFrame(out)
    # filter by start_date + tail by count
    return frame
```

### 1.5 当前 PanelContext 方法清单

**已实现**（在 `factor_batch/_panel_context.py`）：

| 方法 | 签名 | 类型 | 用途 |
|------|------|------|------|
| `ma` | `(window: int)` | scalar → ndarray | Simple MA |
| `ema` | `(span: int)` | scalar → ndarray | EMA (alpha = 2/(span+1)) |
| `mac` | `(window: int)` | scalar → ndarray | MA / close |
| `emac` | `(span: int)` | scalar → ndarray | EMA / close |
| `macd` | `()` | → tuple[3] | (dif, dea, hist) |
| `kdj` | `()` | → tuple[3] | (k, d, j) |
| `rsi` | `(window: int)` | scalar → ndarray | Wilder's RSI (EMA 方式) |
| `true_range` | `()` | → ndarray | max(H-L, |H-Cp|, |L-Cp|) |

**待补充**（按使用因子数排序）：

| 优先级 | 方法 | 签名 | 使用因子数 |
|--------|------|------|-----------|
| P1 | `roc` | `(periods: int)` → ndarray | ~10 |
| P1 | `bias` | `(window: int)` → ndarray | ~7 |
| P1 | `boll` | `(window, num_std)` → tuple[4] | ~4 |
| P1 | `atr` | `(window: int)` → ndarray | ~4 |
| P1 | `cci` | `(window: int)` → ndarray | ~5 |
| P2 | `willr` | `(window: int)` → ndarray | ~2 |
| P2 | `aroon` | `(window: int)` → tuple[2] | ~4 |
| P2 | `trix` | `(span: int)` → ndarray | ~4 |
| P2 | `mass` | `(w=25, s=9)` → ndarray | 1 |
| P3 | `ar` | `(w=26)` → ndarray | ~2 |
| P3 | `br` | `(w=26)` → ndarray | ~2 |
| P3 | `psy` | `(w=12)` → ndarray | ~2 |
| P3 | `vr` | `(w=26)` → ndarray | ~1 |
| P3 | `wvad` | `(w=6)` → ndarray | ~2 |
| P3 | `force_index` | `()` → ndarray | 1 |
| P3 | `force_index_ma` | `(s=13)` → ndarray | 1 |
| P3 | `sharpe` | `(w=20, rf=0.02)` → ndarray | ~3 |
| P3 | `sortino` | `(w=20, rf=0.02)` → ndarray | ~2 |
| P3 | `volatility` | `(w=20)` → ndarray | ~3 |
| P3 | `parkinson_vol` | `(w=20)` → ndarray | ~1 |

### 1.6 _group_rolling API（已完整，无需补充）

共 25 个公共函数，PanelContext 当前只导入了 6 个。需按 §2.3 补充导入即可。

| 当前已导入 | 需补充导入 |
|-----------|-----------|
| `rolling_mean`, `rolling_ewm_alpha`, `rolling_max`, `rolling_min`, `pct_change`, `shift` | `rolling_std`, `rolling_sum`, `rolling_slope`, `rolling_argmax`, `rolling_argmin` |

### 1.7 当前测试覆盖

| 组件 | 测试覆盖率 | 说明 |
|------|----------|------|
| `_group_rolling` 函数 | **间接覆盖** | 通过 `test_factor_batch.py:compute_batch_factors` 间接测试 |
| `PanelContext` 方法 | **无直接测试** | 仅 `test_compute_fallback_factor.py` 一处使用 |
| `get_or_create_ctx` | **无测试** | — |
| `vec_to_wide` | **无测试** | — |
| `LazyPanelCtx` | **无测试** | — |
| 迁移等价性 | **已删除** | 16 个 golden .npy 文件孤立存在，`test_migration_equivalence.py` 被删 |
| 因子计算正确性 | **部分** | `test_factor_batch.py` (45+ 测试), `test_indicators.py` (单元测试) |

### 1.8 PanelContext 双份拷贝问题

| 文件 | 行数 | 功能 |
|------|------|------|
| `factors/_panel_ctx.py` | 258 | **主副本**：PanelContext + LazyPanelCtx + batch registry |
| `factor_batch/_panel_context.py` | 207 | **子副本**：仅 PanelContext，无 LazyPanelCtx/batch 机制 |

两个类体几乎完全相同（方法签名、缓存逻辑一致），仅 import 路径不同。每次新增方法需同步两处。

**解决方案**：以 `factor_batch/_panel_context.py` 为单源真值，将 `LazyPanelCtx` + batch registry 移入其中，`factors/_panel_ctx.py` 变为 re-export。

---

## 第二部分：因子迁移

### 2.1 迁移全景

```
已注册因子: ~985 个
  │
  ├── 已有 compute_batch: 35 个 (3.5%)
  │   ├── technical.py (22): MA, EMA, MAC, EMAC 系列
  │   ├── momentum.py (1): Rank1m
  │   ├── size_derived.py (2): Cross-sectional
  │   ├── barra.py (2), guosheng.py (3), industry.py (1)
  │   └── qlib_factors.py (1), compound.py (1), ai_gen_factors.py (1)
  │
  ├── 本次迁移 (纯 OHLCV 可向量化): ~200 个
  │   ├── technical.py 剩余: 31 个
  │   ├── volume.py + volume_extended.py: 25 个
  │   ├── momentum.py: 24 个
  │   ├── candlestick.py: 6 个
  │   ├── price_position.py + return_derived.py + trend_efficiency.py: 16 个
  │   ├── sentiment.py + money_flow.py: 20 个
  │   └── risk.py + volatility_extended.py: 21 个
  │
  └── 暂不迁移
      ├── 财务/估值 (financials, style_quality, style_value, style_growth, guosheng 大部分)
      │   → ~173 个，需 DataCube 集成（Phase 3 远期）
      ├── Barra 因子
      │   → 需 index_close + financial cube 支持
      ├── 事件/北向/行业
      │   → 需特殊数据源，非 OHLCV
      ├── Macro 因子
      │   → 需宏观数据源
      ├── Qlib Alpha 因子 (292)
      │   → 独立的 pandas/numpy 路径，暂不迁移
      └── TA-Lib 因子 (68)
          → IndicatorFactor 包装，继承默认 compute_batch
```

### 2.2 迁移模板

#### 模板 A：单输出（绝大多数因子）

```python
# ━━━ 迁移前 ━━━
class XXFactor(FactorBase):
    name = "xx_n"
    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        fetch_count = max((count or 250) + 50, 250)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = some_calculation(df["close"], ...)
        return _trim_result(result, count)

# ━━━ 迁移后 ━━━
class XXFactor(FactorBase):
    name = "xx_n"
    def compute(self, symbol, end_date=None, **kwargs):
        # 保留旧方法向后兼容
        count = kwargs.get("count")
        fetch_count = max((count or 250) + 50, 250)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = some_calculation(df["close"], ...)
        return _trim_result(result, count)

    def compute_batch(self, symbols, end_date=None, serial=False,
                      start_date=None, _ctx=None, **kwargs):
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                                self.data_source, self.min_history, **kwargs)
        return vec_to_wide(ctx.some_method(param), ctx, symbols,
                           start_date, self.name, **kwargs)
```

#### 模板 B：多输出（MACD/KDJ/Boll 类）

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    # 提取 tuple 中的特定元素
    result, _, _, _ = ctx.boll(20, 2.0)      # 取第一个 tuple 元素
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

#### 模板 C：纯元素级（candlestick 类）

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    # 直接用 numpy 组合，无需 PanelContext 缓存方法
    denom = ctx.high - ctx.low
    result = np.where(denom != 0,
                      np.clip((ctx.close - ctx.open_) / denom, -1.0, 1.0),
                      0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

#### 模板 D：直接使用 _group_rolling（volume 类）

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(...)
    from analysis_v2.factor_batch._group_rolling import rolling_mean as _rm
    result = _rm(ctx.turnover_rate, ctx.gl, 5, 1).to_numpy(dtype=float)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 2.3 按文件迁移详表

#### Phase 2: `technical.py` 剩余因子 (31 个)

| 因子组 | 数量 | `compute_batch` 实现 | PanelContext 依赖 |
|--------|------|---------------------|------------------|
| RSI6, RSI14 | 2 | `ctx.rsi(N)` | `rsi()` ✅ 已有 |
| MACD_dif/dea/hist | 3 | `ctx.macd()[0/1/2]` | `macd()` ✅ 已有 |
| KDJ_k/d/j | 3 | `ctx.kdj()[0/1/2]` | `kdj()` ✅ 已有 |
| Boll/BollUp/BollDown | 3 | `ctx.boll(20, 2.0)[0/1/2]` | `boll()` ⏳ P1 |
| BollWidth | 1 | `ctx.boll(20, 2.0)[3]` | `boll()` ⏳ P1 |
| ATR6, ATR14 | 2 | `ctx.atr(N)` | `atr()` ⏳ P1 |
| ROC6/10/12/20/60/120 | 6 | `ctx.roc(N)` | `roc()` ⏳ P1 |
| BIAS5/6/10/12/20/24/60 | 7 | `ctx.bias(N)` | `bias()` ⏳ P1 |
| VolRatio | 1 | `volume / rolling_mean(volume,5)` | 直接 `_rm` |
| VWAP | 1 | `rolling_sum(C*V,20) / rolling_sum(V,20)` | 直接 `_rsum` |
| AmountRatio | 1 | `rolling_mean(amount, 5)` | 需新增 `amount` 列 |
| Momentum10 | 1 | `ctx.roc(10)` | `roc()` ⏳ P1 |
| AvgShareTurnoverAnnual | 1 | `rolling_mean(turnover, 240)` | 需新增 `turnover_rate` 列 |
| ShareTurnoverMonthly | 1 | `rolling_mean(turnover, 21)` | 需新增 `turnover_rate` 列 |

#### Phase 3: `volume.py` + `volume_extended.py` (~25 个)

| 因子组 | 数量 | 实现模式 |
|--------|------|---------|
| VOL5/10/20/60/120/240 | 6 | `rolling_mean(turnover_rate \| volume, gl, N)` |
| EMA_VOL 系列 | ~5 | `rolling_ewm_alpha(turnover_rate \| volume, gl, alpha)` |
| 量比类 | ~5 | `volume / rolling_mean(volume, N)` |
| OBV 类 | ~2 | 累积量 + `pct_change` |
| 其他 | ~7 | 各种 volume 比率 |

**不依赖 PanelContext 新方法** — 直接用 `_group_rolling` 函数。但需要 PanelContext 提供 `turnover_rate` 和 `amount` 列：

```python
# PanelContext 新增 lazy 列
@property
def turnover_rate(self) -> np.ndarray:
    if self._turnover_rate is None:
        col = next((c for c in ["turnover_rate", "turn"] if c in self.daily), None)
        self._turnover_rate = (self.daily[col].to_numpy(dtype=float)
                               if col else np.zeros(len(self.daily)))
    return self._turnover_rate
```

#### Phase 4: `momentum.py` (~24 个)

| 因子 | 实现 | PanelContext 方法 |
|------|------|------------------|
| CCI10/15/20/88 | `ctx.cci(N)` | `cci()` ⏳ P1 |
| AroonUp25/Down25 | `ctx.aroon(25)[0/1]` | `aroon()` ⏳ P2 |
| TRIX5/10 | `ctx.trix(N)` | `trix()` ⏳ P2 |
| MASS | `ctx.mass(25, 9)` | `mass()` ⏳ P2 |
| Plrc6/10/14/20 | `rolling_slope(close, gl, N)` | 直接调用 |
| Price1m/3m/1y | `close / ma(N) - 1` | 组合 `ctx.close/ctx.ma(N)` |
| LongForce/ShortForce | `(high - ema(close,13)) / close` | 组合已有方法 |
| FiftyTwoWeekCloseRank | `rolling_rank(close, gl, 250)` | 直接 `rolling_rank` |
| Rank1m | **已迁移** | — |

#### Phase 5: `candlestick.py` (6 个)

全部纯元素级 OHLC 运算，无需 PanelContext 缓存方法：

```
BodyRatio       = clip((close-open)/(high-low), -1, 1)
UpperShadow     = (high - max(open,close)) / (high-low)
LowerShadow     = (min(open,close) - low) / (high-low)
CLV             = (close - low) / (high-low)
HighLowRatio    = high/low - 1
CloseOpenRatio  = close/open - 1
```

每个 ~5 行 `compute_batch`，直接在因子中写 numpy 表达式。

#### Phase 6: `price_position.py` + `return_derived.py` + `trend_efficiency.py` (~16 个)

| 因子 | 实现 |
|------|------|
| Percentile20/60 | `rolling_rank(close, gl, N)` |
| DistanceToHigh20/Low20 | `(rolling_max(high,N) - close) / rolling_max(high,N)` |
| BreakoutStrength20 | `(close - shift(rolling_max(high,20),1)) / atr(14)` |
| MaxDrawdown20 | 自定义 running max - close |
| LogReturn1/5 | `np.log(close / shift(close, N))` |
| PriceChange1/5 | `pct_change(close, gl, N)` |
| Reversal10 | `-pct_change(close, gl, 10)` |
| MomentumAcceleration | `pct_change(close,gl,5) - pct_change(close,gl,20)` |
| EfficiencyRatio20 | `abs(close-shift) / sum(abs(diff))` |
| MAMultiAlign | `(I(ma5>ma10) + I(ma10>ma20) + I(ma20>ma60)) / 3` |
| KAMARatio20 | 状态递归 — **不适合向量化，保留 compute()** |

#### Phase 7: `sentiment.py` + `money_flow.py` (~20 个)

| 因子 | PanelContext 方法 |
|------|------------------|
| AR | `ar(26)` ⏳ P3 |
| BR | `br(26)` ⏳ P3 |
| ARBR | `ar(26) - br(26)` ⏳ P3 |
| PSY | `psy(12)` ⏳ P3 |
| VR | `vr(26)` ⏳ P3 |
| WVAD / MAWVAD | `wvad(6)` ⏳ P3 |
| Turnover 均值 | `rolling_mean(turnover, N)` |
| CMF20 | MFM * V 的 rolling_sum / rolling_sum(V) |
| ForceIndex/ForceIndexMA | `force_index()`, `force_index_ma(13)` ⏳ P3 |
| VWMA20 / PriceVWMARatio | `rolling_dot(C, V, gl, 20)` |

#### Phase 8: `risk.py` + `volatility_extended.py` (~21 个)

| 因子 | PanelContext 方法 |
|------|------------------|
| SharpeRatio20/60/120 | `sharpe(N)` ⏳ P3 |
| Variance20/60/120 | `rolling_var(return, gl, N)` |
| Skewness20/60/120 | `rolling_skew(return, gl, N)` |
| Kurtosis20/60/120 | `rolling_kurt(return, gl, N)` |
| 波动率类 | `volatility(N)` ⏳ P3 |
| Sortino 类 | `sortino(N)` ⏳ P3 |
| ATRNorm | `atr(14) / close` |
| ParkinsonVol | `parkinson_vol(20)` ⏳ P3 |
| GarmanKlassVol | `np.sqrt(rolling_mean(log(HL ratio), 20))` |
| DownsideRisk | 自定义 lambda |
| VaR95_20 | `rolling_rank(return, gl, 20)` 取 5 分位 |

### 2.4 执行顺序与依赖

```
Phase 0: 基础设施修复 ───────────────── 必须先做
  ├── 0.1 合并 PanelContext 双份拷贝
  ├── 0.2 写 PanelContext 单元测试
  ├── 0.3 确认 _group_rolling API 完整
  └── 0.4 重建迁移等价性测试
        │
        ▼
Phase 1: PanelContext 方法补充 ────────── 后续迁移依赖
  ├── 1.1 P1: roc, bias, boll, atr, cci
  │     │
  │     ├──→ Phase 2 (technical.py 31 个)
  │     │
  │     └──→ Phase 4 (momentum.py: CCI 4 个)
  │
  ├── 1.2 P2: willr, aroon, trix, mass
  │     │
  │     └──→ Phase 4 (momentum.py 其余)
  │
  ├── Phase 3 (volume.py 25 个) ← 不依赖 Phase 1
  │
  ├── Phase 5 (candlestick.py 6 个) ← 不依赖 Phase 1
  │
  └── 1.3 P3: ar, br, vr, psy, sharpe, sortino, volatility, ...
        │
        ├──→ Phase 6 (price_position + return_derived + trend)
        ├──→ Phase 7 (sentiment + money_flow)
        └──→ Phase 8 (risk + volatility_extended)
```

### 2.5 验证每步迁移

#### 等价性测试

对每个迁移的因子，写等价性对比测试：

```python
def test_factor_migration_equivalence(factor_name, symbol="000001.SZ",
                                       end_date="2024-03-15", count=100):
    factor = FactorRegistry.get(factor_name)

    # 旧路径：compute() 逐 symbol
    old = factor.compute(symbol, end_date=end_date, count=count)

    # 新路径：compute_batch() 向量化
    df = factor.compute_batch([symbol], end_date=end_date, count=count)
    new = df[symbol].dropna()

    # 对齐索引后对比
    common_idx = old.index.intersection(new.index)
    np.testing.assert_allclose(
        old.loc[common_idx].values,
        new.loc[common_idx].values,
        rtol=1e-8, atol=1e-8, equal_nan=True,
    )
```

#### Golden 数据回归

对已有 golden .npy 的 16 个因子，确保迁移前后结果不变：

```python
@pytest.mark.parametrize("name,threshold", [
    ("ma_5", 1e-5), ("ma_10", 1e-5), ("ma_20", 1e-5), ("ma_60", 1e-5),
    ("ema_12", 1e-5), ("rsi_6", 1e-4), ("rsi_14", 1e-4),
    ("macd_dif", 1e-5), ("macd_dea", 1e-5),
    ("atr_14", 1e-5), ("cci_20", 1e-5),
])
def test_migrated_matches_golden(name, threshold):
    golden, meta = _load_golden(name)
    factor = FactorRegistry.get(name)
    df = factor.compute_batch([meta["symbol"]], end_date=meta["end_date"],
                               count=meta["count"])
    result = df[meta["symbol"]].dropna().values[-meta["count"]:]
    assert np.allclose(result, golden[-meta["count"]:],
                       atol=threshold, rtol=threshold, equal_nan=True)
```

#### PanelContext 方法正确性

```python
def test_cci_vs_pandas_groupby():
    """ctx.cci(20) 必须与 pandas groupby 逐 symbol CCI 结果一致"""
    panel = _make_multi_symbol_ohlcv(n_symbols=2, n_days=30)
    ctx = PanelContext(panel)
    result = ctx.cci(20)

    # pandas groupby 计算 CCI
    expected = []
    for _, grp in panel.groupby("symbol"):
        tp = (grp["high"] + grp["low"] + grp["close"]) / 3
        ma = tp.rolling(20, min_periods=1).mean()
        mad_val = (tp - ma).abs().rolling(20, min_periods=1).mean()
        cci_val = (tp - ma) / (0.015 * mad_val.replace(0, 1e-10))
        expected.append(cci_val.values)
    expected = np.concatenate(expected)

    np.testing.assert_allclose(result, expected, rtol=1e-10)
```

### 2.6 不在此次迁移范围的因子

#### 基础设施现状

> 调研日期：2026-05 — `factor_batch/` 模块已完成 DataCube 层搭建。

`DataCubeRegistry`（`factor_batch/data_cube.py:1138`）已为所有非 OHLCV 数据源构建了统一的注册-查询机制，`register_standard_data_cubes()`（同文件:848）通过 16 个布尔 flag 控制加载。关键组件：

| 基础设施 | 模块/位置 | 状态 |
|----------|----------|------|
| DataCubeRegistry | `factor_batch/data_cube.py` | ✅ 进程级单例，key 格式 `source\|start\|end\|subkey` |
| OHLCV Layer A | `build_ohlcv_cube()`（data_cube.py:622） | ✅ DuckDB 直读 parquet |
| Financial Layer B | `build_financial_cube()`（data_cube.py:728） | ✅ `pub_date` 对齐交易日、`ffill`、支持 `normalize_tables=True` 对齐 `financials` 模块 |
| Valuation Layer C | `build_valuation_cube()`（data_cube.py:799） | ✅ 按交易日 reindex + ffill |
| Macro Layer D | `build_market_macro_broadcast_cube()`（:154） | ✅ 全市场广播 |
| Sentiment Layer D | `build_sentiment_north_money_cube()`（:185） | ✅ 北向资金日频 |
| News Layer D | `build_news_cube()`（:208） | ✅ 新闻情绪日频广播 |
| Index Layer D | `build_index_cube()`（:235） | ✅ 指数（沪深300/上证）广播 |
| North Holdings D | `build_north_holdings_cube()`（:277） | ✅ 个股北向持仓 |
| Events Layer D (7种) | 7 builders（:374~496） | ✅ 股东/股权质押/限售解禁/业绩预告/回购/审计/分红 |
| Analyst Layer D | `build_analyst_forecast_cube()`（:499） | ✅ 分析师一致预期 |
| Industry Layer D | `build_industry_cube()`（:1077） | ✅ SW L1/L2/L3 + 中信行业 |
| 财务算子 | `_financial_ops.py` | ✅ TTM/YoY/QoQ/avgq/lag |
| Pipeline 慢因子回填 | `backfill.py` | ✅ 5 类（financial/quality/growth/guosheng/barra）跨日期 ffill+bfill |
| Pipeline 原始数据展开 | `raw_formatter.py` | ✅ 10 种 raw_* 列展开（每日/估值/财务/资金流/北向/行业/股东/分析师） |

#### 不可迁移原因分解

阻碍向量化的三类原因：

1. **数据维度不匹配**：PanelContext 仅支持 OHLCV 时序数据。财务/估值是多表 join 后的分批发布数据，需 `pub_date` 对齐 + `ffill` + TTM/YoY 算子。
2. **PanelContext 无 DataCube 接入**：当前 `PanelContext` 只暴露 `ctx.close / ctx.high / ...`，没有 `ctx.financial_field(name)` / `ctx.valuation_field(name)` 等访问器。即使 DataCube 已架构就绪，PanelContext 尚未集成。
3. **纯架构选择**：Qlib Alpha、TA-Lib 已有独立计算路径，在 pipeline 中正常工作，迁移收益低。

#### 因子类别详情

| 类别 | 文件 | 因子数 | 不可迁移原因 | 已有基础设施 | 缺少的关键环节 |
|------|------|--------|-------------|-------------|---------------|
| 财务报表 | `financials.py` | 88 | DataCube Layer B 已建，但 PanelContext 无 financial 字段访问器 | ✅ `build_financial_cube()` pub_date 对齐 + normalize + ffill；✅ `_financial_ops.py` TTM/YoY/QoQ；✅ Pipeline backfill | `ctx.financial_field(name)` — 从注册的 financial cube 按需读取字段 |
| 质量风格 | `style_quality.py` | 71 | 同上，依赖多个财务表 income/balance/cashflow join | 同上 | 同上 |
| 价值风格 | `style_value.py` | 11 | DataCube Layer C 已建，但 PanelContext 无 valuation 访问器 | ✅ `build_valuation_cube()` 交易日 reindex + ffill | `ctx.valuation_field(name)` |
| 成长风格 | `style_growth.py` | 3 | 同上，依赖估值数据 | 同上 | 同上 |
| Guosheng 财务 | `guosheng.py`（大部分） | ~50 | 依赖财务 + 估值 + normalize；DataCube 已支持 `normalize_tables=True` | ✅ 三者都已建 | `ctx.financial_field()` + `ctx.valuation_field()` |
| Barra 风格 | `barra.py`（大部分） | 13 | 需 index_close（Layer D-index）+ financial cube + cross-sectional neutralization | ✅ `build_index_cube()`；✅ financial cube；✅ `_cross_sectional_kernels.py` | PanelContext 统一接入上述依赖 |
| 事件驱动 | `events.py` | 7 | 需 7 类事件数据源 | ✅ 7 个 builder 均已在 data_cube.py 实现 | PanelContext + events cube 集成 |
| 北向资金 | `northbound.py` | 4 | 需北向资金流向 + 持仓 | ✅ `build_sentiment_north_money_cube()` + `build_north_holdings_cube()` | PanelContext + sentiment cube 集成 |
| 新闻/NLP | `news_factors.py` | 14 | 需新闻情绪日频数据 | ✅ `build_news_cube()` | PanelContext + news cube 集成 |
| 宏观因子 | `macro.py` | 6 | 需宏观指标广播 | ✅ `build_market_macro_broadcast_cube()` | PanelContext + macro cube 集成 |
| 分析师 | `analyst.py` | 2 | 需分析师一致预期 | ✅ `build_analyst_forecast_cube()` | PanelContext + analyst cube 集成 |
| Qlib Alpha | `qlib_alpha.py` | 292 | 独立 pandas/numpy 计算路径；已在 pipeline 中通过 `panel_utils.py` 分组函数正常工作 | ✅ `panel_utils._COLUMN_REGISTRY` 已有 qlib 组函数 | 无需迁移 — 已有独立高效路径 |
| TA-Lib | `technical_talib.py` | 68 | `IndicatorFactor` 包装（`factory.py:53`），继承父类默认 `compute_batch()`（逐 symbol ThreadPoolExecutor） | ✅ 已在 pipeline 中作为 `talib` category 计算 | 无需迁移 — TA-Lib 本身就是二进制加速，向量化收益有限 |
| KAMARatio | `trend_efficiency.py` | 1 | 状态递归计算（Kalman 滤波式），不适合向量化 | — | 无法向量化，保留 `compute()` |

#### 关键结论

**DataCube 层已经就绪** — financial、valuation、macro、sentiment、news、index、events、analyst、industry 的 cube builder 全部实现。真正的缺失环节是 **PanelContext 没有 DataCube 字段访问器**。

**Pipeline 已能计算这些因子** — 所有不可迁移因子都通过默认的逐 symbol `compute_batch()`（`FactorBase` 继承）在 pipeline 中正常工作。financial/quality/growth/guosheng/barra 类还会自动触发 `backfill.py` 的跨日期 ffill+bfill。

**迁移的 ROI 判断**：
- 财务/估值/Barra 类（~236 因子）迁移收益高（跨截面、多日期），需 PanelContext + DataCube 集成
- Qlib Alpha（292 因子）已有独立高效组函数路径，不动
- TA-Lib（68 因子）本身是二进制加速，逐 symbol 执行已够快，不动
- KAMARatio（1 因子）架构限制，不动

#### PanelContext + DataCube 集成路线

```
PanelContext 新增 DataCube 访问方法:
  ctx.financial("income_ebit")     → Layer B，按 pub_date 对齐后返回 ndarray
  ctx.valuation("pe_ratio")         → Layer C，按交易日 reindex 后返回 ndarray
  ctx.macro("cpi")                  → Layer D，广播后返回 ndarray
  ctx.sentiment("north_flow")       → Layer D，广播后返回 ndarray
  ctx.index("close_000300")         → Layer D，指数收盘价广播
  ctx.industry("sw_l1")             → Layer D，one-hot 编码
  ctx.events("shareholder")         → Layer D，按 symbol 对齐
  ctx.analyst("eps_mean")           → Layer D，按 symbol 对齐
  ctx.news("sentiment_score")       → Layer D，广播后返回 ndarray
      │
      └──→ 迁移 financials + style_quality + style_value
            + style_growth + guosheng + barra + events
            + northbound + news + macro + analyst（~269 因子）
```

实现关键点：
- `PanelContext` 加载时，通过 `DataCubeRegistry.get()` 获取已注册的 cubes
- `financial` cube 需额外处理 `pub_date` 对齐（预加载时统一做一次 `reindex(union).ffill()`）
- `_financial_ops.py` 的 TTM/YoY/QoQ 算子需适配到 ndarray 或保持 per-symbol apply
- Barra 的 cross-sectional neutralization 可复用 `_cross_sectional_kernels.py`

### 2.7 预估工作量

| Phase | 内容 | 文件 | 代码行 | 时间 |
|-------|------|------|--------|------|
| 0.1 | 合并 PanelContext | 3-5 改 | +60/-200 | 0.5h |
| 0.2 | PanelContext 单元测试 | 1 新 | ~250 | 1h |
| 0.4 | 等价性测试重建 | 1-2 新 | ~200 | 1h |
| 1.1 | P1 方法 (roc/bias/boll/atr/cci) | 1 改 | ~80 | 1h |
| 2 | technical.py (31 因子) | 1 改 | ~220 | 1.5h |
| 1.2 | P2 方法 (willr/aroon/trix/mass) | 1 改 | ~60 | 0.5h |
| 3 | volume.py (25 因子) | 2 改 | ~80 | 0.5h |
| 4 | momentum.py (24 因子) | 1 改 | ~120 | 1h |
| 5 | candlestick.py (6 因子) | 1 改 | ~40 | 0.5h |
| 1.3 | P3 方法 (ar/br/vr/sharpe/...) | 1 改 | ~180 | 1.5h |
| 6 | price/return/trend (16 因子) | 3 改 | ~80 | 1h |
| 7 | sentiment/money_flow (20 因子) | 2 改 | ~100 | 1h |
| 8 | risk/volatility (21 因子) | 2 改 | ~100 | 1h |
| 3 | DataCube 集成 (远期) | 2-3 改 | ~200 | 3h |
| **合计** | | **~20 文件** | **~1700** | **~14h** |
