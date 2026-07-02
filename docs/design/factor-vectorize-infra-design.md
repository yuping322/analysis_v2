# 因子向量化 — 完整基础设施设计文档（简化版 v2）
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 从 `compute()` 逐 symbol 串行 → `compute_batch()` 面板向量化，覆盖全部因子类型。
>
> **v2 变更**：去掉 DataCube 中间层，PanelContext 直接加载数据源，减少一层抽象。

---

## 0. 现状审计

### 0.1 OHLCV 向量化基础设施（已完成）

| 组件 | 文件 | 行数 | 状态 |
|------|------|------|------|
| `PanelContext` | `factor_batch/_panel_context.py` | 1-585 | 30+ 方法, 线程安全缓存 |
| `factors/_panel_ctx.py` (re-export) | `factors/_panel_ctx.py` | 1-13 | 已合并, 无双份拷贝 |
| `_group_rolling` (numba) | `factor_batch/_group_rolling.py` | 1-1294 | 25 个函数 + fallback |
| `LazyPanelCtx` + batch registry | `factor_batch/_panel_context.py` | 549-585 | set/get/clear |
| `get_or_create_ctx` + `vec_to_wide` | `factors/_vectorize.py` | 1-121 | |
| `compute_factors_batch` (编排) | `factors/base.py` | 930-1054 | |
| 因子的 `compute_batch` 已实现 | `factors/technical.py` | | 22 个因子 |

### 0.2 非 OHLCV 数据源（已就绪但未集成到因子层）

| 数据层 | 数据源 | 现有加载逻辑 | 状态 |
|--------|--------|-------------|------|
| Financial | income/balance/cashflow | `data_cube.py:728` `build_financial_cube()` | 加载逻辑已实现 |
| Valuation | 估值日频 | `data_cube.py:807` `build_valuation_cube()` | 加载逻辑已实现 |
| Broadcast | CPI/PPI/M2/北向/新闻/指数 | `data_cube.py` 多个 builder | 加载逻辑已实现 |
| Events | 股东/质押/解禁等 7 种 | `data_cube.py` 7 个 builder | 加载逻辑已实现 |
| Industry | SW/中信行业 | `data_cube.py:1085` `build_industry_cube()` | 加载逻辑已实现 |
| Analyst | 分析师预测 | `data_cube.py:499` `build_analyst_forecast_cube()` | 加载逻辑已实现 |

**所有数据加载逻辑已存在**，但内嵌在 `data_cube.py` 的 builder 函数中，通过 `DataCubeRegistry` 进程级缓存注册。

### 0.3 v2 简化判定

- **DataCubeRegistry 是多余的缓存层**：PanelContext 已有三级缓存（L1 batch级 / L2 context级 / L3 属性级），再加一个 DataCubeRegistry 徒增复杂度。
- **"merge 再 extract" 是浪费**：原方案先 pd.merge 所有 DataFrame 注入 daily panel，再从 merged 结果 to_numpy()。既然最终都是 ndarray，跳过 merge 直接构建对齐的 ndarray。
- **DataCube builder 是多余的中间层**：加载逻辑（reindex + ffill + broadcast）可以直接放在 PanelContext 的 loader 方法中。

**决定**：去 DataCube 层，数据加载逻辑抽成工具函数 → PanelContext 的 `_load_*` 方法直接产出 ndarray。

---

## 1. 整体架构（v2 简化版）

```
                     compute_factors_batch()
                           │
                           │ 1. 收集所有因子名 → 确定需要哪些数据类型
                           │ 2. set_batch_ctx_builder(lambda: PanelContext(...,
                           │        include_financial=True, include_valuation=True, ...))
                           │
      ┌────────────────────┼────────────────────┐
      ▼                    ▼                    ▼
 因子 A                 因子 B               因子 C
compute_batch()        compute_batch()       compute_batch()
 ctx.close              ctx.fin("roa")       ctx.val("pe")
 ctx.ma(20)             ctx.fin("gpm")       ctx.bcast("cpi")
 vec_to_wide()          vec_to_wide()        vec_to_wide()
      │                    │                    │
      └────────────────────┼────────────────────┘
                           ▼
                 ┌──────────────────────────┐
                 │     PanelContext V2       │ ← 扩展现有类
                 ├──────────────────────────┤
                 │ __init__(daily, count, start_date,              │
                 │          include_financial=False,               │
                 │          include_valuation=False,               │
                 │          include_broadcast=False,               │
                 │          include_events=False,                  │
                 │          include_industry=False,                │
                 │          symbols=None,                          │
                 │          start_dt=None, end_dt=None,            │
                 │          data_source=None)                      │
                 ├──────────────────────────┤
                 │ OHLCV (不变)               │
                 │   ctx.close/high/low/...  │
                 │   ctx.ma()/ema()/rsi()/...│  已有 30+ 方法
                 ├──────────────────────────┤
                 │ Financial (新增)           │
                 │   ctx.fin("net_profit")   │ ← _load_financial → ndarray
                 │   ctx.fin_ttm("revenue")  │
                 │   ctx.fin_yoy("eps")      │
                 ├──────────────────────────┤
                 │ Valuation (新增)           │
                 │   ctx.val("pe_ratio")     │ ← _load_valuation → ndarray
                 ├──────────────────────────┤
                 │ Broadcast (新增)           │
                 │   ctx.bcast("macro_cpi")  │ ← _load_broadcast → ndarray
                 │   ctx.bcast("index_close")│
                 ├──────────────────────────┤
                 │ Events (新增)              │
                 │   ctx.evt("pledge_ratio") │ ← _load_events → ndarray
                 ├──────────────────────────┤
                 │ Industry (新增)            │
                 │   ctx.ind_is("银行")      │ ← _load_industry → ndarray
                 └──────────────────────────┘
```

**关键变化 vs v1**：
- 去掉了 `DataCubeRegistry` 和 `register_standard_data_cubes()`
- 去掉了 "merge DataFrames into daily panel" 步骤
- PanelContext 直接通过 `_load_*` 方法加载数据，产出与 OHLCV 行对齐的 ndarray

---

## 2. 设计决策

### 2.1 数据注入方式：构造时按需加载

**决定**：PanelContext 构造时根据 `include_*` 标志按需加载各类数据，直接产出 ndarray。

```python
class PanelContext:
    def __init__(self, daily, count=None, start_date=None,
                 include_financial=False, include_valuation=False,
                 include_broadcast=False, include_events=False,
                 include_industry=False,
                 symbols=None, start_dt=None, end_dt=None,
                 data_source=None):
        # ... 现有 OHLCV 初始化 ...

        if include_financial:
            self._load_financial(symbols, start_dt, end_dt, data_source)
        if include_valuation:
            self._load_valuation(symbols, start_dt, end_dt, data_source)
        if include_broadcast:
            self._load_broadcast(symbols, start_dt, end_dt, data_source)
        if include_events:
            self._load_events(symbols, start_dt, end_dt, data_source)
        if include_industry:
            self._load_industry(symbols, data_source)
```

### 2.2 数据加载工具函数：抽到独立模块

I/O 密集型加载逻辑（多表 join、pub_date 对齐、ffill）放在 `factor_batch/_data_loaders.py` 中，作为纯函数工具：

```
_data_loaders.py
├── load_financial_columns(symbols, start_dt, end_dt, data_source, fields)
│     → dict[str, np.ndarray]   # 字段名 → 与 OHLCV daily 行对齐的 ndarray
├── load_valuation_columns(symbols, start_dt, end_dt, data_source, fields)
│     → dict[str, np.ndarray]
├── load_broadcast_columns(symbols, start_dt, end_dt, data_source, fields)
│     → dict[str, np.ndarray]
├── load_events_columns(...)
│     → dict[str, np.ndarray]
└── load_industry_columns(...)
      → dict[str, np.ndarray]
```

这些函数返回 **ndarray 字典**，键为字段名（如 `"net_profit"`, `"pe_ratio"`），值为与 OHLCV `daily` DataFrame 行数相同的 ndarray。PanelContext 的 `_load_*` 方法调用这些工具函数，将结果存入 `_fin_cache` / `_val_cache` 等字典。

### 2.3 数据对齐策略（在 loader 函数中完成）

**Financial 数据**（季度发布）：
- 工具函数 `load_financial_columns` 内部：
  1. 批量获取 income/balance/cashflow
  2. 三表 merge（income → `income_*` 前缀，cashflow → `cf_*` 前缀）
  3. 按 `pub_date` 对齐到交易日 → ffill
  4. 索引对齐到 OHLCV daily 的 `(date, symbol)` grid
  5. 返回 ndarray

**Valuation 数据**（日频）：
- 工具函数内部：按交易日 reindex + ffill → 对齐到 daily grid → 返回 ndarray

**Broadcast 数据**（宏观/情绪/新闻/指数）：
- 工具函数内部：日频序列 broadcast 到所有 symbol → 对齐 → 返回 ndarray

**关键**：对齐到 daily grid 后直接返回 ndarray，不做 `pd.merge`。因 daily 的行顺序确定，ndarray 天然与 OHLCV 的 close/high/low 等对齐。

### 2.4 财务算子：ndarray 版本（新增 numba kernel）

现有 `_financial_ops.py` 的 TTM/YoY/QoQ/lag 算子接受 `pd.Series`。PanelContext 提供预计算好的 ndarray，但 `fin_ttm`/`fin_yoy`/`fin_qoq` 需要在 ndarray 级别 per-group 计算。

在 `_group_rolling.py` 中新增 4 个 numba kernel：

```
_decumulate_quarterly(values, gids, ng, report_months, fill_na)
  - Q1 (month=3): 保留原值
  - Q2/Q3/Q4: diff()

_group_rolling_sum_n(values, gids, ng, n_periods, minp)  (TTM)
_group_shift_n(values, gids, ng, n)                        (YoY/QoQ lag)
_group_ratio_change(v1, v2)                                (增长率)
```

这些 kernel 在 `ctx.fin_ttm(name)` 首次调用时触发，结果存入 `_lazy` 缓存。

### 2.5 命名约定

| 访问器 | 数据源 | 示例 | 返回类型 |
|--------|--------|------|---------|
| `ctx.fin(name)` | Financial | `ctx.fin("net_profit")` | `np.ndarray[float]` |
| `ctx.fin_ttm(name)` | Financial TTM | `ctx.fin_ttm("net_profit")` | `np.ndarray[float]` |
| `ctx.fin_yoy(name)` | Financial YoY | `ctx.fin_yoy("revenue")` | `np.ndarray[float]` |
| `ctx.fin_qoq(name)` | Financial QoQ | `ctx.fin_qoq("eps")` | `np.ndarray[float]` |
| `ctx.fin_lag(name, n)` | Financial lag | `ctx.fin_lag("net_profit", 4)` | `np.ndarray[float]` |
| `ctx.val(name)` | Valuation | `ctx.val("pe_ratio")` | `np.ndarray[float]` |
| `ctx.bcast(name)` | Broadcast | `ctx.bcast("macro_cpi")` | `np.ndarray[float]` |
| `ctx.evt(name)` | Events | `ctx.evt("pledge_ratio")` | `np.ndarray[float]` |
| `ctx.ind_is(name)` | Industry | `ctx.ind_is("银行")` | `np.ndarray[bool]` |

---

## 3. 具体代码改动

### 3.1 新文件：`factor_batch/_data_loaders.py`（~350 行）

从 `data_cube.py` 提取数据加载逻辑，改为纯函数工具。核心差异：
- **输入**：symbols, start_dt, end_dt, data_source, fields
- **输入**：daily DataFrame（OHLCV 的 `(date, symbol)` grid，用于对齐）
- **输出**：`dict[str, np.ndarray]` — 字段名 → ndarray，每个 ndarray 与 daily 行数相同

```python
# _data_loaders.py 核心函数签名：

def load_financial_columns(
    symbols: list[str],
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,          # OHLCV daily，提供 (date, symbol) grid
    fields: set[str] | None = None,
    period: str = "quarterly",
    normalize_tables: bool = False,
) -> dict[str, np.ndarray]:
    """加载财务数据，返回 {字段名: ndarray} 字典。"""
    ...

def load_valuation_columns(
    symbols: list[str],
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    fields: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """加载估值数据，返回 {字段名: ndarray} 字典。"""
    ...

def load_broadcast_columns(
    symbols: list[str],
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    include_macro: bool = False,
    include_sentiment: bool = False,
    include_news: bool = False,
    include_index: bool = False,
) -> dict[str, np.ndarray]:
    """加载广播数据（宏观/情绪/新闻/指数），返回 {字段名: ndarray}。"""
    ...

def load_events_columns(...) -> dict[str, np.ndarray]: ...
def load_industry_columns(...) -> dict[str, np.ndarray]: ...
```

**实现要点**：每个 loader 内部复用 `data_cube.py` 现有的数据对齐逻辑（reindex + ffill + broadcast），区别是最终不构建 DataFrame 存入 Registry，而是直接产出 ndarray。

### 3.2 `factor_batch/_panel_context.py` — 核心扩展（+~300 行）

#### 3.2.1 `__init__` 签名变更

```python
# 当前 (line 81):
def __init__(self, daily, count=None, start_date=None):
    self.daily = daily
    self.count = count
    self.start_date = start_date
    self._cache = {}
    self._cache_lock = threading.RLock()
    self._gl = None
    self._close = None; self._high = None; self._low = None
    self._open = None; self._volume = None
    self._amount = None; self._turnover_rate = None

# 改为：
def __init__(self, daily, count=None, start_date=None,
             include_financial=False, include_valuation=False,
             include_broadcast=False, include_events=False,
             include_industry=False,
             symbols=None, start_dt=None, end_dt=None,
             data_source=None):
    # ... 现有 OHLCV 初始化不变 ...

    # ── 新增: 字段级缓存 ──
    self._fin_cache: dict[str, np.ndarray] = {}
    self._val_cache: dict[str, np.ndarray] = {}
    self._bcast_cache: dict[str, np.ndarray] = {}
    self._evt_cache: dict[str, np.ndarray] = {}
    self._ind_cache: dict[str, np.ndarray] = {}

    # ── 新增: 按需加载 ──
    if include_financial and symbols and data_source:
        self._load_financial(symbols, start_dt, end_dt, data_source)
    if include_valuation and symbols and data_source:
        self._load_valuation(symbols, start_dt, end_dt, data_source)
    if include_broadcast and symbols and data_source:
        self._load_broadcast(symbols, start_dt, end_dt, data_source)
    if include_events and symbols and data_source:
        self._load_events(symbols, start_dt, end_dt, data_source)
    if include_industry and symbols and data_source:
        self._load_industry(symbols, data_source)
```

#### 3.2.2 `_load_*` 私有方法

```python
def _load_financial(self, symbols, start_dt, end_dt, data_source):
    """调用 _data_loaders.load_financial_columns，存入 _fin_cache。"""
    from ._data_loaders import load_financial_columns
    financials = load_financial_columns(
        symbols, start_dt, end_dt, data_source,
        daily_ref=self.daily,
        period="quarterly",
        normalize_tables=True,
    )
    self._fin_cache = financials  # {字段名: ndarray}

def _load_valuation(self, symbols, start_dt, end_dt, data_source):
    from ._data_loaders import load_valuation_columns
    self._val_cache = load_valuation_columns(
        symbols, start_dt, end_dt, data_source, daily_ref=self.daily)

def _load_broadcast(self, symbols, start_dt, end_dt, data_source):
    from ._data_loaders import load_broadcast_columns
    self._bcast_cache = load_broadcast_columns(
        symbols, start_dt, end_dt, data_source, daily_ref=self.daily,
        include_macro=True, include_sentiment=True,
        include_news=True, include_index=True)

def _load_events(self, symbols, start_dt, end_dt, data_source):
    from ._data_loaders import load_events_columns
    self._evt_cache = load_events_columns(
        symbols, start_dt, end_dt, data_source, daily_ref=self.daily)

def _load_industry(self, symbols, data_source):
    from ._data_loaders import load_industry_columns
    self._ind_cache = load_industry_columns(
        symbols, data_source, daily_ref=self.daily)
```

#### 3.2.3 字段访问器

```python
def fin(self, name: str) -> np.ndarray:
    """Financial 字段（季度累计值，已 ffill 对齐交易日）。
    示例: ctx.fin("net_profit"), ctx.fin("total_assets")
    """
    if name in self._fin_cache:
        return self._fin_cache[name]
    n = len(self.daily)
    return np.full(n, np.nan, dtype=float)

def fin_ttm(self, name: str) -> np.ndarray:
    """TTM 值（滚动四季度去累计后求和）。"""
    return self._lazy(f"fin_ttm_{name}",
        lambda: _compute_ttm(self.fin(name), self.gl, self._report_months))

def fin_yoy(self, name: str) -> np.ndarray:
    return self._lazy(f"fin_yoy_{name}",
        lambda: _compute_yoy(self.fin(name), self.gl, self._report_months))

def fin_qoq(self, name: str) -> np.ndarray:
    return self._lazy(f"fin_qoq_{name}",
        lambda: _compute_qoq(self.fin(name), self.gl, self._report_months))

def fin_lag(self, name: str, n: int = 1) -> np.ndarray:
    return self._lazy(f"fin_lag{n}_{name}",
        lambda: _compute_lag(self.fin(name), self.gl, self._report_months, n))

def val(self, name: str) -> np.ndarray:
    if name in self._val_cache:
        return self._val_cache[name]
    n = len(self.daily)
    return np.full(n, np.nan, dtype=float)

def bcast(self, name: str) -> np.ndarray:
    if name in self._bcast_cache:
        return self._bcast_cache[name]
    n = len(self.daily)
    return np.full(n, np.nan, dtype=float)

def evt(self, name: str) -> np.ndarray:
    if name in self._evt_cache:
        return self._evt_cache[name]
    n = len(self.daily)
    return np.full(n, np.nan, dtype=float)

def ind_is(self, name: str) -> np.ndarray:
    key = f"ind_{name}"
    if key in self._ind_cache:
        return self._ind_cache[key]
    n = len(self.daily)
    return np.full(n, False, dtype=bool)
```

### 3.3 `factor_batch/_group_rolling.py` — 新增财务 kernel（+~120 行）

```python
@njit(cache=True)
def _decumulate_quarterly(values, gids, ng, report_months, fill_na=np.nan):
    """季度累计值 → 单季值。
    Q1 (month=3): 保留原值
    Q2 (month=6): diff(current, prev)
    Q3/Q4: 同理
    """
    ...

@njit(cache=True)
def _group_rolling_sum_n(values, gids, ng, n_periods, minp):
    """Per-group rolling sum of exactly n_periods valid observations."""

@njit(cache=True)
def _group_shift_n(values, gids, ng, n):
    """Per-group shift by n positions, fill NaN."""

@njit(cache=True)
def _group_ratio_change(v1, v2):
    """(v1 - v2) / |v2|, safe against zero division."""
```

### 3.4 `factor_batch/_financial_ops.py` — 新增 ndarray 算子（+~80 行）

```python
def ttm_ndarray(values, gl, report_months, fill_na=np.nan):
    """TTM rolling 4Q sum for flat ndarray + group labels."""
    from ._group_rolling import _decumulate_quarterly, _group_rolling_sum_n
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    return _group_rolling_sum_n(decum, gl, ng, 4, 4)

def yoy_ndarray(values, gl, report_months, fill_na=np.nan): ...
def qoq_ndarray(values, gl, report_months, fill_na=np.nan): ...
def lag_ndarray(values, gl, n, fill_na=np.nan): ...
```

### 3.5 `factors/base.py` — `compute_factors_batch` 扩展（+~80 行）

```python
@classmethod
def _build_shared_panel_ctx(
    cls, symbols, start_date, end_date, max_min_history,
    include_financial=False, include_valuation=False,
    include_broadcast=False, include_events=False,
    include_industry=False,
    count=None,
):
    """构建共享 PanelContext。
    
    与现有实现的区别：接受 include_* 标志，传递给 PanelContext 构造器。
    """
    # ... 现有 OHLCV 加载逻辑不变 ...

    return PanelContext(
        panel, count=count, start_date=start_date,
        include_financial=include_financial,
        include_valuation=include_valuation,
        include_broadcast=include_broadcast,
        include_events=include_events,
        include_industry=include_industry,
        symbols=symbols,
        start_dt=pd.Timestamp(start_date) if start_date else None,
        end_dt=pd.Timestamp(end_date) if end_date else None,
        data_source=ds,
    )
```

**`compute_factors_batch` 改动**：

```python
# 在 set_batch_ctx_builder 之前新增：

# 0. 收集需要的 DataCube types（根据因子 category）
need_financial = False
need_valuation = False
need_broadcast = False
need_events = False
need_industry = False

for name in names:
    factor = cls.get(name)
    cat = factor.category or ""
    if cat in ("financials", "style_quality", "style_growth", "guosheng"):
        need_financial = True
    if cat in ("style_value", "guosheng", "financials", "barra"):
        need_valuation = True
    if cat in ("barra", "macro", "sentiment", "news"):
        need_broadcast = True
    if cat in ("events", "northbound"):
        need_events = True
    if cat in ("industry",):
        need_industry = True

# 1. 注册共享 PanelContext builder
if _needs_panel_ctx:
    set_batch_ctx_builder(
        lambda: cls._build_shared_panel_ctx(
            symbols, start_date, end_date, max_min_history,
            include_financial=need_financial,
            include_valuation=need_valuation,
            include_broadcast=need_broadcast,
            include_events=need_events,
            include_industry=need_industry,
            count=kwargs.get("count"),
        )
    )
```

### 3.6 `factor_batch/data_cube.py` — 标记 deprecated

- 现有 builder 函数逻辑已提取到 `_data_loaders.py`
- 添加 `warnings.warn("data_cube is deprecated, use _data_loaders instead")` 
- 保留文件以保持向后兼容（如果有外部引用）
- 后续可逐步移除

---

## 4. 因子迁移模式（不变，仅 ctx 访问路径统一）

### 4.1 估值因子 — `ctx.val()`

```python
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                             self.data_source, self.min_history, **kwargs)
    mc = ctx.val("market_cap")
    result = np.where(ctx.close != 0, mc / ctx.close, 0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 4.2 财务因子 — `ctx.fin()` + 算子

```python
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                             self.data_source, self.min_history, **kwargs)
    np_ttm = ctx.fin_ttm("net_profit")
    equity = ctx.fin("total_equity")
    result = np.where(equity != 0, np_ttm / equity, 0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 4.3 Barra/宏观 — `ctx.bcast()`

```python
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(...)
    idx_close = ctx.bcast("index_close")
    ...
```

---

## 5. 字段映射总表

与 v1 相同，详见原文档 §5（Financial/Valuation/Broadcast/Events 字段索引），此处省略。

---

## 6. 执行计划

### Phase 0：现有基础设施补全（2-3h，不变）

| 任务 | 文件 | 改动量 |
|------|------|--------|
| 0.1 PanelContext 方法测试补齐 | `tests/test_migration_equivalence.py` | +400 行 |
| 0.2 `_group_rolling` 单元测试 | `tests/test_group_rolling.py`（新） | +250 行 |
| 0.3 `vec_to_wide`/`get_or_create_ctx` 测试 | 合并到 0.1 | +50 行 |

### Phase 1：数据加载 → PanelContext 集成（6-8h）

| 任务 | 文件 | 改动量 | 说明 |
|------|------|--------|------|
| 1.1 新增 `_data_loaders.py` | `factor_batch/_data_loaders.py`（新） | ~350 行 | 从 data_cube.py 提取加载逻辑 |
| 1.2 `_group_rolling.py` 新增财务 kernel | `factor_batch/_group_rolling.py` | +120 行 | numba kernel |
| 1.3 `_panel_context.py` 新增 `_load_*` + 访问器 | `factor_batch/_panel_context.py` | +300 行 | fin/val/bcast/evt/ind |
| 1.4 `_financial_ops.py` 新增 ndarray 算子 | `factor_batch/_financial_ops.py` | +80 行 | ttm_ndarray 等 |
| 1.5 `base.py` 扩展 `_build_shared_panel_ctx` | `factors/base.py` | +80 行 | include_* 参数传递 |
| 1.6 `base.py` 扩展 `compute_factors_batch` | `factors/base.py` | +60 行 | 按 category 判断 |
| 1.7 集成测试 | `tests/test_panel_context_data.py`（新） | +250 行 | 数据加载正确性 |

### Phase 2：OHLCV 因子迁移（~3h，不变）

### Phase 3：非 OHLCV 因子迁移（分批，与 v1 相同）

| 批次 | 因子类型 | 依赖 | 因子数 |
|------|---------|------|--------|
| 3.1 | `style_value.py` | `ctx.val()` | ~11 |
| 3.2 | `style_quality.py` | `ctx.fin()` + `ctx.val()` | ~71 |
| 3.3 | `style_growth.py` | `ctx.fin()` + `ctx.val()` | ~3 |
| 3.4 | `financials.py` | `ctx.fin()` + `ctx.fin_ttm()` + `ctx.val()` | ~88 |
| 3.5 | `guosheng.py` | `ctx.fin()` + `ctx.val()` | ~50 |
| 3.6 | `barra.py` | `ctx.bcast("index_close")` + `ctx.fin()` + `ctx.val()` | 13 |
| 3.7 | 事件/北向/宏观/新闻 | `ctx.evt()` + `ctx.bcast()` | ~35 |

---

## 7. 文件索引（v2）

| 文件 | 当前行 | 估计最终行 | 改动类型 |
|------|--------|-----------|---------|
| **`factor_batch/_data_loaders.py`** | 0 (新) | ~350 | **全新**：数据加载工具函数 |
| `factor_batch/_panel_context.py` | 585 | ~885 | 扩展：`_load_*` + 访问器 |
| `factor_batch/_group_rolling.py` | 1294 | ~1414 | 新增：财务 kernel |
| `factor_batch/_financial_ops.py` | 100 | ~180 | 新增：ndarray 算子 |
| `factors/base.py` | 1289 | ~1429 | 扩展：`_build_*` + `compute_factors_batch` |
| `factor_batch/data_cube.py` | 1171 | 1171 | **标记 deprecated** |
| `factors/_panel_ctx.py` | 13 | 13 | 不变（re-export） |
| `factors/_vectorize.py` | 121 | 121 | 不变 |
| `tests/test_panel_context_data.py` | 0 (新) | ~250 | **全新**：数据加载集成测试 |
| `tests/test_migration_equivalence.py` | 140 | ~540 | 新增 22 个方法测试 |

---

## 8. 与 v1 方案的差异总结

| 方面 | v1（旧方案） | v2（简化方案） |
|------|-------------|---------------|
| 数据加载 | DataCube builder → DataCubeRegistry → PanelContext 读取 | PanelContext 直接通过 `_load_*` 加载 |
| 缓存 | 三级缓存 + DataCubeRegistry（四级） | 三级缓存（去掉 DataCubeRegistry） |
| 数据注入 | pd.merge 注入 daily panel → to_numpy 提取 | loader 直接产出与 daily 行对齐的 ndarray |
| 文件数 | 4 个文件改动 | 5 个文件改动 + 1 个新文件 |
| 代码量 | ~900 行新增 | ~990 行新增（含工具函数独立文件） |
| 改动文件 | _panel_context, _group_rolling, _financial_ops, base | 同上 + _data_loaders（新）, data_cube（deprecated） |
| 数据加载复用 | builder 函数绑在 DataCubeRegistry 上 | loader 函数是纯函数，无副作用 |

---
## 关联文档

- **迁移方案**（已归档）: `docs/archive/factor-vectorize-migration-plan.md`
- **并行执行方案**（已归档）: `docs/archive/factor-vectorize-parallel-migration-plan.md`
- **合并说明**: 上述两份文档的实质内容已分散到各 git commit 中自动落地，不再维护独立版本。
