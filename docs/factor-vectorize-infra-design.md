# 因子向量化 — 完整基础设施设计文档

> 从 `compute()` 逐 symbol 串行 → `compute_batch()` 面板向量化，覆盖全部因子类型。

---

## 0. 现状审计

### 0.1 OHLCV 向量化基础设施（已完成）

| 组件 | 文件 | 行数 | 状态 |
|------|------|------|------|
| `PanelContext` | `factor_batch/_panel_context.py` | 1-560 | ✅ 30+ 方法, 线程安全缓存 |
| `factors/_panel_ctx.py` (re-export) | `factors/_panel_ctx.py` | 1-11 | ✅ 已合并, 无双份拷贝 |
| `_group_rolling` (numba) | `factor_batch/_group_rolling.py` | 1-1294 | ✅ 25 个函数 + fallback |
| `LazyPanelCtx` + batch registry | `factor_batch/_panel_context.py` | 524-560 | ✅ set/get/clear |
| `get_or_create_ctx` + `vec_to_wide` | `factors/_vectorize.py` | 1-121 | ✅ |
| `compute_factors_batch` (编排) | `factors/base.py` | 888-1004 | ✅ |
| 迁移等价性测试 | `tests/test_migration_equivalence.py` | 1-140 | ⚠️ 仅覆盖 8/30 方法 |
| 因子的 `compute_batch` 已实现 | `factors/technical.py` | | ✅ 22 个因子 |

### 0.2 DataCube 层（已就绪但未集成到因子层）

| Layer | 数据源 | Builder 函数 | Registry Key | 状态 |
|-------|--------|-------------|-------------|------|
| A-OHLCV | parquet 行情 | `build_ohlcv_cube()` | `"ohlcv\|start\|end\|qfq"` | ✅ |
| B-Financial | income/balance/cashflow | `build_financial_cube()` | `"financial\|start\|end\|quarterly"` | ✅ |
| C-Valuation | 估值日频 | `build_valuation_cube()` | `"valuation\|start\|end\|"` | ✅ |
| D-Macro | CPI/PPI/M2 等 | `build_market_macro_broadcast_cube()` | `"market\|start\|end\|macro_bundle"` | ✅ |
| D-Sentiment | 北向资金 | `build_sentiment_north_money_cube()` | `"sentiment\|start\|end\|north_money"` | ✅ |
| D-News | 新闻情绪 | `build_news_cube()` | `"news\|start\|end\|daily"` | ✅ |
| D-Index | 沪深300/上证 | `build_index_cube()` | `"index\|start\|end\|daily"` | ✅ |
| D-NorthHoldings | 个股北向持仓 | `build_north_holdings_cube()` | `"sentiment\|start\|end\|holdings"` | ✅ |
| D-Events (7种) | 股东/质押/解禁等 | 7 个 builder | `"events\|start\|end\|{type}"` | ✅ |
| D-Analyst | 分析师预测 | `build_analyst_forecast_cube()` | `"analyst\|start\|end\|forecast"` | ✅ |
| D-Industry | SW/中信行业 | `build_industry_cube()` | `"industry\|start\|end\|sw_l1"` | ✅ |
| `DataCubeRegistry` | 进程级缓存 | `register()`/`get()`/`clear()` | key=`"source\|start\|end\|subkey"` | ✅ |

**所有 DataCube builder 已实现，`DataCubeRegistry` 已可用。唯一缺失的是 PanelContext 不暴露这些数据。**

### 0.3 判定

- **OHLCV 因子**（~143 个）：基础设施完整，因子直接写 `compute_batch` 即可。
- **非 OHLCV 因子**（~240+ 个）：DataCube 层已就绪，缺失的是 PanelContext 与其的集成层。

---

## 1. 整体架构（新增部分）

```
                        compute_factors_batch()
                              │
                              │ 1. 收集所有因子名 → 确定需要哪些 DataCube types
                              │ 2. register_standard_data_cubes(...) → 注册到 DataCubeRegistry
                              │ 3. set_batch_ctx_builder(lambda ctx)  ← 改为传已加载 cubes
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
                    │ OHLCV (不变)               │
                    │   ctx.close/high/low/...  │
                    │   ctx.ma()/ema()/rsi()/...│  已有
                    ├──────────────────────────┤
                    │ Financial (新增)           │
                    │   ctx.fin("net_profit")   │ ← 新增: 按 report_date ffill 对齐
                    │   ctx.fin_ttm("revenue")  │
                    │   ctx.fin_yoy("eps")      │
                    ├──────────────────────────┤
                    │ Valuation (新增)           │
                    │   ctx.val("pe_ratio")     │ ← 新增: 日频 ffill
                    │   ctx.val("market_cap")   │
                    ├──────────────────────────┤
                    │ Broadcast (新增)           │
                    │   ctx.bcast("macro_cpi")  │ ← 新增: macro/sentiment/news/index
                    │   ctx.bcast("index_close")│
                    ├──────────────────────────┤
                    │ Events (新增)              │
                    │   ctx.evt("num_shrhldrs") │ ← 新增
                    ├──────────────────────────┤
                    │ Industry (新增)            │
                    │   ctx.ind("sw_l1")        │ ← 新增: one-hot
                    └──────────────────────────┘
```

## 2. 设计决策

### 2.1 数据注入方式：预加载，不延迟

**决定**：DataCube 数据在 `compute_factors_batch` 入口处预加载，通过 PanelContext 构造函数注入。

**理由**：
- 财务数据加载是 I/O 密集操作（多表 join + ffill），不适合延迟
- 同一批次内所有因子共享数据，预加载一次即可
- 与现有 LazyPanelCtx 设计一致：builder 回调中构建完整 PanelContext

**实现**：
```python
# compute_factors_batch 中：
# 原:
set_batch_ctx_builder(lambda: cls._build_shared_panel_ctx(symbols, ...))

# 改为：
set_batch_ctx_builder(lambda: cls._build_shared_panel_ctx_v2(
    symbols, start_date, end_date, max_min_history,
    financial_cube=DataCubeRegistry.get("financial|...|quarterly"),
    valuation_cube=DataCubeRegistry.get("valuation|...|"),
    broadcast_cubes={...},   # macro/sentiment/news/index 合并
    events_cubes={...},
    industry_cube=...,
    ...
))
```

### 2.2 数据对齐策略

**Financial 数据**（季度发布）：
- DataCube builder 已做 `pub_date` → `trading_date` reindex + ffill
- 注入 PanelContext 时 `pd.merge` 到 `daily` 面板（left join on `["date", "symbol"]`）
- 合并后的列直接作为 lazy ndarray 属性访问

**Valuation 数据**（日频，但某些日缺失）：
- DataCube builder 已做 trading_date reindex + ffill
- 同样 `pd.merge` 注入

**Broadcast 数据**（macro/sentiment/news/index：全局广播）：
- DataCube builder 已输出 `(date, symbol, value)` —— 所有 symbol 行值相同
- 同样 `pd.merge` 注入（内存开销可接受，因广播值在 merge 后复用相同列）

**Events 数据**（per-stock, sparse）：
- 同样 `pd.merge` 注入
- 因子层用 `np.where` + `np.isnan` 处理缺失值

**Industry 数据**（one-hot，少量列）：
- `pd.merge` 注入

**关键**：所有 DataCube 数据在 PanelContext 构造时做**一次性 merge**，后续因子访问均为 ndarray 读值，无 pandas 开销。

### 2.3 财务算子：提供 ndarray 版本（per-group）

现有 `_financial_ops.py` 的 TTM/YoY/QoQ/lag 算子接受 `pd.Series`（按 report_date 排序）。PanelContext 提供 **预计算好的 ndarray** 版本：

```python
# ctx.fin("net_profit")     → 原始季度累计值 ndarray（已 ffill 对齐交易日）
# ctx.fin_ttm("net_profit") → TTM 值 ndarray（预计算的 rolling 4Q sum）
# ctx.fin_yoy("net_profit") → YoY 增长率 ndarray
# ctx.fin_qoq("net_profit") → QoQ 增长率 ndarray
```

**实现策略**：`fin_ttm`/`fin_yoy`/`fin_qoq` 在首次访问时计算，使用 `_lazy` 缓存。

在 ndarray 级别计算 per-group 的 decumulation + rolling sum 需要以下新 numba kernel：

```
_decumulate_quarterly(values, gids, ng, dates) → ndarray
  - Q1 (month=3): 保留原值
  - Q2/Q3/Q4: diff()
_rolling_sum_4(values, gids, ng) → ndarray   (TTM)
_shift_4(values, gids, ng) → ndarray          (YoY lag)
_shift_1(values, gids, ng) → ndarray          (QoQ lag)
```

这些在 `_group_rolling.py` 中新增约 80 行。

### 2.4 命名约定

| 访问器 | 数据源 | 示例 | 返回类型 |
|--------|--------|------|---------|
| `ctx.fin(name)` | Financial Layer B | `ctx.fin("net_profit")` | `np.ndarray[float]` |
| `ctx.fin_ttm(name)` | Financial TTM | `ctx.fin_ttm("net_profit")` | `np.ndarray[float]` |
| `ctx.fin_yoy(name)` | Financial YoY | `ctx.fin_yoy("revenue")` | `np.ndarray[float]` |
| `ctx.fin_qoq(name)` | Financial QoQ | `ctx.fin_qoq("eps")` | `np.ndarray[float]` |
| `ctx.fin_lag(name, n)` | Financial lag 单季 | `ctx.fin_lag("net_profit", 4)` | `np.ndarray[float]` |
| `ctx.val(name)` | Valuation Layer C | `ctx.val("pe_ratio")` | `np.ndarray[float]` |
| `ctx.bcast(name)` | Broadcast Layer D | `ctx.bcast("macro_cpi")` | `np.ndarray[float]` |
| `ctx.evt(name)` | Events Layer D | `ctx.evt("num_shareholders")` | `np.ndarray[float]` |
| `ctx.ind_sw_l1()` / ... | Industry | `ctx.ind_is("银行")` | `np.ndarray[bool]` |

---

## 3. 具体代码改动

### 3.1 `factor_batch/_panel_context.py` — 核心扩展

#### 3.1.1 `__init__` 签名变更

```python
# 当前 (line 61-69):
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
             financial_df=None, valuation_df=None,
             broadcast_df=None, events_df=None,
             industry_df=None, report_dates=None):
    self.daily = daily
    self.count = count
    self.start_date = start_date
    self._cache = {}
    self._cache_lock = threading.RLock()
    self._gl = None
    self._close = None; self._high = None; self._low = None
    self._open = None; self._volume = None
    self._amount = None; self._turnover_rate = None

    # ── 新增: DataCube DataFrames ──
    self._financial_df = financial_df
    self._valuation_df = valuation_df
    self._broadcast_df = broadcast_df
    self._events_df = events_df
    self._industry_df = industry_df
    # report_dates: 与 financial_df 行对齐的日期 ndarray（含月份信息）
    self._report_dates = report_dates

    # ── 新增: 字段级 lazy 缓存 ──
    self._fin_cache: dict[str, np.ndarray] = {}
    self._val_cache: dict[str, np.ndarray] = {}
    self._bcast_cache: dict[str, np.ndarray] = {}
    self._evt_cache: dict[str, np.ndarray] = {}
    self._ind_cache: dict[str, np.ndarray] = {}
```

#### 3.1.2 Financial 字段访问器

```python
# ──── 新增在 line ~490 之后 ────

def _get_data_column(self, df, col_name, fallback=0.0):
    """从注入的 DataFrame 提取列，缺失时返回 fallback。"""
    if df is None or col_name not in df.columns:
        n = len(self.daily)
        return np.full(n, fallback, dtype=float)
    return df[col_name].to_numpy(dtype=float)

def fin(self, name: str) -> np.ndarray:
    """Financial 字段（季度累计值，已 ffill 对齐交易日）。

    示例: ctx.fin("net_profit"), ctx.fin("total_assets"), ctx.fin("operating_revenue")
    """
    key = f"fin_{name}"
    if key not in self._fin_cache:
        self._fin_cache[key] = self._get_data_column(self._financial_df, name, np.nan)
    return self._fin_cache[key]

def fin_ttm(self, name: str) -> np.ndarray:
    """Financial 字段的 TTM 值（滚动四季度去累计后求和）。"""
    return self._lazy(
        f"fin_ttm_{name}",
        lambda: _compute_ttm(self.fin(name), self.gl, self._report_dates),
    )

def fin_yoy(self, name: str) -> np.ndarray:
    """Financial 字段的 YoY 增长率（去累计后当前季 vs 4 季前）。"""
    return self._lazy(
        f"fin_yoy_{name}",
        lambda: _compute_yoy(self.fin(name), self.gl, self._report_dates),
    )

def fin_qoq(self, name: str) -> np.ndarray:
    """Financial 字段的 QoQ 增长率。"""
    return self._lazy(
        f"fin_qoq_{name}",
        lambda: _compute_qoq(self.fin(name), self.gl, self._report_dates),
    )

def fin_lag(self, name: str, n: int = 1) -> np.ndarray:
    """Financial 字段的 lag N 季去累计值。"""
    return self._lazy(
        f"fin_lag{n}_{name}",
        lambda: _compute_lag(self.fin(name), self.gl, self._report_dates, n),
    )
```

#### 3.1.3 Valuation 字段访问器

```python
def val(self, name: str) -> np.ndarray:
    """Valuation 估值字段（日频，已 ffill 对齐交易日期）。

    示例: ctx.val("pe_ratio"), ctx.val("market_cap"), ctx.val("pb_ratio")
    """
    key = f"val_{name}"
    if key not in self._val_cache:
        self._val_cache[key] = self._get_data_column(self._valuation_df, name, np.nan)
    return self._val_cache[key]
```

#### 3.1.4 Broadcast 字段访问器

```python
def bcast(self, name: str) -> np.ndarray:
    """广播数据字段（macro/sentiment/news/index 合并到一张 wide 表）。

    示例: ctx.bcast("macro_cpi"), ctx.bcast("index_close"),
          ctx.bcast("news_sentiment_score")
    """
    key = f"bcast_{name}"
    if key not in self._bcast_cache:
        self._bcast_cache[key] = self._get_data_column(self._broadcast_df, name, np.nan)
    return self._bcast_cache[key]
```

#### 3.1.5 Events 字段访问器

```python
def evt(self, name: str) -> np.ndarray:
    """事件数据字段。

    示例: ctx.evt("events_num_shareholders_change"),
          ctx.evt("events_total_pledge_ratio")
    """
    key = f"evt_{name}"
    if key not in self._evt_cache:
        self._evt_cache[key] = self._get_data_column(self._events_df, name, np.nan)
    return self._evt_cache[key]
```

#### 3.1.6 Industry 访问器

```python
def ind_is(self, name: str) -> np.ndarray:
    """判断是否为某行业（one-hot 布尔数组）。

    示例: ctx.ind_is("银行"), ctx.ind_is("食品饮料")
    """
    col = f"industry_{name}"
    key = f"ind_{col}"
    if key not in self._ind_cache:
        val = self._get_data_column(self._industry_df, col, 0.0)
        self._ind_cache[key] = (val > 0.5).astype(bool)
    return self._ind_cache[key]

def ind_name(self) -> np.ndarray:
    """行业名称（字符串数组）。"""
    return self._get_data_column(self._industry_df, "industry_name", "")
```

### 3.2 `factor_batch/_group_rolling.py` — 新增财务算子 kernel

```python
# 新增 4 个 numba kernel 函数：

@njit(cache=True)
def _decumulate_quarterly(values, gids, ng, report_months, fill_na):
    """季度累计值 → 单季值。
    Q1 (month=3): 本身即为 Q1，不 decumulate
    Q2 (month=6): Q2_single = Q2_cum - Q1_cum
    Q3 (month=9): Q3_single = Q3_cum - Q2_cum
    Q4 (month=12): Q4_single = Q4_cum - Q3_cum
    """
    n = len(values)
    result = np.full(n, fill_na)
    g_start = 0
    for g in range(ng):
        g_end = n if g == ng - 1 else g_start + 1
        while g_end < n and gids[g_end] == g:
            g_end += 1
        prev_val = np.nan
        prev_month = 0
        for i in range(g_start, g_end):
            v = values[i]
            m = report_months[i]
            if np.isnan(v):
                result[i] = np.nan
                prev_val = np.nan
            elif m == 3:
                result[i] = v
                prev_val = v
            else:
                if not np.isnan(prev_val):
                    result[i] = v - prev_val
                prev_val = v
            prev_month = m
        g_start = g_end
    return result

@njit(cache=True)
def _group_rolling_sum_n(values, gids, ng, n_periods, minp):
    """Per-group rolling sum of exactly n_periods valid observations."""
    # 简化：对 decumulated 值做 sliding window sum
    ...

@njit(cache=True)
def _group_shift_n(values, gids, ng, n):
    """Per-group shift by n positions (forward fill with NaN)."""
    ...

@njit(cache=True)
def _group_ratio_change(v1, v2):
    """(v1 - v2) / |v2|, safe against zero division."""
    ...
```

**预估新增代码量**：~120 行（kernel）+ ~60 行（公共 wrapper）。

### 3.3 `factors/base.py` — `compute_factors_batch` 扩展

```python
# 在 _build_shared_panel_ctx 之后新增 _build_shared_panel_ctx_v2：

@classmethod
def _build_shared_panel_ctx_v2(
    cls,
    symbols, start_date, end_date, max_min_history,
    financial_cube=None, valuation_cube=None,
    broadcast_df=None, events_df=None,
    industry_df=None, report_dates=None,
    **kwargs,
):
    """构建带 DataCube 的 PanelContext。"""
    # 1. 先构建 base daily panel（与原 _build_shared_panel_ctx 一致）
    from ..data.abstract_data_source import DataSourceContext
    from ._panel_ctx import PanelContext

    ds = DataSourceContext.get_data_source()
    # ... 与现有一致的 OHLCV 加载逻辑

    # 2. 用 pd.merge 注入 DataCube 列
    if financial_cube is not None and not financial_cube.empty:
        panel = panel.merge(financial_cube, on=["date", "symbol"], how="left")
    if valuation_cube is not None and not valuation_cube.empty:
        panel = panel.merge(valuation_cube, on=["date", "symbol"], how="left")
    if broadcast_df is not None and not broadcast_df.empty:
        panel = panel.merge(broadcast_df, on=["date", "symbol"], how="left")
    if events_df is not None and not events_df.empty:
        panel = panel.merge(events_df, on=["date", "symbol"], how="left")
    if industry_df is not None and not industry_df.empty:
        panel = panel.merge(industry_df, on=["date", "symbol"], how="left")

    return PanelContext(
        panel, count=count, start_date=start_date,
        # 额外 DataFrames（用于 extract 列时做 ndarray）
        financial_df=financial_cube,
        valuation_df=valuation_cube,
        broadcast_df=broadcast_df,
        events_df=events_df,
        industry_df=industry_df,
        report_dates=report_dates,
    )
```

**`compute_factors_batch` 改动**：

```python
# 在 set_batch_ctx_builder 之前新增：

# 0. 收集需要的 DataCube types（根据因子类别）
need_financial = False
need_valuation = False
need_broadcast = False   # macro/sentiment/news/index 合并
need_events = False
need_industry = False

for name in names:
    factor = cls.get(name)
    cat = factor.category or ""
    if cat in ("financials", "style_quality", "style_growth", "guosheng"):
        need_financial = True
    if cat in ("style_value", "guosheng", "financials", "barra"):
        need_valuation = True
    if cat in ("barra",):
        need_broadcast = True  # index
    if cat in ("macro", "sentiment", "news"):
        need_broadcast = True
    if cat in ("events", "northbound"):
        need_events = True
    if cat in ("industry",):
        need_industry = True

# 1. 注册需要的 DataCubes
if need_financial or need_valuation or need_broadcast or need_events or need_industry:
    from ..factor_batch.data_cube import register_standard_data_cubes
    from ..factor_batch.data_cube import DataCubeRegistry
    trading_dates = _get_trading_dates(data_dir, start_date, end_date)
    register_standard_data_cubes(
        symbols=symbols, trading_dates=trading_dates,
        start_date=start_date, end_date=end_date,
        data_source=_main_ds,
        populate_financial=need_financial,
        populate_valuation=need_valuation,
        populate_market=need_broadcast,
        populate_sentiment=need_broadcast,
        populate_industry=need_industry,
        data_dir=data_dir,
    )

# 2. 构建 PanelContext
financial_cube = DataCubeRegistry.get("financial|...|quarterly") if need_financial else None
valuation_cube = DataCubeRegistry.get("valuation|...|") if need_valuation else None
# 合并 broadcast: macro + sentiment + news + index → 一张 wide 表
broadcast_df = _merge_broadcast_cubes(...) if need_broadcast else None
events_df = _merge_events_cubes(...) if need_events else None
industry_df = DataCubeRegistry.get("industry|...|sw_l1") if need_industry else None

set_batch_ctx_builder(
    lambda: cls._build_shared_panel_ctx_v2(
        symbols, start_date, end_date, max_min_history,
        financial_cube=financial_cube,
        valuation_cube=valuation_cube,
        broadcast_df=broadcast_df,
        events_df=events_df,
        industry_df=industry_df,
        report_dates=report_dates,
        count=kwargs.get("count"),
    )
)
```

### 3.4 `factor_batch/_financial_ops.py` — 新增 ndarray 算子

```python
# 新增 4 个 ndarray 函数（现有 pd.Series 版本保留不变）

def ttm_ndarray(values, gl, report_months, fill_na=np.nan):
    """TTM rolling 4Q sum for flat ndarray + group labels."""
    # 1. decumulate
    decum = _decumulate_quarterly(values, gl_numba, ng, report_months, fill_na)
    # 2. rolling sum of 4 periods (per group)
    return _group_rolling_sum_n(decum, gl_numba, ng, 4, 4)

def yoy_ndarray(values, gl, report_months, fill_na=np.nan):
    """YoY growth rate for flat ndarray + group labels."""
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    lag_4 = _group_shift_n(decum, gl, ng, 4)
    return _group_ratio_change(decum, lag_4)

def qoq_ndarray(values, gl, report_months, fill_na=np.nan):
    """QoQ growth rate."""
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    lag_1 = _group_shift_n(decum, gl, ng, 1)
    return _group_ratio_change(decum, lag_1)

def lag_ndarray(values, gl, n, fill_na=np.nan):
    """Lag N periods of decumulated values."""
    decum = _decumulate_quarterly(values, gl, ng, report_months, fill_na)
    return _group_shift_n(decum, gl, ng, n)
```

---

## 4. 因子迁移模式

### 4.1 OHLCV 因子 — 四种模式（不变）

| 模式 | 示例 | 代码行 |
|------|------|--------|
| **A**: `ctx.method()` | RSI, CCI, TRIX | ~5 |
| **B**: numpy 元素级 | candlestick 全部 | ~8 |
| **C**: 组合 ctx + numpy | Price1m, BearPower | ~10 |
| **D**: 直接 `_group_rolling` | VOL, VSTD, VROC | ~12 |

### 4.2 估值因子 — `ctx.val()`

```python
# 迁移前（financials.py）：
def compute(self, symbol, end_date=None, **kwargs):
    df = self.data_source.get_valuation(symbol, end_date=end_date)
    val = self.data_source.get_stock_daily(symbol, ...)
    market_cap = df["market_cap"]
    close = val["close"]
    return market_cap / close  # 或其他计算

# 迁移后：
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                             self.data_source, self.min_history, **kwargs)
    mc = ctx.val("market_cap")
    result = np.where(ctx.close != 0, mc / ctx.close, 0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 4.3 财务因子 — `ctx.fin()` + 算子

```python
# 迁移前：
def compute(self, symbol, end_date=None, **kwargs):
    fin = self.data_source.get_financial(symbol, table="income", period="quarterly")
    bal = self.data_source.get_financial(symbol, table="balance", period="quarterly")
    val = self.data_source.get_valuation(symbol)
    # TTM net_profit / total_equity → ROE
    net_profit_ttm = ttm(fin["net_profit"])
    equity = bal["total_equity"]
    return net_profit_ttm / equity

# 迁移后：
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                             self.data_source, self.min_history, **kwargs)
    np_ttm = ctx.fin_ttm("net_profit")
    equity = ctx.fin("total_equity")
    result = np.where(equity != 0, np_ttm / equity, 0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 4.4 Barra/宏观/事件 — 混合模式

```python
# Barra Beta（需 index_close + close 协方差）：
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, ...)
    idx_close = ctx.bcast("index_close")  # 沪深300收盘价
    # rolling cov(index_ret, stock_ret) / var(index_ret)
    ...

# 宏观（CPI 增速因子）：
def compute_batch(self, symbols, end_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(...)
    cpi = ctx.bcast("macro_cpi")
    result = pct_change(cpi, ctx.gl, 21)  # 21日变化率
    return vec_to_wide(result, ...)
```

---

## 5. 字段映射总表

### 5.1 Financial 字段索引（Layer B, `ctx.fin()` / `ctx.fin_ttm()` 等）

| 表 | DataCube 列名 | 中文名 | 被哪些因子文件使用 |
|----|-------------|--------|------------------|
| income | `income_operating_revenue` | 营业收入 | financials, style_quality, guosheng, barra, style_growth |
| income | `income_total_revenue` | 营业总收入 | financials, style_quality, guosheng |
| income | `income_net_profit` | 净利润 | financials, style_quality, guosheng, barra |
| income | `income_net_profit_parent` | 归母净利润 | financials, style_quality, style_growth |
| income | `income_operating_profit` | 营业利润 | financials, barra, guosheng, style_quality |
| income | `income_total_profit` | 利润总额 | financials, barra, style_quality |
| income | `income_operating_cost` | 营业成本 | financials, guosheng, style_quality |
| income | `income_sale_expense` | 销售费用 | financials, guosheng, style_quality |
| income | `income_admin_expense` | 管理费用 | financials, guosheng, style_quality |
| income | `income_financial_expense` | 财务费用 | financials, guosheng, style_quality |
| income | `income_research_expense` | 研发费用 | financials |
| income | `income_interest_expense` | 利息支出 | financials, barra, guosheng, style_quality |
| income | `income_asset_impairment_loss` | 资产减值损失 | financials, style_quality |
| income | `income_income_tax_expense` | 所得税费用 | financials, style_quality |
| income | `income_eps` | 每股收益 | financials, guosheng |
| income | `income_adjusted_net_profit` | 扣非净利润 | financials, style_quality |
| income | `income_invest_income` | 投资收益 | financials, style_quality |
| income | `income_non_operating_income` | 营业外收入 | financials, style_quality |
| income | `income_non_operating_expense` | 营业外支出 | financials, style_quality |
| balance | `total_assets` | 总资产 | financials, barra, guosheng, style_quality |
| balance | `total_liabilities` | 总负债 | financials, barra, guosheng, style_quality |
| balance | `total_equity` | 股东权益 | financials, barra, guosheng, style_quality |
| balance | `current_assets` | 流动资产 | financials, guosheng, style_quality |
| balance | `current_liabilities` | 流动负债 | financials, guosheng, style_quality |
| balance | `equity_parent` | 归母权益 | financials, guosheng, barra |
| balance | `fixed_assets` | 固定资产 | financials, guosheng, style_quality |
| balance | `intangible_assets` | 无形资产 | financials, style_quality |
| balance | `inventory` | 存货 | financials, guosheng, style_quality |
| balance | `accounts_receivable` | 应收账款 | financials, style_quality |
| balance | `accounts_payable` | 应付账款 | financials, style_quality |
| balance | `cash_equivalents` | 货币资金 | financials, guosheng, style_quality |
| balance | `long_term_debt` | 长期借款 | financials, guosheng, style_quality |
| balance | `capital_reserve` | 资本公积 | financials, style_quality |
| balance | `surplus_reserve` | 盈余公积 | financials, style_quality |
| balance | `undistributed_profit` | 未分配利润 | financials, style_quality |
| balance | `total_shares` | 总股本 | financials, guosheng |
| cashflow | `cf_net_cash_flow_operating` | 经营活动现金流 | financials, style_quality, guosheng |
| cashflow | `cf_net_cash_flow_investing` | 投资活动现金流 | financials |
| cashflow | `cf_net_cash_flow_financing` | 筹资活动现金流 | financials |

### 5.2 Valuation 字段索引（Layer C, `ctx.val()`）

| DataCube 列名 | 中文名 | 被哪些因子使用 |
|-------------|--------|--------------|
| `market_cap` | 总市值 | financials, style_value, guosheng, barra |
| `circulating_market_cap` | 流通市值 | financials, style_value |
| `pe_ratio` | 市盈率 PE | financials, style_value, barra |
| `pb_ratio` | 市净率 PB | financials, style_value |
| `ps_ratio` | 市销率 PS | financials, style_value |
| `pcf_ratio` | 市现率 PCF | financials, style_value |
| `dv_ratio` | 股息率 | financials |
| `dv_ttm` | TTM 股息率 | financials |
| `turnover_ratio` | 换手率 | barra |

### 5.3 Broadcast 字段索引（Layer D, `ctx.bcast()`）

| 来源 | DataCube 列名 | 中文名 |
|------|-------------|--------|
| macro | `macro_cpi` | 居民消费价格指数 |
| macro | `macro_ppi` | 生产者价格指数 |
| macro | `macro_m2` | 广义货币 M2 |
| macro | `macro_shibor` | 上海银行间拆借利率 |
| macro | `macro_bond_yield_10y` | 10 年期国债收益率 |
| macro | `macro_pmi` | 制造业 PMI |
| macro | `macro_gdp` | GDP |
| sentiment | `sentiment_north_net_flow` | 北向资金净流入 |
| sentiment | `sentiment_north_buy_amount` | 北向买入金额 |
| news | `news_sentiment_score` | 新闻情绪分数 |
| news | `news_article_count` | 新闻数量 |
| index | `index_close` | 沪深300 收盘价 |
| index | `index_high`, `index_low`, `index_open` | 指数 OHLC |

### 5.4 Events 字段索引（Layer D, `ctx.evt()`）

| DataCube 列名 | 说明 |
|-------------|------|
| `events_num_shareholders_change` | 股东人数变化 |
| `events_total_pledge_ratio` | 总质押比例 |
| `events_release_market_value` | 解禁市值 |
| `events_change_ratio_*` | 业绩预告变动 |
| `events_repurchase_amount` | 回购金额 |
| `events_opinion_type` | 审计意见类型 |
| `events_cash_dividend` | 现金分红 |

---

## 6. 执行计划

### Phase 0：现有基础设施补全（2-3h）

| 任务 | 文件 | 改动量 | 产出 |
|------|------|--------|------|
| 0.1 PanelContext 方法测试补齐 | `tests/test_migration_equivalence.py` | +400 行 | 30 个方法全覆盖 |
| 0.2 `_group_rolling` 单元测试 | `tests/test_group_rolling.py`（新） | +250 行 | 25 函数全覆盖 |
| 0.3 `vec_to_wide`/`get_or_create_ctx` 测试 | 合并到 0.1 | +50 行 | 核心函数覆盖 |

### Phase 1：DataCube → PanelContext 集成（4-6h）

| 任务 | 文件 | 改动量 |
|------|------|--------|
| 1.1 `_group_rolling.py` 新增财务算子 kernel | `factor_batch/_group_rolling.py` | +180 行 |
| 1.2 `_panel_context.py` 新增 DataCube 访问器 | `factor_batch/_panel_context.py` | +200 行 |
| 1.3 `base.py` 新增 `_build_shared_panel_ctx_v2` | `factors/base.py` | +80 行 |
| 1.4 `base.py` 扩展 `compute_factors_batch` | `factors/base.py` | +60 行 |
| 1.5 `_financial_ops.py` 新增 ndarray 算子 | `factor_batch/_financial_ops.py` | +80 行 |
| 1.6 财务算子集成测试 | `tests/test_financial_ops_ndarray.py`（新） | +200 行 |

### Phase 2：OHLCV 因子迁移（~3h，可并行）

同一份文档中最先迁移 — 基础设施就绪，纯 `compute_batch` 添加。

### Phase 3：非 OHLCV 因子迁移（分批）

| 批次 | 因子类型 | 依赖 | 因子数 |
|------|---------|------|--------|
| 3.1 | `style_value.py` (估值因子) | `ctx.val()` | ~11 |
| 3.2 | `style_quality.py` (质量因子) | `ctx.fin()` + `ctx.val()` | ~71 |
| 3.3 | `style_growth.py` (成长因子) | `ctx.fin()` + `ctx.val()` | ~3 |
| 3.4 | `financials.py` (财务因子) | `ctx.fin()` + `ctx.fin_ttm()` + `ctx.val()` | ~88 |
| 3.5 | `guosheng.py` (大部分) | `ctx.fin()` + `ctx.val()` | ~50 |
| 3.6 | `barra.py` (Barra) | `ctx.bcast("index_close")` + `ctx.fin()` + `ctx.val()` | 13 |
| 3.7 | 事件/北向/宏观/新闻 | `ctx.evt()` + `ctx.bcast()` | ~35 |

---

## 7. 文件索引

| 文件 | 当前行 | 估计最终行 | 改动类型 |
|------|--------|-----------|---------|
| `factor_batch/_panel_context.py` | 560 | ~760 | 扩展现有类 |
| `factor_batch/_group_rolling.py` | 1294 | ~1474 | 新增 kernel |
| `factor_batch/_financial_ops.py` | 100 | ~180 | 新增 ndarray 算子 |
| `factors/base.py` | 1166 | ~1390 | 新增 `_build_*_v2` + `compute_factors_batch` 扩展 |
| `factors/_panel_ctx.py` | 11 | 11 | 无需改动（re-export） |
| `factors/_vectorize.py` | 121 | 121 | 无需改动 |
| `tests/test_migration_equivalence.py` | 140 | ~540 | 新增 22 个方法测试 |
| `tests/test_group_rolling.py` | 0 (新) | ~250 | 全新 |
| `tests/test_financial_ops_ndarray.py` | 0 (新) | ~200 | 全新 |

---

## 附录 A：不可迁移因子汇总

| 类别 | 因子数 | 原因 |
|------|--------|------|
| Qlib Alpha | 292 | 已有独立高效 pandas 分组计算路径（`panel_utils.py`） |
| TA-Lib | 68 | `IndicatorFactor` 包装，TA-Lib 本身是 C 二进制加速，向量化无收益 |
| KAMARatio | 1 | 状态递归计算（Kalman 滤波式），数学上不可向量化 |
| 行业分类（industry.py 中的截面因子） | ~5 | 已是 CrossSectionalFactor，走 `phase=2` 路径 |

## 附录 B：`compute_factors_batch` 调用链

```
compute_factors_batch(names, symbols, end_date, ...)
  │
  ├─ 1. 计算 max_min_history
  │
  ├─ 2. 判断需要哪些 DataCube types（按因子 category）
  │
  ├─ 3. register_standard_data_cubes(...)
  │     → build_financial_cube / build_valuation_cube / ...
  │     → DataCubeRegistry 注册
  │
  ├─ 4. set_batch_ctx_builder(lambda: _build_shared_panel_ctx_v2(...))
  │     → OHLCV 加载 + DataCube merge
  │     → 返回 PanelContext(panel, financial_df=..., valuation_df=..., ...)
  │
  ├─ 5. ThreadPoolExecutor 逐个因子计算
  │     → factor.compute_batch(symbols, ..., _ctx=ctx)
  │     → get_or_create_ctx → 返回注册的 LazyPanelCtx
  │     → ctx.fin("net_profit") / ctx.val("pe") / ctx.bcast("cpi")
  │     → vec_to_wide(result, ctx, symbols, start_date, name)
  │
  └─ 6. finally: clear_batch_ctx(), DataCubeRegistry.clear()
```
