# 因子向量化迁移方案（v2 简化版）

> 从 `compute()` 逐 symbol 串行 → `compute_batch()` 向量化批计算
>
> **v2 变更**：去掉 DataCube 中间层，PanelContext 直接加载数据源。

---

## 第一部分：基础设施架构

### 1.1 整体架构

```
┌──────────────────────────────────────────────────────────────┐
│                   compute_factors_batch()                     │
│                  (factors/base.py:930)                        │
├──────────────────────────────────────────────────────────────┤
│  1. 计算 max_min_history                                      │
│  2. 按因子 category 判断需要哪些数据类型                        │
│  3. set_batch_ctx_builder(lambda: PanelContext(...,           │
│        include_financial=True, include_valuation=True, ...))   │
│  4. 逐个 factor 调用 cls.compute_batch(name, ...)              │
│  5. finally: clear_batch_ctx()                                │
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
│                      PanelContext V2                          │
│              (factor_batch/_panel_context.py)                │
├──────────────────────────────────────────────────────────────┤
│  __init__(daily, count, start_date,                           │
│           include_financial=False, include_valuation=False,   │
│           include_broadcast=False, include_events=False,      │
│           include_industry=False,                             │
│           symbols=None, start_dt=None, end_dt=None,           │
│           data_source=None)                                   │
│                                                              │
│  OHLCV 数据属性（已有）：                                       │
│    ctx.close, ctx.high, ctx.low, ctx.open_, ctx.volume        │
│    ctx.gl (pd.factorize group labels)                         │
│                                                              │
│  OHLCV 计算方法（已有 30+ 个）：                                │
│    ctx.ma(w) ctx.ema(s) ctx.macd() ctx.kdj() ctx.rsi(w)      │
│    ctx.roc(p) ctx.bias(w) ctx.boll() ctx.atr(w) ctx.cci(w)   │
│    ... 等                                                      │
│                                                              │
│  非 OHLCV 数据访问器（新增）：                                  │
│    ctx.fin("net_profit")    ctx.fin_ttm("revenue")            │
│    ctx.fin_yoy("eps")       ctx.fin_qoq("revenue")            │
│    ctx.val("pe_ratio")      ctx.val("market_cap")             │
│    ctx.bcast("macro_cpi")   ctx.bcast("index_close")          │
│    ctx.evt("pledge_ratio")  ctx.ind_is("银行")                │
│                                                              │
│  ── 私有 loader 方法（调用 _data_loaders 工具函数）──           │
│    _load_financial()  _load_valuation()  _load_broadcast()   │
│    _load_events()     _load_industry()                        │
└──────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    _data_loaders (新文件)                      │
│            (factor_batch/_data_loaders.py)                   │
├──────────────────────────────────────────────────────────────┤
│  数据加载工具函数（纯函数，无副作用）：                          │
│                                                              │
│  load_financial_columns(symbols, start_dt, end_dt, ds,       │
│                         daily_ref, fields, ...)               │
│    → dict[str, np.ndarray]   # income/balance/cashflow       │
│                                                              │
│  load_valuation_columns(symbols, start_dt, end_dt, ds,       │
│                         daily_ref, fields)                    │
│    → dict[str, np.ndarray]   # pe/pb/ps/market_cap 等        │
│                                                              │
│  load_broadcast_columns(symbols, start_dt, end_dt, ds,       │
│                         daily_ref, ...)                       │
│    → dict[str, np.ndarray]   # macro/sentiment/news/index    │
│                                                              │
│  load_events_columns(...) → dict[str, np.ndarray]             │
│  load_industry_columns(...) → dict[str, np.ndarray]           │
│                                                              │
│  每个函数内部复用与 data_cube.py builder 相同的逻辑：           │
│  数据获取 → pub_date 对齐 → reindex + ffill → 对齐 daily grid │
│  → 返回 ndarray                                               │
└──────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    _group_rolling                             │
│            (factor_batch/_group_rolling.py)                  │
├──────────────────────────────────────────────────────────────┤
│  25 个 numba 加速函数（已有）+ 4 个财务 kernel（新增）：       │
│                                                              │
│  已有: rolling_mean, rolling_std, rolling_sum, rolling_var   │
│        rolling_ewm, pct_change, shift, rolling_rank, ...      │
│                                                              │
│  新增: _decumulate_quarterly, _group_rolling_sum_n,           │
│        _group_shift_n, _group_ratio_change                    │
│        → 用于 TTM/YoY/QoQ/lag 的 ndarray 级计算              │
└──────────────────────────────────────────────────────────────┘
```

### 1.2 数据流（v2）

```
PanelContext.__init__(
    daily=pd.concat(OHLCV),     # 已有
    include_financial=True,     # 新增
    include_valuation=True,     # 新增
    symbols=[...], data_source=ds, ...
)
  │
  ├─ self._load_financial(symbols, start_dt, end_dt, ds)
  │     → load_financial_columns(...) → {字段名: ndarray}
  │     → self._fin_cache = {"net_profit": ndarray, "total_assets": ndarray, ...}
  │
  ├─ self._load_valuation(symbols, start_dt, end_dt, ds)
  │     → load_valuation_columns(...) → {字段名: ndarray}
  │     → self._val_cache = {"pe_ratio": ndarray, "market_cap": ndarray, ...}
  │
  ├─ self._load_broadcast(...) → self._bcast_cache = {...}
  ├─ self._load_events(...)    → self._evt_cache = {...}
  └─ self._load_industry(...)  → self._ind_cache = {...}

因子访问:
  ctx.fin("net_profit")     → self._fin_cache["net_profit"]   (O(1))
  ctx.fin_ttm("net_profit") → _lazy("fin_ttm_net_profit",     首次计算+缓存)
  ctx.val("pe_ratio")       → self._val_cache["pe_ratio"]     (O(1))
```

### 1.3 三级缓存机制（不变）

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
│                │ self._fin_cache,      │                          │
│                │ self._val_cache, ...  │                          │
└────────────────┴──────────────────────┴──────────────────────────┘
```

### 1.4 核心函数（不变）

#### `get_or_create_ctx` (`factors/_vectorize.py:18`)

```python
def get_or_create_ctx(ctx, symbols, end_date, start_date,
                      data_source, min_history=0, **kwargs):
    if ctx is not None:         # Tier 1: 直接传入的 ctx
        return ctx
    batch_ctx = get_batch_ctx()
    if batch_ctx is not None:   # Tier 2: 全局 batch context
        return batch_ctx
    # Tier 3: 新建 PanelContext（仅 OHLCV，不加载非 OHLCV 数据）
    raw = data_source.get_stock_daily(symbols, end_date=..., count=..., adjust="qfq")
    # ... standardize + concat → PanelContext(panel, count, start_date)
```

#### `vec_to_wide` (`factors/_vectorize.py:74`)

```python
def vec_to_wide(result_vec, ctx, symbols, start_date, name, **kwargs):
    """result_vec: np.ndarray，与 ctx.daily 行对齐 → DataFrame(index=date, columns=symbols)"""
    ...
```

### 1.5 当前 PanelContext 方法清单

**已实现**（在 `factor_batch/_panel_context.py`）：30+ 个 OHLCV 方法，详见迁移方案 v1 §1.5，此处省略。

---

## 第二部分：因子迁移

### 2.1 迁移全景（不变）

OHLCV 因子迁移计划不变。关键变化在非 OHLCV 因子迁移路径（§2.6）。

### 2.2 ~ 2.5 OHLCV 迁移模板、文件详表、执行顺序、验证

与 v1 §2.2-§2.5 完全一致，不变。

### 2.6 非 OHLCV 因子迁移路线（v2 简化版）

#### 基础设施现状

> 调研日期：2026-05 — 数据加载逻辑已在 `data_cube.py` 实现，需提取到 `_data_loaders.py`。

| 数据源 | 加载逻辑来源 | 状态 |
|--------|-------------|------|
| OHLCV | `data_cube.py:622` `build_ohlcv_cube()` | 已有（PanelContext 直接使用） |
| Financial | `data_cube.py:728` `build_financial_cube()` | 加载逻辑已实现，需提取 |
| Valuation | `data_cube.py:807` `build_valuation_cube()` | 加载逻辑已实现，需提取 |
| Broadcast (macro/sentiment/news/index) | `data_cube.py` 多个 builder | 加载逻辑已实现，需提取 |
| Events (7 种) | `data_cube.py` 7 个 builder | 加载逻辑已实现，需提取 |
| Industry | `data_cube.py:1085` `build_industry_cube()` | 加载逻辑已实现，需提取 |
| Analyst | `data_cube.py:499` `build_analyst_forecast_cube()` | 加载逻辑已实现，需提取 |
| 财务算子 | `_financial_ops.py` | TTM/YoY/QoQ/avgq/lag（pd.Series 版本已有） |

**关键变化 vs v1**：
- v1：PanelContext + DataCubeRegistry 集成
- v2：PanelContext 直接通过 `_data_loaders` 工具函数加载，无中间层

#### v2 集成路线

```
PanelContext 新增 DataCube 访问方法（通过 _data_loaders 加载）:
  ctx.fin("net_profit")        → _load_financial → load_financial_columns
  ctx.fin_ttm("net_profit")    → _lazy，用 _group_rolling kernel 计算
  ctx.val("pe_ratio")          → _load_valuation → load_valuation_columns
  ctx.bcast("macro_cpi")       → _load_broadcast → load_broadcast_columns
  ctx.bcast("index_close")     → 同上
  ctx.evt("pledge_ratio")      → _load_events → load_events_columns
  ctx.ind_is("银行")           → _load_industry → load_industry_columns
      │
      └──→ 迁移 financials + style_quality + style_value
            + style_growth + guosheng + barra + events
            + northbound + news + macro + analyst（~269 因子）
```

实现关键点：
- `_data_loaders.py` 提取 `data_cube.py` 的数据加载逻辑为纯函数
- `load_*_columns` 函数返回 `{字段名: ndarray}`，ndarray 与 OHLCV daily 行对齐
- PanelContext 的 `_load_*` 调用这些工具函数，结果存入 `_fin_cache` 等 dict
- `fin_ttm`/`fin_yoy`/`fin_qoq` 用 `_lazy` + numba kernel 在首次访问时计算

#### 不可迁移原因分解

| 类别 | 文件 | 因子数 | 不可迁移原因 | v2 解决方案 |
|------|------|--------|-------------|------------|
| 财务报表 | `financials.py` | 88 | 需 financial 数据 | `_data_loaders.load_financial_columns` |
| 质量风格 | `style_quality.py` | 71 | 同上 | 同上 |
| 价值风格 | `style_value.py` | 11 | 需 valuation 数据 | `_data_loaders.load_valuation_columns` |
| 成长风格 | `style_growth.py` | 3 | 同上 | 同上 |
| Guosheng | `guosheng.py` | ~50 | 需财务+估值 | 两者 _data_loaders |
| Barra | `barra.py` | 13 | 需 index_close+financial+cross-sectional | `load_broadcast_columns` + `load_financial_columns` |
| 事件驱动 | `events.py` | 7 | 需事件数据源 | `_data_loaders.load_events_columns` |
| 北向资金 | `northbound.py` | 4 | 需北向资金 | `load_broadcast_columns(include_sentiment=True)` |
| 新闻/NLP | `news_factors.py` | 14 | 需新闻情绪 | `load_broadcast_columns(include_news=True)` |
| 宏观因子 | `macro.py` | 6 | 需宏观指标 | `load_broadcast_columns(include_macro=True)` |
| 分析师 | `analyst.py` | 2 | 需分析师数据 | `_data_loaders.load_analyst_columns` |
| Qlib Alpha | `qlib_alpha.py` | 292 | 独立路径 | 无需迁移 |
| TA-Lib | `technical_talib.py` | 68 | 二进制加速 | 无需迁移 |
| KAMARatio | `trend_efficiency.py` | 1 | 状态递归 | 无法向量化 |

### 2.7 预估工作量

| Phase | 内容 | 文件 | 代码行 | 时间 |
|-------|------|------|--------|------|
| 0 | 基础设施修复（测试、合并） | 3-5 改/新 | ~900 | 2.5h |
| 1 | P1 方法 (roc/bias/boll/atr/cci) | 1 改 | ~80 | 1h |
| 2 | technical.py (31 因子) | 1 改 | ~220 | 1.5h |
| 1.2 | P2 方法 (willr/aroon/trix/mass) | 1 改 | ~60 | 0.5h |
| 3 | volume.py (25 因子) | 2 改 | ~80 | 0.5h |
| 4 | momentum.py (24 因子) | 1 改 | ~120 | 1h |
| 5 | candlestick.py (6 因子) | 1 改 | ~40 | 0.5h |
| 1.3 | P3 方法 (ar/br/vr/sharpe/...) | 1 改 | ~180 | 1.5h |
| 6 | price/return/trend (16 因子) | 3 改 | ~80 | 1h |
| 7 | sentiment/money_flow (20 因子) | 2 改 | ~100 | 1h |
| 8 | risk/volatility (21 因子) | 2 改 | ~100 | 1h |
| **新** | **_data_loaders.py 新建** | **1 新** | **~350** | **3h** |
| **新** | **PanelContext._load_* + 访问器** | **1 改** | **~300** | **2h** |
| **新** | **_group_rolling 财务 kernel** | **1 改** | **~120** | **1h** |
| **新** | **_financial_ops ndarray 算子** | **1 改** | **~80** | **0.5h** |
| **新** | **base.py 扩展** | **1 改** | **~140** | **1h** |
| **新** | **data_cube.py 标记 deprecated** | **1 改** | **~10** | **0.5h** |
| 新 | 集成测试 | 1 新 | ~250 | 1.5h |
| **合计** | | **~22 文件** | **~2210** | **~19.5h** |

**v2 vs v1 工作量对比**：
- v1 非 OHLCV 集成：~900 行 / ~8h（含 DataCubeRegistry 集成）
- v2 非 OHLCV 集成：~1090 行 / ~9h（含 _data_loaders 提取 + PanelContext 扩展）
- v2 多约 1h，主要因为需要提取 data_cube.py 的加载逻辑到独立工具文件

---

## 附录：v2 关键架构决策

### A. 为什么去掉 DataCubeRegistry？

| 对比 | DataCubeRegistry（v1） | PanelContext._load_*（v2） |
|------|----------------------|---------------------------|
| 缓存层数 | 4 层（L1+L2+L3+Registry） | 3 层（L1+L2+L3） |
| 数据注入方式 | pd.merge → to_numpy | 直接产出 ndarray |
| 加载耦合 | builder → Registry → PanelContext | loader → PanelContext |
| 可测试性 | 需 Registry 全局状态 | 纯函数，无副作用 |
| 代码量 | data_cube.py 1171 行（builder + Registry） | _data_loaders.py ~350 行（仅 loader） |

### B. 为什么保留 data_cube.py？

`factor_batch/data_cube.py` 当前只在自身内部引用。无外部 import。标记 deprecated 后可在后续版本中安全删除。

### C. 为什么 _data_loaders 作为独立文件？

- 遵循 `_group_rolling.py` 的模式（kernel 独立文件）
- 加载逻辑是 I/O 密集、可独立测试的纯函数
- 避免 PanelContext 过于臃肿（585 → ~885 vs 585 → ~1200 if inline）
