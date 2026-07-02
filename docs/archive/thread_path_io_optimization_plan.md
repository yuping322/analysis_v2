# Thread Path I/O 优化方案

> 问题：`compute_factors_batch` 中 thread-path 因子每只股票独立调用 `get_stock_daily`，导致 N 因子 × M 股票次重复 I/O。
>
> **状态：已完成。** 实际实施方案与下方计划有所不同，详见 [附录 C：实际实施方案](#附录-c实际实施方案)。

## 1. 问题分析

### 1.1 当前执行模型

```
compute_factors_batch(names, symbols, ...)
│
├─ set_batch_ctx_builder(lambda: _build_shared_panel_ctx(...))
│   └─ ds.get_stock_daily(symbols_list, ...)  ★ 1 次批量加载 ★
│   └─ → PanelContext（所有 vec 因子共享）
│
├─ Vec 因子（MA, EMA, MAC 等）:
│   get_or_create_ctx → PanelContext → numba 向量化计算
│   I/O 次数: 1 次（批量加载）
│
└─ Thread 因子（RSI, ROC, BIAS 等）:
    FactorBase.compute_batch(symbols, ...)
    ├─ min_data_count 预检: for sym: get_stock_daily(sym)  ★ M 次 ★
    └─ ThreadPoolExecutor:
        for sym: _compute_one(sym) → self.compute(sym)
            └─ self.data_source.get_stock_daily(sym, ...)  ★ M 次 ★
    总计: 2M 次（每因子）

对 F 个 thread 因子 × M 只股票: 2FM 次 get_stock_daily 调用
```

### 1.2 Profile 数据（10 股票, 5 因子, serial=True）

| Scenario                         | Total | I/O    | Compute | 说明                     |
| -------------------------------- | ----- | ------ | ------- | ------------------------ |
| Vec serial (numba, shared ctx)   | 10.3s | 10.2s  | 0.1s    | 1 次批量加载，numba 计算 |
| Thread same factors (serial)     | 38.0s | -      | 38.0s   | 5×10×2=100 次独立调用    |
| Thread native (rsi/roc/bias)     | 35.9s | -      | 35.9s   | 同上                     |

### 1.3 可重复的冗余开销

在 `session_cache.py` 的 `SessionDataSource.get_stock_daily` 中，单次调用的执行路径：

```
get_stock_daily(sym, end_date, count, adjust="qfq")
  → str(symbol).lower()                                    # 字符串规范化
  → self._daily.get(sym_str, {})                           # 嵌套 dict 查找
  → cached_dict.get(adj_key) or cached_dict.get("qfq")     # adjust key 回退
  → df[df.index <= effective_end]                          # 日期过滤
  → df.tail(count)                                         # 切片
  → return df
```

每条路径仅 0.01-0.05s，但累加后：

- 5 因子 × 10 股票 = 50 次 compute 调用（含预检约 100 次 get_stock_daily）
- 50 × 0.04s ≈ 2s 纯调用开销
- 若未启用 SessionDataSource（回退到 StorageDataSource → DuckDB）：每次 1-2s，总数 50-100s

## 2. 现有缓存机制

| 机制                          | 位置                                 | 作用范围       | 限制                         |
| ----------------------------- | ------------------------------------ | -------------- | ---------------------------- |
| `SessionDataSource._daily`    | `session_cache.py:157`               | 会话级别       | 数据已在内存，但每次调用走完整过滤链 |
| `set_batch_ctx_builder`       | `_panel_context.py:571`              | 仅 vec 路径    | thread 路径完全忽略           |
| `DataSourceContext._local`    | `abstract_data_source.py:2568`       | 线程本地       | 仅管理数据源实例，不缓存数据  |

**结论**: 没有机制让 thread-path 因子在同一 `compute_factors_batch` 调用内共享已加载的行情数据。

## 3. 方案设计

### 3.1 核心思路

在 `compute_factors_batch` / `compute_batch` 启动时，一次性预加载全部股票的行情数据（`dict[str, DataFrame]`），随后所有 thread worker 共享这份数据，不再独立调用 `get_stock_daily`。

### 3.2 双层注入策略

| 层级     | 位置                  | 机制                          | 适用场景                |
| -------- | --------------------- | ----------------------------- | ----------------------- |
| Layer 1  | `session_cache.py`    | 模块级 `_batch_daily` 全局缓存    | SessionDataSource 已激活 |
| Layer 2  | `base.py`            | `_BatchStockDS` 包装器         | 任意数据源              |

Layer 2 是主方案，Layer 1 是 Layer 2 在 SessionDataSource 环境下的快速路径。

### 3.3 改动清单

#### 文件 1: `analysis_v2/data/session_cache.py`

**A. 添加模块级 batch cache（约 line 68，在 `MAX_DAILY_LOOKBACK` 之后）**

```python
# ── 请求级 batch daily cache ──
# 由 FactorBase.compute_batch 设置，供 SessionDataSource.get_stock_daily 优先查询
_batch_daily: dict[str, pd.DataFrame] | None = None
_batch_daily_lock = threading.Lock()


def set_batch_daily(data: dict[str, pd.DataFrame] | None) -> None:
    """Set request-level daily cache for factor batch computation.

    Called by FactorBase.compute_batch to share preloaded data across
    all thread workers within a single compute_factors_batch invocation.
    """
    global _batch_daily
    with _batch_daily_lock:
        _batch_daily = data
```

**B. `SessionDataSource.get_stock_daily` 增加优先查询 (约 line 779，在 symbol 规范化之后、`_daily` 查找之前)**

```python
def get_stock_daily(self, symbol, ...):
    if isinstance(symbol, list):
        return {s: self.get_stock_daily(s, ...) for s in symbol}

    sym_str = str(symbol).lower()

    # ── 新增：优先检查请求级 batch cache ──
    global _batch_daily
    if _batch_daily is not None:
        cached = _batch_daily.get(sym_str)
        if cached is not None and not cached.empty:
            df = cached
            effective_end = (
                pd.Timestamp(end_date) if end_date
                else pd.Timestamp(self._end_date)
            )
            df = df[df.index <= effective_end]
            if count is not None:
                df = df.tail(count)
            elif start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            return df
    # ── 原有 _daily 查找逻辑不变 ──
    cached_dict = self._daily.get(sym_str, {})
    ...
```

#### 文件 2: `analysis_v2/factors/base.py`

**A. 新增 `_BatchStockDS` 包装类（在 `FactorBase` 之前或 `compute_batch` 附近）**

```python
class _BatchStockDS:
    """Per-stock data source wrapper that returns preloaded DataFrame.

    Injected into DataSourceContext per thread worker so that
    self.data_source.get_stock_daily() returns cached data
    instead of hitting DuckDB/SessionDataSource.
    """

    def __init__(self, delegate, df: pd.DataFrame):
        self._ds = delegate
        self._df = df

    def get_stock_daily(
        self, symbol, start_date=None, end_date=None, count=None, **kwargs
    ):
        df = self._df
        if df.empty:
            return df
        effective_end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        df = df[df.index <= effective_end]
        if count is not None:
            df = df.tail(count)
        elif start_date:
            df = df[df.index >= pd.Timestamp(start_date)]
        return df

    def __getattr__(self, name):
        return getattr(self._ds, name)
```

**B. `FactorBase.compute_batch` — 预加载 + 注入（约 line 137，`_main_ds` 获取之后）**

```python
def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, **kwargs):
    ...
    _main_ds = DataSourceContext.get_data_source()

    # ── 新增：预加载全部股票行情数据 ──
    _batch_data: dict[str, pd.DataFrame] = {}
    try:
        fetch_count = max(
            kwargs.get("count", 0) + self.min_history + 100, 500
        )
        raw = _main_ds.get_stock_daily(
            symbols, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if isinstance(raw, dict):
            _batch_data = raw
            # 同步注册到 session_cache 的 batch cache
            try:
                from ..data.session_cache import set_batch_daily
                set_batch_daily(raw)
            except ImportError:
                pass
    except (TypeError, ValueError):
        pass
    # ── 新增结束 ──

    ...
```

**C. `_compute_one` — 注入包装器（约 line 141）**

```python
def _compute_one(sym: str):
    try:
        DataSourceContext.set_data_source(_main_ds)

        # ── 新增：注入 per-stock batch data wrapper ──
        pf = _batch_data.get(sym.lower()) if _batch_data else None
        if pf is not None and not pf.empty:
            DataSourceContext.set_data_source(
                _BatchStockDS(_main_ds, pf)
            )
        # ── 新增结束 ──

        return sym, self.compute(sym, end_date=end_date, **kwargs), None
    except API_EXCEPTIONS as e:
        ...
```

### 3.4 数据流（优化后）

```
FactorBase.compute_batch(symbols, ...)
│
├─ _main_ds.get_stock_daily(symbols_list, ...)  ★ 1 次批量加载 ★
│   → _batch_data = {sym: DataFrame, ...}
│   → set_batch_daily(_batch_data)              ★ 注册到 session_cache ★
│
├─ min_data_count 预检:
│   for sym:
│       self.data_source.get_stock_daily(sym, ...)
│       → SessionDataSource: 命中 _batch_daily 缓存  ✅ O(1)
│
├─ ThreadPoolExecutor:
│   for sym:
│       _compute_one(sym):
│           → _BatchStockDS(_main_ds, _batch_data[sym])
│           → DataSourceContext.set_data_source(wrapper)
│           → self.compute(sym, ...)
│               → self.data_source.get_stock_daily(sym, ...)
│               → _BatchStockDS.get_stock_daily()  ✅ 直接返回预加载数据
│
└─ compute_batch 返回后:
    set_batch_daily(None)                        ★ 清理 ★
```

## 4. 线程安全

- `_batch_data` (dict): 只读（所有 worker 仅读取），不需要锁
- `set_batch_daily` / `_batch_daily`: 模块级全局变量，写入有锁保护
- `_BatchStockDS._df`: 每个 worker 持有独立副本（pass by ref），`df[df.index <= ...]` 和 `df.tail(count)` 返回新 DataFrame

## 5. 预期效果

| 场景                        | 优化前                      | 优化后                      | 收益              |
| --------------------------- | --------------------------- | --------------------------- | ----------------- |
| 5 因子 × 10 股票 (SessionDS) | ~38s（50× 完整过滤链 + 计算） | ~1-2s（1× 预加载 + 计算）    | ~20-30x I/O 部分  |
| 5 因子 × 10 股票 (无缓存)    | ~35s（50× DuckDB 查询）      | ~1-2s（1× DuckDB + 计算）    | ~20-30x           |
| 10 因子 × 100 股票           | 严重瓶颈                    | 接近 vec 路径                | 大幅改善          |

**关键约束**: pandas/numba 纯计算时间不受影响。优化仅消除冗余数据加载/切片开销。

## 6. 兼容性

- **不修改任何因子 `compute()` 方法**：注入在 `_compute_one` 和 `data_source` 属性层面
- **不影响 vec 路径**：vec 因子通过 `_panel_ctx.py` 走 `PanelContext`，不经过 `_BatchStockDS`
- **向后兼容**：无 `_batch_data` 时，原有数据源路径不变
- **与 SessionDataSource 共存**：`session_cache.py` 中的 `_batch_daily` 是两个独立机制，互补不冲突

## 7. 验证方法

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv run python scripts/bench_vectorize_vs_thread.py --profile
```

预期：thread path 总时间从 ~38s 降至 ~1-3s，vec path 不变。

---

## 附录 C：实际实施方案

> 最终实施没有采用上述 `_batch_daily` / `_BatchStockDS` 方案，而是从根因上修复 `SessionDataSource` 的缓存机制。

### C.1 为什么不采用原方案

原方案（模块级全局缓存 + 线程本地包装器）有 3 个缺点：

1. **侵入性强**：需要修改 `compute_batch`、`_compute_one`、`session_cache.py` 三处，引入新类 `_BatchStockDS`
2. **双轨并行**：`_batch_daily` 与 `_daily` 两套缓存共存，数据一致性难以保证
3. **清理依赖**：`set_batch_daily(None)` 必须在 finally 中调用，遗漏会导致内存泄漏

### C.2 实际实施方案

核心思路：**修复 `_preload_daily` 的空数据路径**，让 `SessionDataSource._daily` 始终包含所有 symbol 的条目（数据或空占位符），彻底避免触发懒加载路径（`_reload_daily_for_symbol` → DuckDB 全表扫描）。

#### 修改 1：预填充空占位符（核心修复）

**文件：** `analysis_v2/data/session_cache.py` — `_preload_daily()` 方法

```python
# 在 _load_daily_fallback 之后、df.empty 检查之前：
# 无论查询结果如何，先为所有 symbol 填充空占位符
for sym in symbols:
    if sym not in self._daily:
        self._daily.setdefault(sym, {"qfq": pd.DataFrame()})

if df.empty:
    logger.warning("stock_daily empty for %s ~ %s", lookback_start, end_date)
    return  # 占位符已填充，直接返回
```

**效果：** `get_stock_daily()` → `_find_daily_in_cache()` 始终返回非 None 结果（空 DataFrame 或有数据），不再回退到昂贵的 DuckDB 查询。

#### 修改 2：移除 threading 锁/Event 协调机制

旧代码使用 `_batch_lock` + `_batch_loading_events` 做复杂的"单线程加载、其余等待"协调。修复 1 使得懒加载路径基本不再被触发，即使触发也只是竞争写（dict 赋值在 CPython 中原子），因此移除了：

- `import threading`
- `self._batch_lock`
- `self._batch_loading_events`

`_reload_daily_for_symbol`、`_batch_load_table_on_miss`、`_batch_load_financial_table` 均简化为无锁直接执行。

#### 修改 3：新增 `_find_daily_in_cache` + `_resolve_daily_adj`

替换原来散落在 `get_stock_daily` 中的嵌套 dict 查找，统一支持 4 种 symbol 格式变体匹配（`000001.sz`、`000001`、`sz000001`、`.sz` 后缀补全等），解决 DuckDB parquet 存储与调用方 symbol 格式不一致导致的缓存 miss。

#### 修改 4：移除 session cache 到底层数据源的 fallback

旧代码中 `get_stock_daily` / `get_valuation` / `get_index_daily` 在缓存未命中时会调用 `self._ds.get_*()` 回退到 `StorageDataSource`（每次走 DuckDB）。修改后统一走懒加载路径（`_reload_*_for_symbol`），数据要么来自缓存、要么来自一次批量 DuckDB 查询，杜绝单 symbol 逐次回退。

#### 修改 5：`_daily_partition_scan_failed` 标记

新增标记位：分区扫描失败后设为 True，后续 `_load_daily_fallback` 调用跳过分区扫描（避免每次都对不存在的分区做 DuckDB 查询），直接走全表扫描路径（`query_by_paths`）。

#### 修改 6：DuckDB 内存与超时调整

| 参数 | 旧值 | 新值 | 原因 |
|------|------|------|------|
| `DuckDBEngine.memory_limit` | 4GB | 256MB | 多线程共享，4GB 过大 |
| `SessionDataSource._engine` memory | 1GB | 256MB | 同上 |
| `statement_timeout` | 无 | 120s | 防止长查询卡住线程池 |

### C.3 与 C.2 原方案的关系

原方案（模块级 `_batch_daily` + `_BatchStockDS`）可作为**额外优化层**在将来实施，用于消除 thread-path 因子中每 symbol 一次的数据框切片/过滤开销（`df[df.index <= end_date]` + `df.tail(count)`）。当前修复已消除了磁盘 I/O 层面的重复读取，剩余的 pandas 过滤开销（每调用约 0.01-0.05s）在 SessionDataSource 缓存命中情况下可接受。
