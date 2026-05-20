# SessionDataSource "落盘到文件" 优化方案

> Status: living

## 1. 现状

当前 `SessionDataSource` 在初始化时无条件预加载所有 `session_cache_enabled=True` 的表：

| 预加载方法 | 数据量 | 回溯期 | 加载方式 |
|---|---|---|---|
| `_preload_daily` | ~100MB | 18 个月 | DuckDB batch |
| `_preload_valuation` | ~30MB | 18 个月 | DuckDB batch |
| `_preload_index_daily` | ~5MB | 18 个月 | DuckDB batch |
| `_preload_raw_data` (16 张表) | ~500MB+ | 5 年 | DuckDB batch |
| `_preload_macro_data` (14 个宏函数) | ~10MB | 5 年 | 8 线程 ThreadPool |
| `_pre_normalize_financial` | ~100MB (fin_cache) | 5 年 | CPU 密集型 |

**单次 session 峰值内存: ~800MB-1GB，所有表 + 所有 symbol 一把梭**。

---

## 2. 识别出的 10 个落盘场景

### 场景 1: 超大低访问密度表 — `money_flow`

**分析发现**：

- `money_flow` 表（~400MB，5000 股 × 250 天 × 10 个 float64 列）
- **0 个 FactorRegistry 因子调用 `get_money_flow()`**——所有名为 `money_flow` 的因子都是从 OHLCV 派生的，不走 `money_flow` 表
- 只有 `raw_formatter.py` 读取它，用于生成 ML 特征（`raw_money_flow_*` 列），走的是 Path-B individual 路径

**结论**：预加载 400MB 只为 raw_formatter 使用，性价比极低。

### 场景 2: 稀疏事件型表 — `equity_pledge`, `repurchase`

**分析发现**：

- `equity_pledge`：每股每年 ~1 条记录，5000 股 5 年仅 ~25K 行
- `repurchase`：每股每年 ~0.3 条，~7.5K 行
- 各自只有 1 个因子 + 1 个信号用到它们
- 但预加载时全量扫 DuckDB partition + 对无数据的 symbol 填充空 DataFrame（~600B 每个）

**结论**：内存开销不大（~12MB），但 DuckDB 查询开销和 session 启动时间被浪费了。

### 场景 3: `__getattr__` 懒缓存无节制写回

**分析发现**：

- `__getattr__` (session_cache.py:839-841) 在 cache miss 后无条件：
  ```python
  if symbol and cache_dict is not None:
      cache_dict[sym_str] = result  # 无大小检查，空也缓存
  ```
- 36 张 `session_cache_enabled=False` 的表（如 `margin_trading`, `limit_data`, `block_trade`, `goodwill` 等）通过 `_reader` 进入此路径
- 一旦被首次访问，数据永久停留在 `_raw_cache` 中，直到 session 结束
- **无大小阈值、无 TTL、无 LRU**——如果有代码遍历所有 symbol 读某张表，所有结果都滞留内存

**结论**：最大的隐式内存泄漏风险。5000 个 symbol 各缓存一次即可累积 GB 级内存。

### 场景 4: 可从中高频派生的低频表 — `stock_weekly`, `stock_monthly`

**分析发现**：

- `stock_weekly` 和 `stock_monthly` 的每列都是 `stock_daily` 的子集
- **0 个因子、0 个信号调用 `get_stock_weekly()` 或 `get_stock_monthly()`**
- 同理 `index_weekly`, `index_monthly`
- 预加载这 4 张表纯属浪费 DuckDB 查询

**结论**：可直接从 `stock_daily` resample 获得，从 session cache 中删除。零影响。

### 场景 5: 跨 session 可持久化的规范化财务数据

**分析发现**：

- `_pre_normalize_financial()` 对 income/balance/cashflow 做列名映射（中文→英文）、类型转换、前向填充
- 结果只缓存在进程级 `fin_cache`（session 内），`clear()` 即销毁
- 财务数据按季度更新（TTL=2160h，90 天），同一批 Parquet 文件在 3 个月内不变
- 对于同一天多次跑因子、或连续天跑因子，每次都是重复计算
- **估测每年重复规范化的 CPU 时间：30-60 秒/次 × 重复次数**

**结论**：可以整表哈希做脏检测，结果持久化到 Parquet。

### 场景 6: 跨 session 可持久化的 TTM 计算结果

**分析发现**：

- `get_financial()` 中的 TTM 计算（rolling 4 季度 sum）是 session 内缓存、跨 session 丢弃的
- 财务数据不变 → TTM 结果不变
- TTM 结果数据量小（~40 个 flow 列 × 20 季 × 5000 股 ≈ 7-10MB）

**结论**：可作为规范化财务数据的附带产物一起持久化。

### 场景 7: `get_financial` 的懒缓存写回 `_raw_cache`

**分析发现**：

- `get_financial` (session_cache.py:717-724) 在 cache miss 后：
  ```python
  if raw_table and result is not None and not result.empty:
      self._raw_cache.setdefault(raw_table, {})[symbol_key] = result
  ```
- 这把**单 symbol 的完整财务表**写回 `_raw_cache`——如果只有极少数 symbol 被访问，写回是合理的
- 但如果因某个因子的错误、或大量 symbol 依次 fallback，`_raw_cache` 会累积大量未预加载的 financial DataFrame

**结论**：与场景 3 同类，只是入口不同。

### 场景 8: `get_stock_industry` 无缓存

**分析发现**：

- `get_stock_industry` (session_cache.py:769-779) 在 cache miss 后直接透传，**不做预加载也不做懒缓存**
- 每次调用都去 DuckDB 查一次
- 行业数据是静态的（基本不变），数据量极小（<1MB）

**结论**：要么预加载（`_preload_raw_data` 中加入 `industry` 表），要么至少做懒缓存。

### 场景 9: 基于 cache hit rate 的动态预加载开关

**分析发现**：

- `_cache_stats` 记录了所有表的 hit/miss，但只是日志——没有任何反馈到预加载决策
- 如果某张表连续多 session 命中率 <10%，继续预加载是浪费

**结论**：可以在 session 结束时将统计写入文件，下个 session 据此决策。

### 场景 10: `--categories` 不限制数据加载

**分析发现**：

- `--categories financial` 只过滤因子计算列表，不影响 `SessionDataSource` 的预加载
- 即使只算 `--categories momentum technical volume`，仍然预加载 `financial_income/balance/cashflow`、macro、event 等全部数据

**结论**：categories 应该指导预加载决策。

---

## 3. 优化方案

### 原则

1. **不改预加载的默认行为**（保持现有兼容性）
2. **新增特性全部可选**——通过 config/BatchConfig 或新 flag 控制
3. **渐进式引入**——每个优化独立可开关

### 方案一: Category-Aware Session Preload

**核心思路**：让 `SessionDataSource` 知道当前 session 要算哪些 categories，只预加载这些 categories 需要的数据。

在文档最后的对照表中可以看到每个 file group 依赖的表。

**实现**：

```python
class SessionDataSource:
    def __init__(self, base_ds, symbols, end_date, *, categories: set[str] | None = None):
        self._categories = categories or {"financial", "sentiment", "market", "alpha", "other"}

        # 根据 categories 决定预加载哪些模块
        if self._needs_financial() or self._needs_alpha():
            self._preload_daily(...)
            self._preload_valuation(...)

        if self._needs_financial():
            self._preload_financial_raw(...)  # 只加载财务表
            self._pre_normalize_financial()

        if self._needs_market():
            self._preload_index_daily(...)
            self._preload_macro_data()

        if self._needs_sentiment():
            self._preload_money_flow(...)  # 可选，默认关闭

    def _needs_financial(self):
        return bool(self._categories & {"financial", "quality", "growth", "guosheng", "valuation", "barra"})
```

**与 CLI 的集成**：

```bash
# 当前行为（不变）
analysis-v2 factor-batch --categories financial  # 仍预加载全部

# 新行为（可选，--optimize-preload 开启按 category 裁剪）
analysis-v2 factor-batch --categories financial --optimize-preload

# 或在 BatchConfig 中设置
config = BatchConfig(categories=["financial"], optimize_preload=True)
```

**每张表对应的 categories/file_groups 映射**：

| Session 方法 / 表 | 需要它的 file_group/category |
|---|---|
| `stock_daily` / `stock_valuation` | 全部 |
| `financial_income/balance/cashflow` | financial, quality, growth, guosheng, valuation, barra |
| `finance_indicators` | financial, quality, growth, guosheng, barra |
| `money_flow` | sentiment (raw_formatter) |
| `index_daily` | market |
| `macro_*` (bond_yield, cpi, pmi, gdp, m2, shibor, etc.) | market |
| `equity_pledge`, `repurchase` | sentiment, events |
| `stock_weekly`, `stock_monthly`, `index_weekly`, `index_monthly` | **无消费者**（可移除） |

### 方案二: 自适应懒缓存（大小感知 + TTL）

**核心思路**：在 `__getattr__` 的 `_reader` 闭包中，根据结果大小决定是否写回 `_raw_cache`。

```python
# 在 _reader 闭包中
_MAX_LAZY_CACHE_BYTES = 50 * 1024 * 1024  # 50MB 阈值
_LAZY_CACHE_TTL_SECONDS = 300  # 5 分钟 TTL（可选）

if symbol and cache_dict is not None:
    result_size = result.memory_usage(deep=True).sum() if hasattr(result, 'memory_usage') else 0
    if result_size <= _MAX_LAZY_CACHE_BYTES:
        cache_dict[sym_str] = result  # 小结果，正常缓存
    else:
        logger.debug("Skipping lazy cache for %s/%s: %d MB", raw_table, sym_str, result_size // 1024 // 1024)
        # 不写回内存，下次访问重新查 DuckDB
```

**可选的 TTL 机制**（避免"一次 miss 永久占内存"）：

```python
# 用带时间戳的包装器
class _TimedCache:
    def __init__(self, df, ttl=300):
        self.df = df
        self.expires_at = time.time() + ttl

    def is_valid(self):
        return time.time() < self.expires_at
```

### 方案三: 事件/财务表的拉取式加载（取消预加载）

**核心思路**：将以下表的 `session_cache_enabled` 设为 `False`，改为按 symbol 按需加载（带懒缓存）：

| 表 | 理由 | 影响 |
|---|---|---|
| `money_flow` | 400MB 只为 raw_formatter | 需让 `raw_formatter.py` 改用 `__getattr__` 原路 |
| `equity_pledge` | 稀疏、低命中 | 保持懒缓存（数据小） |
| `repurchase` | 稀疏、低命中 | 保持懒缓存（数据小） |
| `stock_weekly` | 0 消费者 | **完全可移除，无影响** |
| `stock_monthly` | 0 消费者 | **完全可移除，无影响** |
| `index_weekly` | 0 消费者 | **完全可移除，无影响** |
| `index_monthly` | 0 消费者 | **完全可移除，无影响** |
| `shareholder` | 低命中（1 个因子）| **可移除预加载** |
| `analyst_forecast` | 仅 financial/guosheng 用 | **category-aware 后按需** |

### 方案四: 财务数据跨 session 持久化

**核心思路**：

```
data_cache/calibration/financial_normalized/
├── financial_income.parquet        # 规范化后的 income 全量
├── financial_balance.parquet       # 规范化后的 balance 全量
├── financial_cashflow.parquet      # 规范化后的 cashflow 全量
├── financial_ttm.parquet           # 预计算的 TTM 全量
└── _source_checksum.json           # 源文件 mtime + 行数 + 大小哈希
```

```python
def _should_rebuild_normalized_cache(self) -> bool:
    """检查源文件是否变化，决定是否需要重建规范化缓存"""
    checksum_path = CALIBRATION_DIR / "financial_normalized" / "_source_checksum.json"

    current_hash = self._compute_source_hash()
    if checksum_path.exists():
        cached_hash = json.loads(checksum_path.read_text())
        if cached_hash == current_hash:
            return False  # 没变，直接用
    return True

def _ensure_normalized_cache(self):
    """如果持久化缓存有效，从文件加载；否则重建"""
    if not self._should_rebuild_normalized_cache():
        for table in ("financial_income", "financial_balance", "financial_cashflow"):
            path = CALIBRATION_DIR / "financial_normalized" / f"{table}.parquet"
            df = pd.read_parquet(path)
            # 按 symbol 分组填回 _raw_cache
        return

    # 执行现有 _pre_normalize_financial() + _preload_raw_data
    # 然后持久化结果
    self._preload_raw_data(...)
    self._pre_normalize_financial()
    self._persist_normalized_cache()
```

**收益**：每次重复运行节省 30-60 秒 + 100MB 临时内存。

### 方案五: `get_stock_industry` 预加载

**代码改动**：在 `SessionDataSource.__init__` 中增加：

```python
self._preload_industry(symbols)
```

新增方法：

```python
def _preload_industry(self, symbols):
    try:
        df = self._ds.get_stock_industry()  # 全量行业数据
        if not df.empty:
            for _, row in df.iterrows():
                self._industry[str(row["symbol"]).lower()] = row.to_dict()
    except Exception:
        pass
```

### 方案六: 基于历史命中率的智能预加载

在 `data_cache/calibration/session_cache_stats/` 中持久化每张表的命中率：

```python
# Session 结束时
def persist_cache_stats(self):
    stats = self.get_cache_stats()
    stats_path = CALIBRATION_DIR / "session_cache_stats" / f"{self._end_date}.parquet"
    stats.to_parquet(stats_path)

# 下个 Session 启动时
def _should_preload_table(self, table_name) -> bool:
    recent_stats = self._load_recent_stats(days=30)
    if not recent_stats:
        return True  # 无历史数据，默认预加载
    hit_rate = recent_stats.get(table_name, {}).get("hit_rate", 1.0)
    return hit_rate >= 0.1  # 命中率低于 10% 的不预加载
```

### 方案七: "首次未命触发批量加载"——将逐 symbol 回退转为批量回退

**核心问题**：当前当 `_reader` 闭包或 `get_financial` 发生缓存未命中时，仅加载**一个 symbol** 的 DuckDB 数据。

```
Factor compute_batch 遍历 5000 个 symbol:
  sym=000001 → get_margin_trading("000001") → cache MISS → 1 次 DuckDB 单 symbol 查询 → 懒缓存 000001
  sym=000002 → get_margin_trading("000002") → cache MISS → 1 次 DuckDB 单 symbol 查询 → 懒缓存 000002
  sym=000003 → get_margin_trading("000003") → cache MISS → 1 次 DuckDB 单 symbol 查询 → 懒缓存 000003
  ... 5000 次
```

结果是：经历了 5000 次 DuckDB 单 symbol 查询才填满缓存。如果能**第一次 miss 就触发全 symbol 批量加载**：

```
Factor compute_batch 遍历 5000 个 symbol:
  sym=000001 → get_margin_trading("000001") → cache MISS
    → 触发 batch_load(table="margin_trading", symbols=ALL) → 1 次 DuckDB 批量查询
    → 缓存全部 5000 个 symbol → 返回 000001 的结果
  sym=000002 → get_margin_trading("000002") → cache HIT ✓
  sym=000003 → get_margin_trading("000003") → cache HIT ✓
  ... 全部命中
```

**实现**：给 `_raw_cache` 增加"批量加载中"标记，避免并发重复加载。

```python
_BATCH_LOADING: dict[str, threading.Event] = {}  # 类级别，跨线程同步

def _batch_load_table_on_first_miss(self, raw_table, symbol):
    """首次 miss 时触发全表批量加载，后续 miss 等待或自身触发"""
    loading_event = _BATCH_LOADING.get(raw_table)
    if loading_event is not None:
        # 另一个线程正在加载，等待它完成
        loading_event.wait()
        return self._raw_cache[raw_table].get(str(symbol).lower())

    # 自己是第一个触发的线程
    loading_event = threading.Event()
    _BATCH_LOADING[raw_table] = loading_event

    try:
        # 查一下哪些 symbol 还没被缓存
        cache_dict = self._raw_cache.get(raw_table, {})
        uncached = [
            s for s in self._symbols
            if s not in cache_dict or cache_dict[s].empty
        ]
        if not uncached:
            return cache_dict.get(str(symbol).lower())

        # 全表批量加载
        table_path = self._raw_method_map_inv.get(raw_table)
        if table_path is None:
            return None

        df = self._engine.batch_load(
            table=table_path,
            symbols=uncached,  # 只加载未缓存的 symbol
            date_col=self._get_date_col(raw_table),
            date_start=self._data_start,
            date_end=self._end_date,
        )
        if df is not None and not df.empty:
            for sym, grp in df.groupby("symbol", sort=False):
                processed = grp.reset_index(drop=True)
                processed.index = pd.to_datetime(processed[self._get_date_col(raw_table)])
                cache_dict[str(sym).lower()] = processed

        return cache_dict.get(str(symbol).lower())
    finally:
        loading_event.set()
        _BATCH_LOADING.pop(raw_table, None)
```

**在 `_reader` 闭包中的应用**：

```python
def _reader(symbol=None, start_date=None, end_date=None, **kwargs):
    ...
    if cached is None:
        self._cache_stats[raw_table]["miss"] += 1

        # === 新增：首次 miss → 批量加载 ===
        if self._batch_load_on_miss:  # config flag
            batch_result = self._batch_load_table_on_first_miss(raw_table, symbol)
            if batch_result is not None:
                if end_date or start_date:
                    return _slice_by_date(batch_result, start_date, end_date)
                return batch_result
        # === 原有 fallback 作为保底 ===
        result = getattr(self._ds, name)(symbol, ...)
        cache_dict[sym_str] = result
        return result
```

**在 `get_financial` 中的应用**：

```python
def get_financial(self, symbol, table=None, ...):
    ...
    if cached is None:
        if self._batch_load_on_miss:
            batch_result = self._batch_load_financial_on_first_miss(symbol, table)
            if batch_result is not None:
                return batch_result
        # 原有 fallback
        result = self._ds.get_financial(symbol, table=table, ...)
        ...
```

**适用范围**：

| 路径 | 当前行为 | 优化后 |
|---|---|---|
| `_reader` miss（非预加载表, 36 张表） | 逐 symbol 回退 | 首次 miss → 全表 batch 加载 |
| `get_financial` miss | 逐 symbol 回退 | 首次 miss → 全表 batch 加载 |
| `raw_formatter.py` | 显式逐 symbol 循环 | 改为先 batch 加载全量，再逐 symbol 取数 |
| Path-A 批因子 | 已用 batch 加载 OHLCV | 无需改动 |
| Path-B financial 类别 | 已预加载 | 无需改动（除非预加载被裁剪） |

**性能预期**：

| 场景 | 当前 (5000 symbol) | 优化后 (5000 symbol) | 加速比 |
|---|---|---|---|
| `north_holdings` 全量访问（禁用预加载的表） | 5000 次 DuckDB 单 symbol 查询 | 1 次 DuckDB batch 查询 | ~100x |
| `margin_trading` 全量访问 | 5000 次 | 1 次 | ~100x |
| `get_financial` 回退路径 | 5000 次 | 1 次 | ~100x |
| `raw_formatter` 遍历 | 5000 × 11 次逐 symbol 调用 | 11 次 batch 加载 + 内存遍历 | ~10-50x |

---

## 4. 实施路线图

| 优先级 | 方案 | 工作量 | 内存节省 | 时间节省 | 影响范围 |
|---|---|---|---|---|---|
| P0 | 方案三：删除 `stock_weekly/monthly/index_weekly/index_monthly` 预加载 | 小（改 1 个 bool） | ~50MB+ | ~500ms/次 | 零影响（0 消费者） |
| P0 | 方案三：`money_flow` 移出预加载 | 小（改 1 个 bool + raw_formatter 调整） | ~400MB | 0 | 需确认 raw_formatter 调用路径 |
| P1 | 方案一：Category-Aware 预加载 | 中（新增 mapping + init 分支） | ~200-600MB | ~1-5s/次 | 仅影响 `--optimize-preload` 模式 |
| P1 | 方案二：自适应懒缓存 | 中（修改 `_reader` 闭包） | ~100-500MB（隐式） | 0 | 不影响已有缓存命中路径 |
| **P1** | **方案七：首次 miss 触发 batch 加载** | **中（修改 `_reader` + `get_financial`）** | **0** | **~10-100x 回退路径加速** | **纯优化，不影响已有缓存命中** |
| P2 | 方案四：财务数据跨 session 持久化 | 大（新增 checksum + parquet 读写 + 迁移） | ~100MB | ~30-60s/次 | 需考虑并发安全 |
| P2 | 方案五：`get_stock_industry` 预加载 | 小（新增 `_preload_industry`） | <1MB | ~1-2s/次（单次查询） | 纯优化 |
| P3 | 方案六：基于命中率的动态开关 | 大（新增 stats 持久化 + 决策引擎） | ~50-200MB | ~500ms/次 | 长期运维成本 |

---

## 5. 核心结论

当前 session cache 的核心问题是**"一把梭全塞内存，永不驱逐"**。优化方向分三层：

1. **裁剪** — 删掉零消费者（weekly/monthly）和低性价比（money_flow）的预加载
2. **按需** — 引入 category-aware 预加载，只加载当前 session 需要的数据
3. **持久化** — 将跨 session 稳定的计算结果（规范化、TTM）持久化到文件，避免重复计算

这三层叠加后，预期效果：
- **峰值内存**：~800MB → ~300-400MB（裁剪 + category-aware）
- **session 启动时间**：~5-10s → ~1-3s（减少 DuckDB 查询）
- **重复运行效率**：30-60s/次 → 0s（跨 session 持久化命中时）
