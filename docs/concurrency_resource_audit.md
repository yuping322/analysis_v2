# 并发安全、资源管理与性能隐患审计

本文档从**并发安全（concurrency safety）、资源生命周期管理、隐式性能退化**的角度对 analysis_v2 代码库进行审查。

---

## 1. 无上限线程池 — `get_valuation_batch` 崩溃风险

**文件：** `analysis_v2/data/akshare_adapter.py:530-560`

```python
def get_valuation_batch(self, symbols, ...):
    result = {}
    lock = threading.Lock()

    def fetch_one(symbol):
        try:
            df = self.get_valuation(symbol, ...)
            with lock:
                result[symbol] = df
        except Exception:
            with lock:
                result[symbol] = pd.DataFrame()

    threads = []
    for symbol in symbols:
        t = threading.Thread(target=fetch_one, args=(symbol,))
        t.start()
        threads.append(t)
        time.sleep(0.05)  # 线程间间隔 50ms

    for t in threads:
        t.join()
    return result
```

### 问题

| 维度 | 具体风险 |
|------|---------|
| **线程爆炸** | 每只股票创建 1 个新线程。如果 symbols 有 1000 个，创建 1000 个线程。操作系统默认线程栈约 8MB，1000 线程消耗约 8GB 虚拟内存。 |
| **API 风暴** | 每个线程独立调用东方财富 API，无全局并发限制。1000 个并发请求极易触发 IP 封禁。 |
| **`time.sleep(0.05)` 无效** | 线程启动间隔 50ms 不等价于 API 速率限制——线程启动后持续运行，50ms 后下一个线程启动时前一个仍在请求中。实际并发度几乎等于 `symbols` 总数。 |
| **无超时** | 线程调用 `t.join()` 无超时参数。如果某个线程卡住（网络问题），整个主线程永久阻塞。 |

### 影响

- 大量股票时进程 OOM（Out of Memory）或被操作系统 OOM Killer 杀死
- 触发外部 API 限流导致批量请求全部失败
- 卡死的线程导致调用方无限期等待

### 修复方向

```python
def get_valuation_batch(self, symbols, ...):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    result = {}
    max_workers = 5  # 合理的并发上限

    def fetch_one(symbol):
        return symbol, self.get_valuation(symbol, ...)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, s): s for s in symbols}
        for future in as_completed(futures, timeout=300):
            try:
                symbol, df = future.result()
                result[symbol] = df
            except Exception as e:
                result[futures[future]] = pd.DataFrame()
    return result
```

---

## 2. DuckDB 连接泄漏 — `FactorStore._get_connection`

**文件：** `analysis_v2/core/cache/store.py:683-688`

```python
def _get_connection(self) -> duckdb.DuckDBPyConnection:
    if not hasattr(self._local, "conn") or self._local.conn is None:
        self._local.conn = duckdb.connect(database=":memory:")
        self._local.conn.execute(f"SET threads={self.duckdb_threads}")
        self._local.conn.execute(f"SET memory_limit='{self.duckdb_memory}'")
    return self._local.conn
```

### 问题

- DuckDB 连接 **创建后从不关闭**。`threading.local` 保证了每个线程有独立连接，但这些连接在 `FactorStore` 生命周期内永驻内存。
- DuckDB `:memory:` 数据库默认内存限制 `4GB`（配置项）。如果进程长时间运行（如日批处理 + 多因子计算），每个线程累积的 DuckDB 实例不会释放其内部缓存。
- 没有 `close()` 或 `__del__` 方法清理连接。

### 影响

- 长时间运行的进程（如 daemon / 服务化部署）内存泄漏逐步累积
- 如果多个 `FactorStore` 实例存在（测试中很常见），连接数成倍增长

### 修复方向

```python
def _get_connection(self) -> duckdb.DuckDBPyConnection:
    if not hasattr(self._local, "conn") or self._local.conn is None:
        self._local.conn = duckdb.connect(database=":memory:")
        self._local.conn.execute(f"SET threads={self.duckdb_threads}")
        self._local.conn.execute(f"SET memory_limit='{self.duckdb_memory}'")
    return self._local.conn

def close(self):
    """关闭当前线程的 DuckDB 连接"""
    if hasattr(self._local, "conn") and self._local.conn is not None:
        try:
            self._local.conn.close()
        except Exception:
            pass
        self._local.conn = None

def __del__(self):
    self.close()
```

---

## 3. SQL 注入 — `FactorStore.read` 和 `read_range`

**文件：** `analysis_v2/core/cache/store.py:469-493`

```python
def read(self, date, category, symbols=None, factors=None):
    conn = self._get_connection()
    cols = ", ".join(f'"{f}"' for f in factors) if factors else "*"
    sql = f'SELECT {cols} FROM read_parquet(\'{parquet_path}\')'

    if symbols:
        index_col = self._get_index_column(conn, parquet_path)
        sym_str = ", ".join(f"'{s}'" for s in symbols)
        sql += f' WHERE "{index_col}" IN ({sym_str})'
```

### 问题

`symbol` 值被直接嵌入 SQL 字符串，只用单引号包裹，没有转义：

```python
sym_str = ", ".join(f"'{s}'" for s in symbols)
```

如果 `symbols` 中包含恶意构造的字符串，如：

```python
symbols = ["000001.SZ', '000002.SZ'); DROP TABLE factors; --"]
```

生成的 SQL 会变成：

```sql
SELECT * FROM read_parquet('...') WHERE "symbol" IN ('000001.SZ', '000002.SZ'); DROP TABLE factors; --')
```

### 影响

虽然实际攻击路径较深（需要控制 symbol 参数），但作为框架代码应防御性编程。任何用户输入或外部数据拼入 SQL 都应使用参数化查询。

### 修复方向

使用 DuckDB 的参数化查询：

```python
if symbols:
    placeholders = ", ".join("?" for _ in symbols)
    sql += f' WHERE "{index_col}" IN ({placeholders})'
    return conn.execute(sql, symbols).fetchdf()
```

---

## 4. 全量文件读索引 — `_get_index_column`

**文件：** `analysis_v2/core/cache/store.py:690-703`

```python
def _get_index_column(self, conn, parquet_path):
    df = pd.read_parquet(parquet_path)  # 加载整个文件到内存
    idx_name = df.index.name
    if idx_name:
        return idx_name
    # ... 遍历列名
    return df.columns[0]
```

### 问题

- 每次调用 `read()` 或 `read_range()` 都需要调用此方法来确定索引列名
- `pd.read_parquet()` **将整个 parquet 文件读入内存**，即使只需要知道一个列名
- 对于包含数千只股票、数十个因子的大文件，单次调用即可消耗数百 MB 内存
- DuckDB 本身可以通过 `DESCRIBE` 查询元数据，无需加载全文件

### 影响

- `read()` 操作的内存峰值远大于实际需要（加载全文件只为探测列名）
- 在大文件场景下成为内存瓶颈

### 修复方向

利用 DuckDB 元数据查询，无需加载数据：

```python
def _get_index_column(self, conn, parquet_path):
    # 只读元数据，不加载数据
    result = conn.execute(
        f"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{parquet_path}'))"
    ).fetchdf()
    # ... 使用元数据推断
```

或使用固定列名约定（如始终使用 `symbol` 作为索引列名）。

---

## 5. `compute_all_technical` 重复计算

**文件：** `analysis_v2/factors/batch_compute.py:295-370`

```python
def compute_all_technical(df, target_date=None):
    # MA (4 种窗口)
    for w in [5, 10, 20, 60]:
        all_results.append(compute_ma(df, w))

    # EMA (3 种窗口)
    for w in [5, 10, 20]:
        all_results.append(compute_ema(df, w))

    # 动量 (4 种窗口)
    for w in [5, 10, 20, 60]:
        all_results.append(compute_momentum(df, w))

    # HHV / LLV (各 2 种窗口)
    for w in [20, 60]:
        all_results.append(compute_hhv(df, w))
        all_results.append(compute_llv(df, w))

    # ... 偏差不止这些
```

### 问题

- 每个 `compute_*` 函数都独立执行 `df.groupby("symbol")[price_col].transform(...)`
- 对于 60 日 MA 和 60 日动量，底层都扫描了同一列数据
- 每个函数返回 `df[["date", "symbol"]].copy()`，创建大量中间 DataFrame
- 最后用 `for col in cols_to_add: merged[col] = result_df[col].values` 逐列赋值合并，但 `result_df[col].values` 假设所有结果形状完全一致（按 date+symbol 排序后的行序对齐），如果某个 symbol 数据不完整，这个赋值会把错误的值对齐到错误的行

### 影响

- 计算全量技术指标时，同一列数据被 groupby 扫描 10+ 次
- 中间 DataFrame 导致内存峰值翻倍
- 行数不对齐时产生静默数据错误

### 修复方向

使用一次 groupby，在单次分组内计算所有需要的指标：

```python
def compute_all_technical(df, target_date=None):
    grouped = df.groupby("symbol")
    results = df[["date", "symbol"]].copy()

    def compute_all(group):
        row = {}
        close = group["close"]
        for w in [5, 10, 20, 60]:
            row[f"ma_{w}"] = close.rolling(w).mean()
            row[f"momentum_{w}"] = close / close.shift(w) - 1
            row[f"hhv_{w}"] = group["high"].rolling(w).max()
            row[f"llv_{w}"] = group["low"].rolling(w).min()
        # ... 其他指标
        return pd.DataFrame(row)

    all_metrics = grouped.apply(compute_all).reset_index(level=0, drop=True)
    results = pd.concat([results, all_metrics], axis=1)
    # ...
```

---

## 6. `DataSourceContext` 全局单例竞态条件

**文件：** `analysis_v2/data/abstract_data_source.py:572-604`

```python
class DataSourceContext:
    _data_source: Optional[AbstractDataSource] = None

    @classmethod
    def set_data_source(cls, data_source):
        cls._data_source = data_source  # 无锁

    @classmethod
    def get_data_source(cls):
        if cls._data_source is None:
            raise RuntimeError("数据源未初始化")
        return cls._data_source  # 无锁
```

### 问题

- 全局可变状态，无任何同步保护
- 多线程环境下，线程 A 调用 `set_data_source()` 的同时线程 B 调用 `get_data_source()`，可能读到不一致状态
- 不同模块可能在运行时切换数据源（如测试与生产之间），导致其他正在运行的计算使用错误的数据源
- 测试中使用 `DataSourceContext.reset()` 后如果不谨慎，会影响并行测试

### 影响

- 多线程批量计算中，数据源可能在计算中途被切换
- 并行测试（`pytest -n auto`）间互相干扰

### 修复方向

使用 `threading.local()` 替代全局单例，或使用读写锁保护：

```python
class DataSourceContext:
    _local = threading.local()

    @classmethod
    def set_data_source(cls, data_source):
        cls._local.data_source = data_source

    @classmethod
    def get_data_source(cls):
        ds = getattr(cls._local, 'data_source', None)
        if ds is None:
            raise RuntimeError("数据源未初始化")
        return ds
```

---

## 7. `DataCache` 内存淘汰策略缺陷

**文件：** `analysis_v2/core/cache/memory.py`

```python
def put(self, key, value):
    with self._lock:
        if len(self._cache) >= self.max_items:
            self._evict_oldest()
        self._cache[key] = (time.time(), value)

def _evict_oldest(self):
    oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
    del self._cache[oldest_key]
```

### 问题

- 只淘汰 1 个条目。在高并发场景下，`put()` 和 `_evict_oldest()` 虽然被锁保护，但 `len(self._cache)` 检查和 `put` 之间没有溢出保护——极端情况下缓存可以短暂超过 `max_items`
- `_evict_oldest()` 使用 `min()` 遍历整个字典，时间复杂度 O(n)。当缓存接近 `max_items`（默认 2000）时，每次 `put` 都要扫描 2000 个条目找最旧的
- 没有处理 DataFrame 引用计数——如果缓存的 DataFrame 被其他代码引用并修改，缓存中的值也会被修改（pandas DataFrame 是可变对象），尽管 `cached_fetch` 装饰器有 `.copy()` 保护，但 `get_data_cache().put()` 的直接调用者可能忘记保护
- 缓存 key 使用 MD5 截断到 16 位，存在碰撞风险（虽然极小）

### 影响

- 高吞吐场景下缓存淘汰成为 CPU 瓶颈
- DataFrame 可变性导致缓存污染（间接使用场景）

### 修复方向

- 使用 `collections.OrderedDict` 实现 O(1) 的 LRU 淘汰
- 每次淘汰至少 10% 的条目而非仅 1 个，降低淘汰频率

---

## 8. `FileLock` 不完整释放

**文件：** `analysis_v2/core/cache/store.py:29-82`

```python
class FileLock:
    def release(self):
        if self._lock_file:
            if self._is_windows:
                try:
                    msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass  # 吞没异常
            else:
                try:
                    fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass  # 吞没异常
            self._lock_file.close()
            self._lock_file = None
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
```

### 问题

- `release()` 中所有异常都被静默吞没（`except OSError: pass`），包括 `close()` 失败的情况
- 如果 `acquire()` 成功但 `release()` 的 `unlink()` 失败，`.lock` 文件残留。下次 `acquire()` 会尝试打开这个文件并加锁，如果残留文件被其他进程锁定（极端情况），会导致死锁
- `__exit__` 不检查 `__enter__` 是否成功（`acquire()` 超时返回 `False`），如果未获取到锁仍会调用 `release()`

```python
def __exit__(self, *args):
    self.release()  # 即使 acquire() 失败也会执行
```

在 `release()` 中：

```python
def release(self):
    if self._lock_file:  # acquire() 失败时 _lock_file 为 None，安全
```

这里的检查是安全的，但缺少日志——调用方不会知道锁未被释放。

### 影响

- 异常被吞没后，锁状态不一致难以调试
- 残留 `.lock` 文件在容器化/云环境中可能跨进程复用

---

## 9. `compute_batch` 中 `.values` 隐式假设

**文件：** `analysis_v2/factors/batch_compute.py:93-96`

```python
macd_df = _apply_per_symbol(grouped, _macd_group)
result["macd_dif"] = macd_df["macd_dif"].values
result["macd_dea"] = macd_df["macd_dea"].values
result["macd_hist"] = macd_df["macd_hist"].values
```

以及类似的 `compute_boll`、`compute_kdj`、`compute_adx` 等函数都使用 `.values` 直接赋值。

### 问题

- `.values` 返回 numpy 数组，丢弃索引信息
- 假设 `macd_df` 的行序与 `result` 完全一致
- 如果 `_apply_per_symbol` 内部 `pd.concat` 返回的索引顺序与 `df` 不一致，值会被错误对齐
- `_apply_per_symbol` 使用 `result.index = group.index` 重新赋值索引，然后 `pd.concat(parts).reindex(grouped.obj.index)`，理论上应对齐，但在极端情况下（如空分组、NaN 索引）仍可能出问题

### 影响

- 静默数据错位，难以检测
- 当单股票数据有缺失行时（停牌、停牌后恢复），对齐可能出错

### 修复方向

使用基于索引的赋值而非 `.values`：

```python
result["macd_dif"] = macd_df["macd_dif"].reindex(result.index)
```

---

## 10. 缺失 `__del__` 和资源清理 — 多个场景

### 10.1 `FactorStore` 不关闭 DuckDB 连接

已在第 2 节详述。

### 10.2 `AKShareDataSource` 不管理 HTTP 连接池

`AKShareDataSource` 内部调用 `akshare` 库，akshare 使用 `requests` 发 HTTP 请求。每次调用创建新的 `requests.Session`（akshare 内部行为），没有复用连接池。

### 10.3 `DataCache` 不清理

`DataCache` 有 `invalidate()` 方法但从未在缓存满或 TTL 过期时自动调用（只在新 `put` 时触发一次淘汰）。如果调用模式是 `get` 多 `put` 少，过期条目永远不会被清理，直到下一次 `put` 触发淘汰。

### 影响

- HTTP 连接堆积导致文件描述符耗尽
- 缓存条目在只读期持续占用内存

---

## 总结

| # | 问题 | 严重程度 | 影响范围 |
|---|------|---------|---------|
| 1 | 无上限线程池 (`get_valuation_batch`) | **高** | 批量计算崩溃 |
| 2 | DuckDB 连接泄漏 | **高** | 长时间运行内存泄漏 |
| 3 | SQL 注入 (`FactorStore.read`) | **中** | 数据安全风险 |
| 4 | 全量文件读索引 | **中** | 内存峰值翻倍 |
| 5 | 重复计算 (`compute_all_technical`) | **中** | CPU/内存效率 |
| 6 | 全局单例竞态 (`DataSourceContext`) | **中** | 多线程/并行测试 |
| 7 | 缓存淘汰策略缺陷 | **低** | 高吞吐性能 |
| 8 | FileLock 不完整释放 | **低** | 异常路径调试困难 |
| 9 | `.values` 隐式假设 | **低** | 数据对齐风险 |
| 10 | 资源清理缺失 | **中** | 多场景泄漏 |
