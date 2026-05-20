# 资源管理问题详细报告

## 高严重程度问题

### 1. DuckDB 共享连接线程不安全

**文件**: `factor_batch/duckdb_parquet.py`
**行号**: 26-36, 86, 104, 116

```python
def get_shared_connection() -> duckdb.DuckDBPyConnection:
    global _shared_conn
    if _shared_conn is None:
        with _shared_conn_lock:  # 仅初始化时加锁
            if _shared_conn is None:
                _shared_conn = duckdb.connect(":memory:")
    return _shared_conn  # 后续查询无锁保护
```

**问题**: DuckDB 的 `:memory:` 连接在多线程并发执行查询时可能导致竞态条件。

---

### 2. 写锁字典无限增长

**文件**: `factor_batch/_pipeline_helpers.py`
**行号**: 22-30

```python
_write_locks: dict[str, threading.Lock] = {}  # 永不清理
_write_locks_ctl = threading.Lock()

def get_write_lock(file_path: str) -> threading.Lock:
    with _write_locks_ctl:
        if file_path not in _write_locks:
            _write_locks[file_path] = threading.Lock()
        return _write_locks[file_path]
```

**问题**: 锁对象会无限累积导致内存泄漏。

---

### 3. DuckDB 连接从未关闭

**文件**: `factor_batch/duckdb_parquet.py`
**行号**: 39-48

**问题**: `close_shared_connection()` 函数存在但从未被调用，`:memory:` 连接会存活至进程结束。

---

### 4. QLIB因子缓存无限增长

**文件**: `factors/qlib_factors.py`
**行号**: 39

```python
_QLIB_FACTOR_CACHE: dict = {}  # 无大小限制
```

**问题**: 虽然存在 `clear_qlib_cache()` 但从未被自动调用。

---

### 5. DataCubeRegistry 缓存无限增长

**文件**: `factor_batch/data_cube.py`
**行号**: 630-637

```python
class DataCubeRegistry:
    _store: ClassVar[dict[str, pd.DataFrame]] = {}  # 无界字典
```

**问题**: 每次 `register()` 调用都会添加新条目，无大小限制或淘汰机制。

---

## 中严重程度问题

### 6. 财务缓存模块无清理机制

**文件**: `core/fin_cache.py`
**行号**: 23-28, 54-79

```python
_norm_income_cache: dict[tuple[str, int, int], Any] = {}
_norm_balance_cache: dict[tuple[str, int, int], Any] = {}
_norm_cashflow_cache: dict[tuple[str, int, int], Any] = {}
_col_cache: dict[tuple[str, int, int, tuple], Any] = {}
_ttm_cache: dict[tuple[str, int, int], Any] = {}
```

**问题**: 所有缓存均无大小限制。

---

### 7. _shared_conn_lock 仅保护初始化

**文件**: `factor_batch/duckdb_parquet.py`
**行号**: 28-36

**问题**: 双检查锁定模式在初始化后正确使用，但一旦连接创建完成，所有后续的 `execute()` 调用都在无锁状态下执行。

---

### 8. DuckDB 连接在并发环境下的 execute 调用

**文件**: `factor_batch/_pipeline_core.py:68, 841, 853`
**文件**: `factor_batch/_pipeline_io.py:213`
**文件**: `factor_batch/data_normalize.py:223`

**问题**: 多处 `con.execute(sql).df()` 调用使用共享连接但没有同步保护。

---

### 9. Phase2Cache 上下文变量可能泄漏

**文件**: `factor_batch/phase2_cache.py`
**行号**: 20-22, 195-234

```python
_cache_var: contextvars.ContextVar[Phase2Cache | None] = contextvars.ContextVar(
    "phase2_cache", default=None
)
```

**问题**: 如果计算被中断，`reset(token)` 可能不会执行。

---

### 10. 进程池资源可能未正确释放

**文件**: `factors/base.py`
**行号**: 268-299

**问题**: `ProcessPoolExecutor` 在异常情况下可能未正确清理。

---

## 低严重程度问题

### 11. AI因子 CSV缓存大小限制可能不足

**文件**: `factors/ai_gen_factors.py`
**行号**: 245-246, 282-283

**问题**: `_CACHE_MAXSIZE=500` 限制，但CSV文件可能很大。

---

### 12. backfill.py 循环读取 parquet 未使用上下文管理器

**文件**: `factor_batch/backfill.py`
**行号**: 90-102

**问题**: pandas 自动关闭，但不符合显式资源管理最佳实践。

---

### 13. PanelStore 一次性加载所有数据到内存

**文件**: `factor_batch/panel_store.py`
**行号**: 96-150

**问题**: 对于长区间+多股票场景可能OOM。

---

### 14. 缺少共享连接的生命周期管理

**文件**: `factor_batch/_pipeline_core.py`
**行号**: 222-235

**问题**: `build_ohlcv_cube` 有 try/finally 正确关闭，但 `get_shared_connection()` 返回的连接从未关闭。

---

## 修复建议

| 优先级 | 问题 | 修复方案 |
|--------|------|----------|
| P0 | DuckDB 共享连接 | 为所有 `execute()` 添加锁保护或使用连接池 |
| P0 | `_write_locks` 无限增长 | 实现 LRU 淘汰或定期清理 |
| P1 | DataCubeRegistry 缓存 | 添加大小限制和 LRU 淘汰 |
| P1 | QLIB因子缓存 | 实现自动清理机制 |
| P2 | 财务缓存 | 添加大小限制 |
