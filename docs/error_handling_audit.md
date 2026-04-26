# 错误处理与输入校验审计报告

本文档从**错误处理、防御性编程、输入校验**的角度对 analysis_v2 代码库进行审查，识别存在的风险点和改进建议。

---

## 1. 异常静默吞没（Silent Exception Swallowing）

代码中存在大量 `except Exception: continue` 模式，异常信息被完全丢弃，调用方无法得知错误原因，调试极其困难。

### 1.1 `factors/api/core.py:214-230` — `get_factor_kanban_values`

```python
for symbol in stocks:
    try:
        calc_result = factor_instance.compute(symbol=symbol, end_date=date, count=60)
        if isinstance(calc_result, pd.Series) and not calc_result.empty:
            result.loc[symbol, factor_name] = calc_result.iloc[-1]
        ...
    except Exception:
        continue  # ← 所有异常被静默吞没
```

**风险：** 如果某个股票的因子计算因数据源异常、网络超时或逻辑 bug 失败，不会有任何记录。看板结果看起来正常，但实际上缺失了部分数据，用户无法察觉。

**建议：** 至少记录警告日志，收集失败统计：

```python
except Exception as e:
    logger.warning("Kanban factor '%s' failed for %s: %s", factor_name, symbol, e)
    failed_count += 1
```

### 1.2 `factors/api/core.py:285-305` — `get_factor_stats`

```python
for symbol in stocks:
    try:
        calc_result = factor_instance.compute(...)
        ...
    except Exception:
        continue  # ← 同样静默吞没
```

**风险：** 分位数统计中部分股票静默缺失，导致分位数组合的代表性下降，且无法诊断。

### 1.3 `factors/base.py:1011-1026` — `compute_factors`

```python
for name in factor_names:
    try:
        factor = FactorRegistry.get(name)
        ...
    except Exception:
        result[name] = pd.Series(dtype=float)  # ← 静默返回空序列
```

**风险：** 请求多个因子时，部分因子因错误返回空值，但调用方只拿到空序列，不知道发生了什么。

### 1.4 `factors/preprocess.py:283-289` — `neutralize_cross_section`

```python
try:
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X, y)
    resid = y - model.predict(X)
    result_df.loc[date, common_symbols] = resid
except Exception:
    result_df.loc[date, common_symbols] = y - y.mean()  # ← 静默降级
```

**风险：** 中性化退化到简单去均值，但没有任何警告。下游分析可能得到错误的因子信号。

---

## 2. SQL 注入风险

### 2.1 `core/cache/store.py:205-216` — `merge` 方法

```python
paths_str = ", ".join(f"'{f}'" for f in done_files)
sql = f"""
    COPY (
        SELECT * FROM read_parquet([{paths_str}], union_by_name=true)
        ORDER BY "{index_name}"
    ) TO '{target_path}' (FORMAT PARQUET, COMPRESSION 'snappy')
"""
```

**风险：** `paths_str`、`index_name`、`target_path` 直接拼接到 SQL 字符串。虽然当前数据来源是文件系统路径（非用户输入），但如果路径中包含特殊字符（单引号等），会导致 SQL 语法错误或潜在的注入问题。

### 2.2 `core/cache/store.py:322-329` — `read` 方法

```python
cols = ", ".join(f'"{f}"' for f in factors) if factors else "*"
sql = f'SELECT {cols} FROM read_parquet(\'{parquet_path}\')'
if symbols:
    sym_str = ", ".join(f"'{s}'" for s in symbols)
    sql += f' WHERE "{index_col}" IN ({sym_str})'
```

**风险：** `symbols` 中的股票代码直接拼入 SQL。虽然当前是内部系统，但这种模式不应出现在任何生产代码中。

**建议：** 使用 DuckDB 的参数化查询：

```python
sql = f'SELECT {cols} FROM read_parquet(?) WHERE "{index_col}" IN ({placeholders})'
conn.execute(sql, [str(parquet_path)] + symbols)
```

---

## 3. 输入校验缺失

### 3.1 日期格式无校验

`daily_job/runner.py` 直接使用用户传入的日期：

```python
date = args.date or datetime.now().strftime("%Y-%m-%d")
result = run_daily(date=date, ...)
```

`run_daily` 中直接用于 `store.exists(date, ...)` 和 `loader.load_all(date, ...)`。如果传入 `"2026/04/26"` 或 `"today"`，会产生不可预期的行为。

**建议：** 在入口处校验日期格式：

```python
import re
if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
    raise ValueError(f"Invalid date format: {date}, expected YYYY-MM-DD")
```

### 3.2 `core/utils.py:96-99` — `normalize_date` 无异常处理

```python
def normalize_date(date):
    if date is None:
        return None
    if isinstance(date, str):
        return pd.Timestamp(date)  # ← 无效字符串会抛 ValueError
    return pd.Timestamp(date)
```

调用方如果传入 `"not-a-date"`，`pd.Timestamp` 会抛出 `ValueError`，但没有被捕获或转换为有意义的错误信息。

### 3.3 `factors/batch_compute.py` 缺少列存在性校验

`compute_macd`、`compute_atr` 等多数函数检查了 `df.empty`，但只有 `compute_vol_ratio` 检查了必需列：

```python
# compute_vol_ratio 有检查：
if "volume" not in df.columns:
    raise ValueError(...)

# compute_atr 没有检查：
def _atr_group(g):
    return atr(g["high"], g["low"], g["close"], window)  # ← 列不存在时 KeyError
```

**建议：** 在入口处统一校验输入 DataFrame 的列结构。

---

## 4. 空值/边界条件处理不一致

### 4.1 `factors/industry.py` 列名推断过于宽松

```python
if "symbol" not in industry_data.columns or "industry" not in industry_data.columns:
    if len(industry_data.columns) >= 2:
        industry_data = industry_data.iloc[:, :2].copy()
        industry_data.columns = ["symbol", "industry"]  # ← 盲目假设前两列就是 symbol/industry
    else:
        industry_data = pd.DataFrame({"symbol": symbols, "industry": "Unknown"})
```

如果传入的 DataFrame 前两列不是 symbol 和 industry（例如是 `["date", "close"]`），会生成完全错误的行业映射。

### 4.2 `factors/pipeline.py:_filter_nan` 分母中的 magic number

```python
nan_ratio = sum(df[col].isna().sum() for df in results.values()) / (
    sum(len(df) for df in results.values()) + 1e-10  # ← 1e-10 是防御性 magic number
)
```

使用 `1e-10` 防止除零是可取的，但如果 `results` 为空已经在前面 `if not results` 处处理，那么这个 magic number 实际上不会生效。这种防御性代码应加注释说明意图。

### 4.3 `core/utils.py:safe_divide` 类型分支冗余

```python
if isinstance(a, pd.Series) and isinstance(b, pd.Series):
    result = a / b
    result = result.where(np.isfinite(result), fill_value)
elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
    result = np.divide(a, b)
    result = np.where(np.isfinite(result), result, fill_value)
elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):  # ← 这个分支永远不会执行
    ...
```

第三个分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 永远不会执行，因为如果 `b` 是 ndarray，第二个分支已经捕获了；如果 `a` 是 Series，第一个分支已经检查过两个都是 Series 的情况。

---

## 5. 线程安全问题

### 5.1 `FactorRegistry` 部分操作缺少锁保护

`FactorRegistry` 使用 `threading.RLock()` 保护注册操作，但 `get`、`list_factors`、`compute_factors_batch` 等读取操作未加锁：

```python
@classmethod
def get(cls, name: str) -> Optional[FactorBase]:
    name_lower = name.lower()
    name = cls._aliases.get(name_lower, name_lower)  # ← 读 _aliases 无锁
    return cls._factors.get(name)                      # ← 读 _factors 无锁
```

在 Python GIL 下，dict 的 get 是线程安全的，但如果未来有写操作（如在 get 中懒加载），就可能出问题。更危险的是 `list_factors`：

```python
@classmethod
def list_factors(cls, category: Optional[str] = None) -> List[str]:
    factors = list(cls._factors.keys())
    if category:
        factors = [f for f in factors if cls._factors[f].category == category]
    return factors
```

这里迭代 `cls._factors` 的同时，另一个线程可能正在修改它（通过注册操作），在极端情况下可能抛出 `RuntimeError: dictionary changed size during iteration`。

### 5.2 `ExpressionFactor._expression_funcs` 全局可变

```python
@classmethod
def register_func(cls, name: str, func: Callable) -> None:
    cls._expression_funcs[name] = func  # ← 类级别可变状态，无锁
```

`_expression_funcs` 是类级别的可变字典，多线程注册或使用时可能产生竞态条件。

---

## 6. 资源泄漏风险

### 6.1 `core/cache/store.py:FileLock.acquire` 锁文件未清理

```python
def acquire(self) -> bool:
    while True:
        try:
            self._lock_file = open(self.lock_path, "w")
            ...
            return True
        except (IOError, OSError):
            if self._lock_file:
                self._lock_file.close()
                self._lock_file = None
            ...
```

如果 `fcntl.flock()` 成功但后续写入失败（虽然不太可能），锁文件会被留在文件系统中。`release()` 方法使用 `unlink(missing_ok=True)` 会清理，但如果进程被 kill（SIGKILL），锁文件会残留。

### 6.2 DuckDB 连接未关闭

`core/cache/store.py:520-525` 中每个线程创建 DuckDB 连接但从未关闭：

```python
def _get_connection(self) -> duckdb.DuckDBPyConnection:
    if not hasattr(self._local, "conn") or self._local.conn is None:
        self._local.conn = duckdb.connect(database=":memory:")
        ...
    return self._local.conn
```

线程结束时，`:memory:` 数据库会被垃圾回收，但在长生命周期进程中，连接对象会持续存在直到进程退出。

---

## 7. 日志策略不一致

代码中混用三种日志方式：

| 方式 | 位置 | 问题 |
|------|------|------|
| `logging.getLogger().warning(...)` | `factors/base.py` | 推荐做法 |
| `warnings.warn(...)` | `factors/northbound.py` | 需要用户显式处理 warning filter |
| `print(...)` | `daily_job/runner.py:134` | 绕过日志系统，无法控制输出目标 |

`runner.py:134` 中 `print(f"\nResult: {result}")` 会直接打印到 stdout，在日志文件开启时，这部分输出不会进入日志文件。

---

## 8. 错误恢复策略缺失

### 8.1 `daily_job/runner.py` 单点失败

```python
loader.load_all(date, symbols)
if not loader.has_data:
    logger.error("No daily data loaded, aborting")
    return {"status": "error", "reason": "no_daily_data"}
```

如果 `load_all` 中部分股票数据加载失败（如网络超时），但其他股票成功，`has_data` 仍为 `True`，后续计算会混入部分股票的数据，用户不会得到关于数据完整性的警告。

### 8.2 `factors/base.py:_fetch_ohlcv` 无超时/重试

```python
def _fetch_ohlcv(self, symbol, end_date, kwargs, default_count=100, warmup=50):
    count = kwargs.get("count")
    fetch_count = max(count + warmup, default_count) if count else default_count
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count
```

直接调用数据源获取，没有超时、重试或缓存降级机制。如果数据源响应慢或暂时不可用，整个因子计算链路会阻塞或失败。

---

## 总结

| 类别 | 严重程度 | 数量 | 典型问题 |
|------|----------|------|----------|
| 异常静默吞没 | 高 | 46 处/16 个文件 | `except Exception:` 无日志（risk.py 10 处, sentiment.py 9 处, custom.py 4 处最多） |
| SQL 注入风险 | 中 | 3+ 处 | 字符串拼接构造 SQL |
| 输入校验缺失 | 中 | 5+ 处 | 日期格式、列存在性、类型检查 |
| 空值/边界条件 | 低 | 4+ 处 | 宽松推断、magic number、冗余分支 |
| 线程安全 | 中 | 3+ 处 | 读操作无锁、全局可变状态 |
| 资源泄漏 | 低 | 2+ 处 | 锁文件残留、DB 连接未关闭 |
| 日志不一致 | 低 | 3 种方式混用 | `print` 与 `logging` 混用 |
| 错误恢复 | 高 | 2+ 处 | 部分失败无警告、无重试机制 |

建议优先处理：**异常静默吞没**（46 处分布在 16 个文件中）和**错误恢复策略缺失**，这两类问题在生产环境中最难诊断、影响最大。
