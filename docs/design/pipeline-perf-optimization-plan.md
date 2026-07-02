# Pipeline 性能优化方案
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 基于 2026-05-23 运行数据分析：19 dates × 717 factors × ~5500 symbols = 208164 rows
> 总耗时 2211s，其中 Write I/O 52% (1149s), Compute 46% (1016s)

---

## 1. 问题总览

| 阶段 | 耗时 | 占比 | 瓶颈 |
|------|------|------|------|
| stage2_file_groups | 2148.8s | 97% | **write 1142.8s + compute 988.0s** |
| ├─ compute | 988.0s | 45% | financial 920.5s 占 compute 的 93% |
| ├─ fillna | 0.5s | 0.02% | 无问题 |
| └─ write | 1142.8s | 52% | **normalize_output + merge + parquet 序列化** |
| stage2_raw | 20.6s | 1% | 无问题 |
| stage2_cross_sectional | 17.3s | 0.8% | 无问题 |
| stage3_write | 1.7s | 0.08% | 无问题 |
| CLI setup_datasource | 11.6s | 0.5% | 串行初始化 |
| classify_factors | 4.8s | 0.2% | 逐因子实例化 |

**核心结论**：52% 的时间花在写 parquet，其中大量是可避免的重复 CPU 操作（normalize_output copy、merge、类型转换）。

---

## 2. P0：Stage 2 Write 路径优化（预计节省 500-700s）

### 2.1 问题：`normalize_output` 每次写盘全量 copy + 类型转换

**位置**：`data_normalize.py:143-199`、`pipeline.py:40-47`

**现状**：
```python
def normalize_output(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()                       # 深拷贝 5000×717 的 DataFrame
    result = result.loc[:, ~result.columns.duplicated(keep="last")]  # 去重列扫描
    for col in id_cols:                      # date/symbol → str
        result[col] = result[col].astype(str)
    for col in factor_cols:                  # 逐列 to_numeric
        result[col] = pd.to_numeric(result[col])
    result = result.dropna(axis=1, how="all")  # 全 NaN 列检测
    return result
```

调用链：`_write_factors` → `_write_factor_result` → `normalize_output` + `to_parquet`。
每写一个 date 的一个 category 都调用一次。19 dates × 12 categories = 228 次。

**问题分析**：
- `df.copy()` 是最大开销：~5500 rows × 717 cols × 8 bytes ≈ 30MB，但包含引用追踪和 BlockManager 创建
- 逐列 `pd.to_numeric` 对已经是 float64 的列无意义（factor 计算输出就是 float64）
- 逐列 `astype(str)` 对 date/symbol 也无意义（计算阶段已确保类型）
- `dropna(axis=1, how="all")` 扫描所有列的 null 情况，O(ncols × nrows)

**修复方案**：

```python
def normalize_output_fast(df: pd.DataFrame) -> pd.DataFrame:
    """精简版 normalize：跳过不必要的 copy 和类型转换。"""
    if df.empty:
        return df

    # 去重列（不 copy，inplace）
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="last")]

    # 确保列顺序 [date, symbol, ...sorted factor cols...]
    id_cols = ["date", "symbol"]
    factor_cols = sorted(
        [c for c in df.columns if c not in id_cols], key=str.lower
    )
    ordered = [c for c in (id_cols + factor_cols) if c in df.columns]
    if ordered != list(df.columns):
        df = df[ordered]

    # 只在类型不匹配时转换，避免无条件 to_numeric
    for col in id_cols:
        if col in df.columns and not pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str)

    for col in factor_cols:
        if col not in df.columns or col.startswith("raw_"):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except (ValueError, TypeError):
                pass

    # 全 NaN 列检测：用 count() 代替 dropna，避免创建新 DataFrame
    null_counts = df.isnull().all(axis=0)
    if null_counts.any():
        df = df.loc[:, ~null_counts]

    return df
```

关键改进：
1. **不 copy**：直接在传入的 df 上操作（调用方已在 `_slice_one_date` 中创建了新 DataFrame，不需要再保护原数据）
2. **条件类型转换**：只有非 string/numeric 时才转换，跳过 99% 的列
3. **`isnull().all()` 替代 `dropna`**：避免创建中间 DataFrame

### 2.2 问题：`_extract_date_from_panels` 的 O(N) 次 merge

**位置**：`pipeline.py:933-980`

**现状**：
```python
frames: list[pd.DataFrame] = []
for factor_name, panel in results.items():
    ...
    long_df = row.stack(future_stack=True).reset_index()
    long_df.columns = ["date", "symbol", factor_name]
    frames.append(long_df)

result_df = frames[0]
for f in frames[1:]:
    result_df = result_df.merge(f, on=["date", "symbol"], how="outer")  # O(N) merges
```

717 个因子，分 `factor_batch_size=40` 的批次计算，每批 40 个因子的 panel 需要 merge。
但 `_write_multi_date_slices` 在写入时，对每个 date 都调用一次 `_extract_date_from_panels`，
而 `all_res` 包含的是累积了多批次的全部因子 panel。

**核心问题**：对 19 个日期，每个日期都要对 717 个 panel 做 stack → merge。每次 merge 创建新的 DataFrame，逐次膨胀。

**修复方案**：用 concat + pivot 代替逐步 merge

```python
def _extract_date_from_panels_fast(
    results: dict[str, pd.DataFrame],
    date_str: str,
    symbols: list[str],
) -> pd.DataFrame:
    """从面板提取单日期，使用 concat 代替逐步 merge。"""
    chunks: list[pd.DataFrame] = []

    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue

        # 提取目标日期的行
        if isinstance(panel.index, pd.DatetimeIndex):
            target_dt = pd.to_datetime(date_str)
            row = panel.loc[panel.index.normalize() == target_dt.normalize()]
        else:
            idx_str = panel.index.astype(str)
            if date_str in idx_str.values:
                row = panel.loc[idx_str == date_str]
            else:
                row = panel.iloc[-1:]

        if row.empty:
            continue

        # stack → long format，只保留 (date, symbol, factor_name)
        long_df = row.stack(future_stack=True).reset_index()
        long_df.columns = ["date", "symbol", factor_name]
        long_df["date"] = date_str
        long_df = long_df[long_df["symbol"].isin(symbols)]
        long_df = long_df.drop_duplicates(subset=["date", "symbol"])
        if not long_df.empty:
            chunks.append(long_df)

    if not chunks:
        if symbols:
            return pd.DataFrame({"date": [date_str] * len(symbols), "symbol": symbols})
        return pd.DataFrame()

    if len(chunks) == 1:
        return chunks[0]

    # 一次性 concat + groupby.first() 代替逐步 merge
    all_data = pd.concat(chunks, ignore_index=True)
    result = all_data.groupby(["date", "symbol"], sort=False).first().reset_index()
    return result
```

进一步优化：考虑到所有 chunks 的 `(date, symbol)` 组合完全一致（因为都经过 symbols filter），可以用更快的路径：

```python
# 快速路径：所有 chunks 的 index 完全一致 → 直接拼接列
if len(chunks) > 10:
    # 检测 index 是否一致（同日期同股票池）
    base_index = None
    aligned_chunks = []
    for c in chunks:
        c = c.set_index(["date", "symbol"])
        if base_index is None:
            base_index = c.index
        elif not c.index.equals(base_index):
            # index 不一致，回退到 concat+groupby
            break
        aligned_chunks.append(c)
    else:
        # 全部对齐 → 直接列拼接，零 merge
        return pd.concat(aligned_chunks, axis=1).reset_index()
```

**预期收益**：
- 逐步 merge：40 次哈希 join，每次 join 在增长的 DataFrame 上操作
- concat + groupby：1 次 concat + 1 次 groupby，内存连续操作
- 快速路径：直接列拼接，零 merge 开销
- **预估节省 200-300s**

### 2.3 问题：`_write_factor_result` 的原子写引入额外 I/O

**位置**：`pipeline.py:44-47`

```python
def _write_factor_result(df, file_path):
    normalized = normalize_output(df)
    tmp_path = file_path + ".tmp"
    normalized.to_parquet(tmp_path, index=False)  # 写临时文件
    os.replace(tmp_path, file_path)                # rename
```

在 `_write_multi_date_slices` 的并发写场景中，`_write_factors` 已通过 `_get_write_lock(file_path)` 加锁保证同一文件串行写。原子写 `.tmp + os.replace` 在并发场景下的安全性依赖文件锁而非 rename。

**修复方案**：保留原子写用于初始写入，但在并发写入场景（`_write_multi_date_slices`已持有文件锁）时，直接写入最终路径：

```python
def _write_factor_result(df, file_path, *, atomic=True):
    normalized = normalize_output_fast(df)
    if atomic:
        tmp_path = file_path + ".tmp"
        normalized.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, file_path)
    else:
        normalized.to_parquet(file_path, index=False)
```

调用方 `_write_factors`（已有文件锁）传 `atomic=False`，Stage 3 的独立写传 `atomic=True`。

**预期收益**：每次写少一次 `to_parquet` 后的 `os.replace` 系统调用。在 SSD 上收益小（<1ms/次），但在 NFS 或高 I/O 负载下有意义。

### 2.4 问题：`_write_multi_date_slices` 中 `_slice_one_date` 重复过滤

**位置**：`pipeline.py:793-811`

```python
def _slice_one_date(date: str):
    # 每个 date 都重新过滤一次全量 results dict
    filtered_res = {
        n: p for n, p in all_res.items() if p is not None and not p.empty
    }
    # 每个 date 都做一次全量 merge
    merged = _extract_date_from_panels(filtered_res, str(date), config.symbols)
    _write_factors(merged, date, fg_name, result, output_dir)
```

19 个日期并发执行，每个都做一次 `filtered_res` 字典推导 + `_extract_date_from_panels` 全量 merge。

**修复方案**：将过滤提到循环外，利用 pandas 的日期切片减少重复计算：

```python
def _write_multi_date_slices_fast(
    all_res, factors, fg_name, dates, config, result, output_dir, processed_dates,
):
    """优化版：预过滤 + 向量化日期切片"""
    ok, fail = 0, 0
    workers = min(config.workers or 4, 8)

    # 1. 预过滤：一次过滤，所有 date 复用
    filtered = {n: p for n, p in all_res.items() if p is not None and not p.empty}
    if not filtered:
        return 0, len(dates)

    symbols = config.symbols
    symbol_set = set(symbols)

    # 2. 预提取所有日期的数据：一次 panel 切片代替 19 次重复
    # 对每个 factor panel，一次性提取所有目标日期的数据
    # 然后 concat 成一个大的长格式 DataFrame，再按日期切片写

    # 构建多日期长格式表
    all_frames = []
    target_dates = set(dates)

    for factor_name, panel in filtered.items():
        if isinstance(panel.index, pd.DatetimeIndex):
            idx_normalized = panel.index.normalize()
        else:
            idx_normalized = None

        for date_str in dates:
            # 提取行...
            ...
```

更实际的方案：将 `all_res` 预先按日期切好，避免每个线程重复做过滤：

```python
# 一次性所有日期切片
sliced_data: dict[str, pd.DataFrame] = {}
for date in dates:
    merged = _extract_date_from_panels_fast(filtered, date, symbols)
    sliced_data[date] = merged

# 并发写盘
with ThreadPoolExecutor(max_workers=workers) as ex:
    ...
```

但这样会失去并发的意义（切片仍然是串行的）。更好的方案是在 `_phase2_multi_date` 中，将 `accumulated` dict 在批次完成后一次性合并、按日期切片：

```python
# 在 _phase2_multi_date 内，accumulated 完成后：
merged_panel = _merge_factors_to_panel(accumulated, dates, config.symbols)
for date in dates:
    date_df = merged_panel.loc[merged_panel["date"] == date].copy()
    _write_factors(date_df, ...)
```

---

## 3. P1：Financial 因子组计算优化（预计节省 300-400s）

### 3.1 问题：文件组串行计算阻塞后续全部组

**位置**：`pipeline.py:582`（`_phase2_individual` 的 `ordered_fg.items()` 循环）

**现状**：
```
financial 920.5s → technical 308.5s → sentiment 221.6s → talib 192.6s → ...
```
12 个文件组严格串行。financial 组 920s 期间，其他所有组空等。

**修复方案**：将互不依赖的文件组并行化

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

# 将文件组分为慢组（需要 backfill）和快组
slow_groups_concurrent = max(1, min(2, config.workers))
fast_groups_concurrent = max(1, config.workers - slow_groups_concurrent)

# 慢组串行（因为 backfill 有跨日期依赖），快组并发
# 或者：所有非慢组并发执行
```

更精确的方案：

```python
def _phase2_individual_parallel(
    config, file_groups, dates, result, output_dir, processed_dates, slow_groups,
):
    """文件组并行计算：慢组优先串行，快组并发。"""
    slow_items = [(k, v) for k, v in file_groups.items() if k in slow_groups]
    fast_items = [(k, v) for k, v in file_groups.items() if k not in slow_groups]

    # 慢组串行（backfill 依赖日期连续性）
    for fg_name, fg_factors in slow_items:
        _phase2_multi_date(config, fg_factors, fg_name, dates, result, output_dir,
                          processed_dates, backfill=True)

    # 快组并发
    max_workers = min(len(fast_items), config.workers or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {}
        for fg_name, fg_factors in fast_items:
            fut = ex.submit(
                _phase2_multi_date, config, fg_factors, fg_name, dates,
                result, output_dir, processed_dates, backfill=False,
            )
            futures[fut] = fg_name

        for fut in as_completed(futures):
            fg_name = futures[fut]
            try:
                fut.result()
            except Exception as e:
                logger.exception("[%s] failed", fg_name)
                result.errors.append(f"[Phase 2] {fg_name}: {e}")
```

**预期收益**：
- financial 920s 串行不变
- 其余 11 组原本串行 940s，并发后约 300s（受最慢的 technical 308s 限制）
- **总 stage2 计算时间从 ~1860s 降至 ~1220s，节省 ~640s***

> *注：需要验证 factor_workers 和文件组并发之间是否产生资源竞争。financial 组内的 factor_workers=4 已经占用 4 线程，快组并发会增加线程数。建议快组并发数 = `max(1, total_workers - 2)`，避免过度并发。

### 3.2 问题：`factor_batch_size` 在 backfill 模式下设为全量

**位置**：`pipeline.py:653`

```python
if backfill:
    factor_batch_size = len(fg_factors)  # 全量加载！
```

financial 组有大量因子（~200+），全量一次性 compute 到内存中，导致：
1. 内存峰值高（每个因子一个 19×5500 的 panel）
2. 无法利用批间 GC 释放内存
3. 无法利用并行（一次全部算完）

**修复方案**：backfill 仍然分批，但批次内做 ffill+bfill：

```python
if backfill:
    factor_batch_size = max(config.factor_batch_size or 10, 10)
    # 而不是 factor_batch_size = len(fg_factors)
```

同时在 `_phase2_multi_date` 中，backfill 逻辑调整为：按 chunk 计算完后做跨 chunk 的 ffill。

**预期收益**：降低内存峰值，但计算时间可能略增（因为多批次间需要合并 ffill）。对 208K 行数据影响不大。

### 3.3 问题：`compute_factors_batch` 小批次未并行

**位置**：`factors/base.py:1165`

```python
if n <= 4:
    for name in names:
        _comp(name)  # 串行
```

当某批只有 4 个或更少因子时，完全串行。对于计算密集型因子（如 financial 的 TTM 计算），这浪费了多核。

**修复方案**：降低阈值到 1，或者根据因子类型决定是否并行：

```python
# 方案 A：始终使用线程池
nw = min(n, factor_workers) if factor_workers else min(n, max(2, os.cpu_count() or 8))
with ThreadPoolExecutor(max_workers=nw) as ex:
    ...

# 方案 B：保持阈值但降低到 2
if n <= 2:
    for name in names:
        _comp(name)
else:
    with ThreadPoolExecutor(...) as ex:
        ...
```

**预期收益**：对各小文件组（alpha 47s, compound 10s）影响小，对 financial 的后续批次可能节省几秒。

---

## 4. P1：setup_datasource 串行初始化优化（预计节省 8-9s）

### 4.1 问题：6 步串行 preload

**位置**：`data/session_cache.py:144-244` `SessionDataSource.__init__`

```
_preload_daily()          ~5s  (DuckDB 批量加载 5000+ 股票 × 200 天 OHLCV)
_preload_valuation()      ~3s  (逐 symbol 循环调用 get_valuation)
_preload_index_daily()   ~1s
_preload_raw_data()       ~2s  (4 张财务表各查一次 DuckDB)
_preload_macro_data()     ~0.5s (12 宏观指标并发加载)
_pre_normalize_financial()~0.1s (纯 CPU)
```

**修复方案**：将独立步骤并行化

```python
from concurrent.futures import ThreadPoolExecutor

def __init__(self, ...):
    ...
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        # Step 1+4: daily + raw_data 可并行（都读不同表）
        futures.append(pool.submit(self._preload_daily, symbols, start_dt, end_dt, ...))
        futures.append(pool.submit(self._preload_raw_data, symbols, start_dt, end_dt, ...))
        # Step 2: 依赖 daily 的 symbol 列表，但可以空跑
        futures.append(pool.submit(self._preload_valuation, symbols, start_dt, end_dt, ...))
        
        for f in futures:
            f.result()  # 等待全部完成，传播异常
    
    # 依赖步骤
    self._preload_index_daily(...)
    self._preload_macro_data(...)  # 内部已有 8 线程并发
    self._pre_normalize_financial(...)
```

更激进的方案：daily + valuation + raw_data + index 全部并发（4 线程），预期 11.6s → ~5s。

**预期收益**：从 11.6s 降至 ~5-6s

### 4.2 问题：valuation 逐 symbol 加载

**位置**：`factor_batch/_data_loaders.py:292` (`load_valuation_columns`)

```python
for sym in symbols:  # 5000+ 次 I/O
    data_source.get_valuation(sym, ...)
```

对比 financial 的批量加载：
```python
data_source.get_financial_batch(symbols, ...)  # 1 次 DuckDB 查询
```

**修复方案**：添加 `get_valuation_batch()` API

```python
# storage.py
def get_valuation_batch(self, symbols, start_date, end_date):
    """批量获取估值数据，类似 get_financial_batch"""
    # 用 DuckDB 的 WHERE symbol IN (...) 一次性读取
    con = self._manager.duckdb
    sym_list = ','.join(repr(s) for s in symbols)
    sql = f"""
        SELECT * FROM read_parquet('{self._valuation_path}/**/*.parquet',
                                   union_by_name=true, hive_partitioning=true)
        WHERE lower(symbol) IN ({sym_list})
          AND date >= '{start_date}' AND date <= '{end_date}'
    """
    return con.execute(sql).df()
```

**预期收益**：valuation 加载从 ~3s 降至 ~0.5s

---

## 5. P2：classify_factors 优化（预计节省 ~4s）

### 5.1 问题：717 个因子逐个实例化

**位置**：`config.py:33-48`

```python
def classify_factors(factor_names):
    for name in factor_names:
        f = FactorRegistry.get(name)  # 每次都创建/查找因子实例
        cat = f.category
        fg = get_file_group_for_category(cat)
        groups.setdefault(fg, []).append(name)
```

`FactorRegistry.get(name)` 在 717 次调用中，每次都可能触发因子的 `__init__`（包含表达式解析等）。

**修复方案**：

方案 A：缓存 category 映射
```python
# 在 FactorRegistry 上添加
_category_cache: dict[str, str] = {}

@classmethod
def get_category(cls, name: str) -> str | None:
    if name in cls._category_cache:
        return cls._category_cache[name]
    try:
        fac = cls.get(name)
        cat = fac.category
        cls._category_cache[name] = cat
        return cat
    except (ValueError, KeyError):
        return None

def classify_factors(factor_names):
    groups = {}
    for name in factor_names:
        cat = FactorRegistry.get_category(name)
        if cat is None:
            continue
        fg = get_file_group_for_category(cat)
        groups.setdefault(fg, []).append(name)
    return groups
```

方案 B：批量获取
```python
def classify_factors(factor_names):
    # 先过滤 cross_sectional
    from ..factors import FactorRegistry
    from ..factors.base import CrossSectionalFactor
    
    # 批量获取 category（避免逐个 get）
    groups = {}
    for name in factor_names:
        # 快速路径：只获取 category 不实例化完整因子
        meta = FactorRegistry.get_meta(name)
        if meta is None or meta.cross_sectional:
            continue
        fg = get_file_group_for_category(meta.category)
        groups.setdefault(fg, []).append(name)
    return groups
```

**预期收益**：4.8s → ~0.5s

---

## 6. P2：Stage 3 归一化去重（预计节省 ~1s）

### 6.1 问题：Stage 2 写入后 Stage 3 再次做 normalize + 列消歧

**位置**：`pipeline.py:1068-1183` (`_phase4_normalize_write`)

Stage 2 的 `_write_factor_result` 已经调用了 `normalize_output`（去重、类型转换、空列过滤）。
Stage 3 又读回 parquet，再次调 `normalize_output` + `normalize_factors_cross_sectional`。

**现状**：
```
Stage 2: compute → ffill → normalize_output → to_parquet
Stage 3: read_parquet → normalize_output → dedup_cols → normalize_factors_cross_sectional → to_parquet
```

**问题**：
1. `normalize_output` 被调了两次
2. 列消歧逻辑（`c.lower().replace("_", "")` 去重）又在 Stage 3 做一遍
3. Stage 3 写非原子（直接 `to_parquet` 覆盖），而 Stage 2 是原子写

**修复方案**：

方案 A：Stage 2 写入时跳过 normalize，只在 Stage 3 做一次

```python
def _write_factor_result(df, file_path, *, skip_normalize=False):
    if skip_normalize:
        normalized = df
    else:
        normalized = normalize_output_fast(df)
    tmp_path = file_path + ".tmp"
    normalized.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, file_path)
```

Stage 2 写入raw数据（只确保基本格式），Stage 3 统一做 normalize + dedup + cross_sectional。

方案 B：将 Stage 3 的列消歧和类型转换合并到 Stage 2

在 `_write_factors` 里直接做 dedup，这样 Stage 3 只需做 `normalize_factors_cross_sectional`（真正的业务逻辑）。

**推荐方案 A**，因为它减少了 Stage 3 的 `normalize_output` 调用（已被 Stage 2 做过），且保持了单点归一化。

---

## 7. P3：Stage 3 非原子写修复

**位置**：`pipeline.py:1137`

```python
normalized.to_parquet(parquet_file, index=False)  # 直接覆盖，无 .tmp 保护
```

Stage 2 用 `.tmp + os.replace` 原子写，Stage 3 直接覆盖。如果写过程中进程崩溃，会留下损坏的 parquet 文件。

**修复方案**：统一用原子写

```python
def _phase4_normalize_write(config, dates, result, output_dir):
    ...
    # 替换直接写入为原子写入
    tmp_path = parquet_file + ".tmp"
    normalized.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, parquet_file)
```

**预期收益**：数据安全性保障，不提升性能。

---

## 8. 实施优先级与时间表

| 优先级 | 优化项 | 预估节省 | 开发量 | 风险 |
|--------|--------|---------|--------|------|
| **P0-1** | `normalize_output` 消除冗余 copy + 条件类型转换 | 300-500s | 中 | 低 |
| **P0-2** | `_extract_date_from_panels` 用 concat 替代 merge | 200-300s | 中 | 中（alignment 验证 + chunks 列表内存，见 Section 9） |
| **P1-1** | 文件组并发计算 | 300-640s | 中 | **高（内存翻 2-4×，见 Section 9）** |
| **P1-2** | valuation `batch` 加载 | 2-3s | 低 | 低 |
| **P1-3** | setup_datasource 并行初始化 | 5-6s | 低 | 低 |
| **P2-1** | `classify_factors` 缓存 | 4s | 低 | 低 |
| **P2-2** | Stage 2/3 normalize 去重 | 1s | 低 | 低 |
| **P3** | Stage 3 原子写 | 安全性 | 低 | 低 |

**合计预估收益**：2211s → ~1200-1400s（节省 40-45%）

### 推荐实施顺序

```
Phase 1（快速收益）：
  1. normalize_output_fast（P0-1）     → 立即可测，单点修改
  2. classify_factors 缓存（P2-1）     → 单行修改
  3. setup_datasource 并行（P1-3）     → 独立模块，低风险

Phase 2（架构改进）：
   4. _extract_date_from_panels_fast（P0-2）   → 需要充分测试 merge 对齐
   5. backfill 分批（3.2）                      → **必须先做**，为文件组并发铺路
   6. 文件组并发（P1-1）                        → 依赖 3.2，需限制并发组数 + 监控内存
   7. valuation batch 加载（P1-2）              → 需要新增 API

Phase 3（收尾）：
  7. Stage 2/3 normalize 去重（P2-2）
  8. Stage 3 原子写（P3）
```

---

## 9. 内存风险评估

> **核心原则**：当前流程中各文件组串行执行，每个组结束后释放内存。任何并发化改造都会打破这个假设，需逐项评估。

### 9.1 文件组并发（Section 3.1）—— **最高风险**

当前上限 ~370 MB（financial 单组峰值，backfill 全量加载 ~200 因子 × 19 天 × 5500 symbols）。

若实施 3.1 而**未先修 3.2**：

| 并发场景 | 内存峰值估算 | 风险 |
|----------|:---------:|:----:|
| financial + technical 并发 | ~740 MB | 中 |
| financial + technical + sentiment 并发 | ~1.1 GB | **高** |
| 12 组全部并发（极端情况） | ~4 GB+ | **极高** |

**缓解措施（必须）**：

1. **先修 3.2**：backfill 不分批 → 分批，削减单组峰值（~200 因子 → 每批 10-20 个）
2. **限制并发组数**：`slow_groups_concurrent = 1`（慢组仍串行），`fast_groups_concurrent ≤ 2`
3. **添加内存守护**：启动前估算内存占用，超出阈值拒绝并发
4. **监控**：并发期间打印 `psutil` 进程内存

### 9.2 `_extract_date_from_panels_fast` chunks 列表（Section 2.2）

717 个因子同时转为长格式 DataFrame 存在 `chunks` 列表中，每个 chunk ~5500 rows × 3 cols。

```python
# 内存参考：717 × 5500 × 3 × 8 bytes ≈ 90 MB（纯数据）
# pandas 开销（BlockManager + 列索引）= ~2-3× → 实际 ~200-270 MB
```

对比原方案：逐步 merge 每次产生新 DataFrame 后旧对象可被 GC，但中间峰值也类似。整体内存约增加 50-100 MB。

**缓解**：若需降压，可将 chunks 分批 concat（每 100 个一批）。

### 9.3 setup_datasource 并行初始化（Section 4.1）

`_preload_daily`（~30-50 MB）和 `_preload_raw_data`（~20-40 MB）并行执行，两个 DuckDB 查询同时将结果加载到 pandas。

- 原峰值：~60 MB（较大者单独）
- 并行峰值：~90 MB（两者叠加）

数据量小，**风险可忽略**。

### 9.4 valuation 逐 symbol 加载 → `get_valuation_batch()`（Section 4.2）

原逻辑逐个 symbol 查询，内存峰值低（单 symbol × 多次查询，每次释放）。换为批量查询后一次性加载全量 5000+ symbol 的估值数据。

- 原峰值：~5 MB（单 symbol）
- 批量查询峰值：~40 MB（全量 symbol 一次返回）

**风险低**，仅 30-35 MB 增量。

### 9.5 内存风险汇总

| 优化项 | 内存风险 | 前提条件 | 建议 |
|--------|:---:|------|------|
| normalize_output_fast（2.1） | 无（去掉了 copy） | 无 | 直接实施 |
| concat 替代 merge（2.2） | 中（+50-100 MB） | 无 | 可分批 concat 降压 |
| 文件组并发（3.1） | **高（+300-500 MB+）** | 必须先修 3.2 | 限制并发 ≤ 2 |
| backfill 分批（3.2） | 无（降低峰值） | 无 | **优先实施** |
| datasource 并行（4.1） | 极低（+30 MB） | 无 | 直接实施 |
| valuation batch（4.2） | 低（+35 MB） | 无 | 直接实施 |
| classify_factors 缓存（5.1） | 无 | 无 | 直接实施 |
| Stage 2/3 normalize 去重（6.1） | 无 | 无 | 直接实施 |

### 9.6 推荐的安全实施顺序

```
Phase 1（零内存风险）：
  1. classify_factors 缓存（P2-1）
  2. normalize_output_fast（P0-1）
  3. backfill 分批（3.2）              ← 为并发铺路
  4. setup_datasource 并行（P1-3）
  5. valuation batch 加载（P1-2）

Phase 2（中低风险，需验证）：
  6. _extract_date_from_panels_fast（P0-2）
  7. Stage 2/3 normalize 去重（P2-2）

Phase 3（高风险，需内存监控）：
  8. 文件组并发（P1-1）               ← 限制并发 ≤ 2 + psutil 监控
  9. Stage 3 原子写（P3）
```

---


```
┌─────────────────────────────────────────────────────────┐
│ Pipeline: 19 dates × 717 factors × ~5500 symbols       │
│ Total: 2211s (Wall Clock)                               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  CLI setup (11.6s)                                     │
│  ├─ StorageDataSource() <0.1s                          │
│  └─ SessionDataSource.__init__ ~11.5s [串行 6 步]      │
│     ├─ _preload_daily ~5s                              │
│     ├─ _preload_valuation ~3s [逐 symbol 循环]         │
│     ├─ _preload_index ~1s                              │
│     ├─ _preload_raw_data ~2s                           │
│     └─ _preload_macro ~0.5s                            │
│                                                         │
│  Stage 1 (4.8s)                                        │
│  └─ classify_factors 4.8s [717 次因子实例化]            │
│                                                         │
│  Stage 2 (2148.8s)                                     │
│  ├─ Phase file_groups (2148.8s, 串行 12 组)             │
│  │  ├─ financial (920.5s) ← 慢组 backfill              │
│  │  │  ├─ compute (Xs)                                  │
│  │  │  ├─ fillna (0.5s)                                │
│  │  │  └─ write (Ys)                                   │
│  │  │     └─ _slice_one_date × 19 dates                 │
│  │  │        └─ _extract_date_from_panels [O(N) merge]  │
│  │  │           └─ normalize_output [全量 copy]         │
│  │  │              └─ to_parquet + .tmp + os.replace    │
│  │  ├─ technical (308.5s)                              │
│  │  ├─ sentiment (221.6s)                              │
│  │  ├─ ... (其余 9 组串行)                             │
│  │  └─ compound (10.3s)                                │
│  ├─ Phase raw (20.6s)                                  │
│  ├─ Phase cross (17.3s)                                │
│  └─ Phase post (0.0s)                                  │
│                                                         │
│  Stage 3 (1.7s)                                        │
│  └─ read → normalize_output → dedup → normalize_cs    │
│     → to_parquet [非原子写]                             │
│                                                         │
│  Total I/O: Read 3.9s + Write 1149.5s = 1153.4s (52%) │
│  Total Compute: 1016.3s (46%)                          │
│  Other: 23.5s                                          │
└─────────────────────────────────────────────────────────┘
```

---

## 附录：关键代码位置索引

| 函数/方法 | 文件 | 行号 | 角色 |
|-----------|------|------|------|
| `normalize_output` | `data_normalize.py` | 143 | 写入前归一化（P0 优化目标） |
| `_extract_date_from_panels` | `pipeline.py` | 933 | 多因子 merge（P0 优化目标） |
| `_write_multi_date_slices` | `pipeline.py` | 777 | 并发写入口 |
| `_write_factor_result` | `pipeline.py` | 40 | 原子写 parquet |
| `_phase4_normalize_write` | `pipeline.py` | 1068 | Stage 3 归一化+写回 |
| `_phase2_individual` | `pipeline.py` | 546 | 文件组串行调度 |
| `_phase2_multi_date` | `pipeline.py` | 635 | 单文件组多日计算 |
| `classify_factors` | `config.py` | 12 | 因子分类（P2 优化目标） |
| `SessionDataSource.__init__` | `session_cache.py` | 144 | 数据源初始化（P1 优化目标） |
| `load_valuation_columns` | `_data_loaders.py` | 292 | 逐 symbol 估值加载 |
| `compute_factors_batch` | `factors/base.py` | 991 | 因子批量计算入口 |
---
## 关联文档

- **流式写盘子方案**（已归档）: `docs/archive/pipeline-memory-streaming-write-design.md`
- **合并说明**: 该子方案是本文 §3.2 和 §9 的具体实现，独立文档不再维护。
