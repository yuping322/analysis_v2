# API 契约审计报告 — 2026-04-26 14:30

本文档从 **API 契约一致性、类型注解完整性、接口向后兼容性** 三个维度对 analysis_v2 代码库进行审计。

审计范围覆盖 `data/` 层、`factors/` 层、`core/cache/` 层。

---

## 一、审计方向与范围

| 审计方向 | 覆盖文件 | 关键检查项 |
|---------|---------|-----------|
| 数据源契约 | `abstract_data_source.py`, `fetcher.py`, `akshare_adapter.py`, `jk2bt_data_adapter.py`, `mock_adapter.py` | fetcher 调用的方法是否都在 AbstractDataSource 中声明 |
| 缓存接口契约 | `cache/memory.py`, `cache/store.py`, `cache/manager.py` | DataCache 返回类型、空缓存边界、Manager/Store 方法对齐 |
| 返回类型一致性 | `factors/base.py` | FactorBase.compute() 声明类型 vs 实际返回类型 |
| DataLoader 契约遵循 | `data_loader.py` | 参数是否被正确使用、类型注解是否完整 |
| 错误类型一致性 | `abstract_data_source.py`, `factors/base.py`, `core/utils.py` | 错误类型和错误信息是否统一 |

---

## 二、发现的契约违背

### P0 — 破坏性 API 缺失

#### P0-1: `AbstractDataSource` 缺少 `get_ah_premium` 和 `get_limit_list` 抽象方法声明

**文件:** `analysis_v2/data/abstract_data_source.py`

`fetcher.py` 中有两个便捷函数调用了数据源方法，但这些方法**未在 AbstractDataSource 中声明为抽象方法**：

```python
# fetcher.py:605-621
def get_ah_premium(symbol, ...):
    return ds.get_ah_premium(symbol, start, end)

# fetcher.py:646-662
def get_limit_list(symbol, ...):
    return ds.get_limit_list(symbol, start, end)
```

**影响：**
- `AKShareDataSource` 和 `Jk2btDataAdapter` 都实现了这两个方法，但 `AbstractDataSource` 没有声明
- 新的数据源实现者无法从接口定义中知道需要实现这两个方法
- 如果使用只实现了 AbstractDataSource 但不实现这两个方法的新数据源，运行时会抛 `AttributeError`

**修复：**
```python
# 在 AbstractDataSource 中添加：
@abstractmethod
def get_ah_premium(self, symbol: str, start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> pd.DataFrame:
    """获取AH股溢价数据"""
    ...

@abstractmethod
def get_limit_list(self, symbol: str, start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> pd.DataFrame:
    """获取涨跌停数据"""
    ...
```

---

### P1 — 参数被静默忽略（逻辑违背契约）

#### P1-1: `DataLoader.get_stock_daily` 忽略 `adjust` 参数

**文件:** `analysis_v2/daily_job/data_loader.py:188-202`

```python
def get_stock_daily(
    self, symbol: str, start_date=None, end_date=None,
    count=None, adjust="qfq",  # ← 签名中有 adjust
) -> pd.DataFrame:
    df = self._daily_by_symbol.get(symbol)
    if df is None or df.empty:
        return pd.DataFrame()
    if count is not None and count > 0:
        df = df.tail(count)
    return df  # ← adjust 完全未使用
```

`_load_daily` 调用 `get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)` 时也未传 `adjust`。

**影响：**
- 因子通过 `data_source.get_stock_daily(symbol, adjust="hfq")` 请求后复权数据，实际拿到的仍是前复权
- 任何依赖后复权/不复权数据的因子会静默得到错误数据
- 无法通过接口签名发现这个问题

**修复方向（三选一）：**
- 选项 A（推荐）：在方法开头检查 `adjust != "qfq"` 时记录 warning，避免静默错误
- 选项 B：在 DataLoader 签名中去掉 `adjust` 参数，文档明确说明缓存数据固定使用前复权
- 选项 C：在 `_load_daily` 中加载多份复权数据（内存开销大，不推荐）

#### P1-2: `DataLoader.get_index_components` 忽略 `date` 参数

**文件:** `analysis_v2/daily_job/data_loader.py:284-293`

```python
def get_index_components(self, index_symbol, date) -> List[str]:
    df = self._data.get("index_components")
    if df is None or df.empty:
        return []
    mask = df["index_symbol"] == index_symbol
    result = df.loc[mask]
    # date 参数完全未使用
```

**影响：**
- 请求不同日期的成分股返回同一份缓存数据
- 指数成分股调整期间（如沪深300每半年调仓），使用过期日期不会有任何警告

**修复：** 如果缓存中有 date 列，进行日期过滤；或在文档中明确说明此参数在 DataLoader 模式下被忽略。

#### P1-3: `fetcher.get_market_spot` / `fetcher.get_index_components` 允许 `date=None`，但 `AbstractDataSource` 要求必填

**文件:** `analysis_v2/data/fetcher.py:368-385`, `analysis_v2/data/fetcher.py:493-508`

```python
# fetcher.py
def get_market_spot(date: Optional[str] = None) -> pd.DataFrame:
    return ds.get_market_spot(date)  # date=None 传入

# AbstractDataSource
@abstractmethod
def get_market_spot(self, date: str) -> pd.DataFrame:  # 要求必填
```

**影响：** 传入 `date=None` 时，具体数据源实现（如 AKShareDataSource）可能抛 `TypeError` 或产生不可预期行为。

---

### P2 — 返回类型注解不一致

#### P2-1: `FactorBase.compute()` 声明返回 `pd.Series` 但部分因子返回 `pd.DataFrame`

**文件:** `analysis_v2/factors/base.py:94-99`

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
    pass
```

但实际中 `MACDFactor`, `KDJFactor`, `BollFactor`, `ADXFactor` 等返回 `pd.DataFrame`（多列）。

`compute_batch` 方法已处理多列情况（base.py:144-215），展开列名为 `{subcol}_{symbol}` 格式。

**影响：**
- 静态类型检查器会报告类型不匹配
- 调用方如果只信任类型注解，会误以为只有单列
- `compute_factors` (base.py:1015-1027) 对 DataFrame 返回值做了特殊处理展开，但调用方不知道这一行为

**修复：**
```python
def compute(...) -> Union[pd.Series, pd.DataFrame]:
    """Returns: 单列因子返回 pd.Series，多列因子返回 pd.DataFrame"""
```

#### P2-2: `DataLoader` 方法签名缺少类型注解

**文件:** `analysis_v2/daily_job/data_loader.py`

对比 `AbstractDataSource` 和 `DataLoader` 的方法签名：

| 方法 | AbstractDataSource 类型注解 | DataLoader 类型注解 | 缺失参数 |
|------|--------------------------|-------------------|---------|
| `get_stock_daily` | `symbol: str, adjust: AdjustType` | 全部无注解 | symbol, start_date, end_date, count, adjust |
| `get_valuation` | `symbol: str, start_date: Optional[str], end_date: Optional[str]` | 全部无注解 | symbol, start_date, end_date |
| `get_financial` | `symbol: str, table: FinancialTable, period: ReportPeriod` | 全部无注解 | symbol, table, period |
| `get_index_daily` | `symbol: str, start_date: Optional[str], end_date: Optional[str]` | 全部无注解 | 全部 |
| `get_trading_calendar` | `start_date: Optional[str], end_date: Optional[str]` | 全部无注解 | 全部 |

**影响：** DataLoader 是 `AbstractDataSource` 的具体实现，缺少类型注解意味着类型检查器无法验证其签名是否与接口一致。

#### P2-3: `DataCache.invalidate(key=...)` 返回 `bool` 但注解声明 `int`

**文件:** `analysis_v2/core/cache/memory.py:53-59`

```python
def invalidate(self, key: str | None = None) -> int:
    with self._lock:
        if key:
            return self._cache.pop(key, None) is not None  # ← 返回 bool
        count = len(self._cache)
        self._cache.clear()
        return count
```

`dict.pop(key, None) is not None` 返回 `True` 或 `False`，而非删除数量。

**修复：** 要么改为返回 `int`（删除成功返回 1，否则返回 0），要么修改返回类型注解为 `int | bool`。

---

### P2 — 缓存层边界条件缺陷

#### P2-4: `DataCache._evict_oldest` 在空缓存时抛 `ValueError`

**文件:** `analysis_v2/core/cache/memory.py:78-80`

```python
def _evict_oldest(self) -> None:
    oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
    del self._cache[oldest_key]
```

`min()` 在空字典上抛 `ValueError: min() arg is an empty sequence`。

**影响：** 如果 `max_items` 被设为 1 且缓存恰好为空时调用 `put()`（理论上不会，因为 `put` 只在 `len >= max_items` 时调用 `_evict_oldest`），但作为内部方法缺少防御性编程。

**修复：** 在方法开头添加空缓存检查：
```python
def _evict_oldest(self) -> None:
    if not self._cache:
        return
    oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
    del self._cache[oldest_key]
```

---

### P3 — 设计与一致性问题

#### P3-1: `DataSourceContext` 单例模式与类方法设计冗余

**文件:** `analysis_v2/data/abstract_data_source.py:628-671`

`__new__` 实现了单例，但所有方法都是 `@classmethod`。调用方不需要创建实例，直接用类方法即可，`__new__` 的存在是多余的。

类级别的可变状态 `_data_source` 在所有模块间共享，在 `FactorComputer.compute` 中临时切换数据源时存在线程安全隐患。

#### P3-2: 多列因子列名展开规则依赖"股票代码不含下划线"的隐含假设

**文件:** `analysis_v2/factors/base.py:194-196`

```python
df.columns = [f"{col_name}_{c}" for c in df.columns]  # 展开格式：{subcol}_{symbol}
# 反向解析：
parts = col.rsplit("_", 1)  # 从右侧分割
```

如果未来使用 `{subcol_with_underscore}_{symbol_with_underscore}` 格式（如股票代码使用 `000001_SZ`），解析可能出错。

#### P3-3: `normalize_date` 对无效日期字符串的错误信息不友好

**文件:** `analysis_v2/core/utils.py:83-99`

传入 `"2026/13/45"` 等无效日期时，`pd.Timestamp()` 抛内部 `ValueError`，错误信息不包含函数名和参数名，调用链很长时调试困难。

**修复方向：**
```python
def normalize_date(date, param_name="date"):
    if date is None:
        return None
    try:
        return pd.Timestamp(date)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid {param_name}: {date!r}. Expected YYYY-MM-DD.") from e
```

---

## 三、Git 历史中的 API 变更分析

最近 10 次提交中与 API 相关的变更：

| Commit | 变更摘要 | 是否向后兼容 |
|--------|---------|------------|
| 0550a9b | docs: factor validation results | 是（仅文档） |
| 2a61b42 | df (unclear, large diff) | 需审查 |
| 43b89de | Merge PR: refactor | 需审查 |
| 858926a | refactor: classify API errors and tighten adjusted_profit fallback | **潜在破坏性** — 错误分类变更 |
| f591d68 | fix: correct quality factor weights and add technical factor metadata | 是（因子权重修正） |
| 845fb10 | df (unclear) | 需审查 |
| 62c71eb | df (unclear) | 需审查 |
| 95c5b5b | sdr (unclear) | 需审查 |
| 29b95f4 | sdr (unclear) | 需审查 |

**注意：** commit 信息 `df` 和 `sdr` 不够描述性，无法判断是否包含 API 变更。建议规范 commit message 格式。

commit `858926a` 明确提到 "classify API errors"，涉及错误类型变更，需要验证下游调用方是否正确处理了新的错误分类。

---

## 四、类型注解问题汇总

| 位置 | 问题 | 严重程度 |
|------|------|---------|
| `AbstractDataSource` | 缺少 `get_ah_premium` 和 `get_limit_list` 抽象方法 | P0 |
| `DataLoader.get_stock_daily` | `adjust` 参数被忽略 | P1 |
| `DataLoader.get_index_components` | `date` 参数被忽略 | P1 |
| `fetcher.get_market_spot` | 允许 `date=None` 但抽象方法要求必填 | P1 |
| `fetcher.get_index_components` | 允许 `date=None` 但抽象方法要求必填 | P1 |
| `FactorBase.compute` | 返回类型声明 `pd.Series` 但部分因子返回 `pd.DataFrame` | P2 |
| `DataLoader` 全部方法 | 缺少类型注解（与 AbstractDataSource 不一致） | P2 |
| `DataCache.invalidate` | 返回类型声明 `int` 但实际返回 `bool` | P2 |
| `DataCache._evict_oldest` | 无空缓存守卫 | P2 |
| `normalize_date` | 错误信息不包含参数名 | P3 |

---

## 五、修复优先级与建议

### 立即修复（P0）

1. **在 `AbstractDataSource` 中补全缺失的抽象方法：**
   - `get_ah_premium(...)` → 补充抽象方法声明
   - `get_limit_list(...)` → 补充抽象方法声明

### 本周内修复（P1）

2. **修复 `DataLoader.get_stock_daily` 的 `adjust` 参数问题：**
   - 推荐方案：在方法开头添加 `if adjust != "qfq": logger.warning(...)` 避免静默错误
   - 或：从签名中移除 `adjust` 参数并在文档中说明

3. **修复 `DataLoader.get_index_components` 的 `date` 参数问题：**
   - 如果缓存数据中有 date 列，使用它进行过滤
   - 或在文档中明确说明 DataLoader 模式下 date 参数被忽略

4. **统一 `fetcher.py` 中 `date` 参数的可选性：**
   - 将 `AbstractDataSource.get_market_spot` 的 `date` 参数改为 `Optional[str] = None`
   - 将 `AbstractDataSource.get_index_components` 的 `date` 参数改为 `Optional[str] = None`

### 下一迭代修复（P2）

5. **修正 `FactorBase.compute` 返回类型注解为 `Union[pd.Series, pd.DataFrame]`**
6. **为 DataLoader 所有公开方法添加类型注解，与 AbstractDataSource 保持一致**
7. **修复 `DataCache.invalidate` 返回类型声明与实际不符**
8. **在 `DataCache._evict_oldest` 中添加空缓存守卫**

### 持续改进（P3）

9. 简化 `DataSourceContext` 设计，移除冗余的 `__new__` 单例
10. 规范化列名展开规则，考虑使用不会与股票代码冲突的分隔符
11. 改进 `normalize_date` 的错误信息
12. 规范 commit message 格式（当前大量提交使用 `df`, `sdr` 等无意义信息）

---

## 六、测试覆盖

本次审计新增以下测试用例（见 `tests/test_api_contract.py`）：

1. `TestCacheContract.test_data_cache_invalidate_returns_int_for_key` — 验证缓存 invalidate 返回类型
2. `TestCacheContract.test_data_cache_evict_oldest_on_empty_raises` — 验证空缓存边界条件
3. `TestCacheContract.test_cached_fetch_returns_copies_not_references` — 验证缓存返回副本
4. `TestCacheContract.test_factor_cache_manager_delegates_to_store` — 验证 Manager/Store 方法对齐
5. `TestDataLoaderContract.test_get_stock_daily_ignores_adjust_parameter` — 验证 adjust 被忽略
6. `TestDataLoaderContract.test_get_index_components_ignores_date_parameter` — 验证 date 被忽略
7. `TestDataLoaderContract.test_dataloader_missing_type_annotations` — 记录类型注解缺失
