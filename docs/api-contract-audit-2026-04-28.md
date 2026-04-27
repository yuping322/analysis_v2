# API 契约与类型安全审计报告

**审计日期**: 2026-04-28 14:30
**审计范围**: Data Source Contract, Return Type Consistency, Cache Interface Contract
**代码版本**: analysis_v2 (commit head at time of audit)

---

## 审计方向一：数据源契约完整性 (Data Source Contract)

### A1. 大量抽象方法在所有数据源中均为 STUB（空实现）

**涉及文件**:
- `analysis_v2/data/router.py` — `_METHOD_PRIORITY`
- `analysis_v2/data/abstract_data_source.py` — 82 个 `@abstractmethod`

**发现**: `AutoDataSource._METHOD_PRIORITY` 中有大量方法的优先级列表为空，意味着这些方法在任何已配置的数据源中都没有实际实现，始终返回空结果。

| 类别 | 空优先级方法数 | 示例方法 |
|------|--------------|---------|
| 交易事件 | 7/10 | `get_dragon_tiger_list`, `get_limit_up_pool`, `get_block_deal` |
| 公司事件 | 6/8 | `get_equity_pledge`, `get_goodwill_data`, `get_performance_forecast` |
| 板块与概念 | 4/5 | `get_concept_list`, `get_concept_constituents`, `get_stock_industry` |
| 基金与可转债 | 3/4 | `get_etf_list`, `get_fund_nav`, `get_convert_bond_list` |
| 股东深度 | 4/4 | `get_top_shareholders`, `get_top10_float_shareholders`, `get_institution_holdings` |
| 宏观扩展 | 7/9 | `get_cpi_data`, `get_gdp`, `get_gold_price` |

**严重程度**: **中** — 接口声明了 82 个方法，但其中约 35 个方法没有实际可用的数据源。调用方无法通过类型系统或接口签名得知某个方法是否会始终返回空数据。

**修复方向**:
- 在 `AbstractDataSource` 中将 STUB 方法标记为可选（提供默认空实现而非 `@abstractmethod`）
- 或在文档中明确标注"实验性"方法
- 考虑接口拆分（Interface Segregation Principle），将 82 个方法拆分为多个子接口

### A2. EastMoney 适配器中的死代码（Unreachable Code）

**涉及文件**: `analysis_v2/data/eastmoney_adapter.py`

**发现**: 多个方法在 `return` 语句之后仍有不可达的代码块，这通常是由代码合并冲突或编辑错误导致的。

```python
# Line 720-737: get_macro_indicator
def get_macro_indicator(self, indicator_type, ...):
    ...
    return df.sort_index()          # ← 第 718 行 return
except Exception as e:              # ← 第 719 行
    _log_api_error(...)
    return pd.DataFrame()           # ← 第 721 行
    if df is None or df.empty:      # ← 第 722 行 死代码！
        return pd.DataFrame()
    df = df.rename(columns=...)     # ← 第 724 行 死代码！
    ...
```

受影响的方法:
- `get_macro_indicator` (line 720-737) — 约 16 行死代码
- `get_ppi_data` (line 1200-1212) — 约 11 行死代码
- `get_m2_supply` (line 1269-1281) — 约 11 行死代码
- `get_gdp` 被定义了两次 (line 1231-1246 和 line 1283-1296) — 重复方法定义

**严重程度**: **高** — 重复的 `get_gdp` 方法定义意味着第二个定义覆盖了第一个，但两段代码逻辑不同（第一个有日期格式处理，第二个没有）。死代码增加了维护困惑，且在未来的编辑中可能被意外激活。

**修复方向**: 删除所有 `return` 后 unreachable 的代码块，删除重复的 `get_gdp` 方法定义。

### A3. 方法级路由优先级与数据类型级优先级不一致

**涉及文件**: `analysis_v2/data/router.py`

**发现**: `_DEFAULT_PRIORITY`（数据类型级）和 `_METHOD_PRIORITY`（方法级）对同一功能的优先级配置存在差异。

```python
# _DEFAULT_PRIORITY (数据类型级)
"northbound": ["lixinger", "akshare"],

# _METHOD_PRIORITY (方法级)
"get_north_money": ["lixinger", "akshare"],          # 一致
"get_north_money_holdings": ["akshare", "tushare"],  # 不一致！lixinger 不在其中
"get_money_flow": ["eastmoney", "akshare"],           # 不一致！lixinger 不在其中
```

虽然 `AutoDataSource._get_sources_for_method` 优先使用方法级配置，但这种不一致意味着：
- 新添加的方法如果只配置了 `_DEFAULT_PRIORITY`，其优先级可能与已有方法的预期不同
- 维护者需要同时维护两套配置，容易遗漏

**严重程度**: **低** — 当前代码行为正确（方法级优先），但增加了维护复杂度。

---

## 审计方向二：返回值类型一致性 (Return Type Consistency)

### B1. `FactorBase.compute()` 返回类型注解与实际不符

**涉及文件**: `analysis_v2/factors/base.py`

**发现**: `compute()` 方法声明返回 `pd.Series`：

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
    pass
```

但实际实现中，大量因子返回 `pd.DataFrame`：
- MACD 因子返回 3 列 (dif, dea, hist)
- KDJ 因子返回 3 列 (k, d, j)
- Boll 因子返回 3 列 (upper, middle, lower)
- ADX 因子返回多列

`compute_batch()` (line 144-217) 已经正确处理了 DataFrame 返回值并展开为多列格式 `{col}_{symbol}`，但基类的类型注解没有反映这一现实。

**严重程度**: **中** — 静态类型检查工具（mypy, pyright）会将返回 DataFrame 的因子报告为类型错误。新开发者仅通过阅读基类接口会误以为因子只能返回 Series。

**修复方向**:
```python
from typing import Union

@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> Union[pd.Series, pd.DataFrame]:
    """Returns: 因子值序列（pd.Series）或多列数据（pd.DataFrame）"""
    pass
```

### B2. `_try_sources` 空结果判断逻辑不够精确

**涉及文件**: `analysis_v2/data/router.py:184-217`

**发现**: `_try_sources` 将空 DataFrame、空列表、空字典都视为"失败"并尝试下一个源：

```python
if isinstance(result, pd.DataFrame) and result.empty:
    continue
if isinstance(result, list) and len(result) == 0:
    continue
if isinstance(result, dict) and len(result) == 0:
    continue
```

问题在于，对于 `get_industry_list`、`get_stock_info`、`get_index_components` 这类本应返回列表或字典的方法，"空结果"是合法的（例如某股票确实没有行业分类数据）。当前逻辑会遍历所有源后返回空容器，无法区分"所有源都无数据"和"数据源本身返回空"。

更关键的是，`_result_type=dict` 的调用（如 `get_stock_info`）只影响最终兜底返回值类型，不影响中间的空判断逻辑。

**严重程度**: **低** — 当前行为虽然不完美但可接受。如需改进，可以引入 `Optional[T]` 语义：`None` 表示数据源不可用，空容器表示数据源可用但无数据。

### B3. `get_factor_kanban_values` 静默吞没所有异常

**涉及文件**: `analysis_v2/factors/api/core.py:185-237`

**发现**:
```python
for factor_name in factors:
    for symbol in stocks:
        try:
            calc_result = factor_instance.compute(...)
            ...
        except Exception:
            continue  # ← 所有异常被静默忽略
```

对于 100 只股票 x N 个因子的看板计算，任何因子的任何错误都不会被记录或报告。这使得调试极其困难——如果某个因子返回了全 NaN 数据，用户无法知道是因为数据不可用还是计算错误。

**严重程度**: **中** — 应至少记录警告日志以便排查。

---

## 审计方向三：缓存接口契约与安全 (Cache Interface Contract)

### C1. `FactorStore.merge()` 中 SQL 注入风险

**涉及文件**: `analysis_v2/core/cache/store.py:208-220`

**发现**:
```python
paths_str = ", ".join(f"'{f}'" for f in done_files)
sql = f"""
    COPY (
        SELECT * FROM read_parquet([{paths_str}], union_by_name=true)
        ORDER BY "{index_name}"
    ) TO '{target_path}' (FORMAT PARQUET, COMPRESSION 'snappy')
"""
conn.execute(sql)
```

文件路径 `f` 和 `index_name` 直接通过 f-string 拼入 SQL。虽然当前 `done_files` 来自 `date_dir.glob()` 的可信来源，`index_name` 来自 parquet 文件的索引名，但：
- 如果文件路径中包含单引号（虽然 unlikely），SQL 会被破坏
- `index_name` 如果包含双引号或特殊字符，ORDER BY 子句会被破坏
- 这不是用户输入导致的注入，但违反了"构造 SQL 不使用参数化"的最佳实践

**严重程度**: **低** — 在当前使用场景下没有实际可利用的注入路径，但代码结构上存在风险。如果将来缓存目录可被外部控制，则风险上升。

**修复方向**: 使用 DuckDB 的参数化查询或至少对路径中的特殊字符进行转义。

### C2. `FactorStore.read()` 中同样存在 SQL 拼接

**涉及文件**: `analysis_v2/core/cache/store.py:326-332`

```python
cols = ", ".join(f'"{f}"' for f in factors) if factors else "*"
sql = f'SELECT {cols} FROM read_parquet(\'{parquet_path}\')'
if symbols:
    index_col = self._get_index_column(conn, parquet_path)
    sym_str = ", ".join(f"'{s}'" for s in symbols)
    sql += f' WHERE "{index_col}" IN ({sym_str})'
```

同样的模式：`parquet_path`、`index_col`、`symbols` 都直接拼入 SQL。股票代码中如果包含单引号会导致 SQL 语法错误。

**严重程度**: **低** — 同上，当前场景下无实际风险。

### C3. `FactorStore` 缺少对输入参数的基本验证

**涉及文件**: `analysis_v2/core/cache/store.py`

**发现**: 所有公开方法对参数格式没有任何验证：

| 方法 | 缺少的验证 |
|------|-----------|
| `write_temp(date, category, data)` | `date` 格式、`category` 是否含路径遍历字符 |
| `merge(date, category, pids)` | `date` 格式、`category` 安全性 |
| `read(date, category, symbols)` | `symbols` 是否为空列表 |
| `read_range(start, end, category)` | `start <= end` 日期顺序 |
| `write_meta(date, meta)` | `meta` 是否可序列化 |

**严重程度**: **低** — 无效参数通常会导致下游文件系统或 DuckDB 操作自然失败，但错误信息不友好。

### C4. `FactorCacheManager` 与 `FactorStore` 的接口边界模糊

**涉及文件**: `analysis_v2/core/cache/manager.py`, `analysis_v2/core/cache/store.py`

**发现**: `FactorCacheManager` 几乎是 `FactorStore` 的透传层。`manager.py` 中每个方法直接 delegate 给 `store`：

```python
def put_temp(self, ...): return self._store.write_temp(...)
def merge(self, ...): return self._store.merge(...)
def put(self, ...): return self._store.put(...)
def get(self, ...): return self._store.read(...)
def get_range(self, ...): return self._store.read_range(...)
...
```

`manager.py` 仅在 `cleanup_temps` 中添加了额外的逻辑（收集日期并遍历清理），其余都是直接透传。这意味着 `FactorCacheManager` 没有提供足够的编排价值来证明其存在。

**严重程度**: **低** — 设计冗余，增加了一层间接性。如果未来需要在这里添加业务逻辑（如权限检查、metrics 上报），这层抽象是有意义的。

---

## 与上一次审计的对照

| 上次编号 | 问题 | 当前状态 |
|---------|------|---------|
| #1 | `AbstractDataSource` 缺失 `get_ah_premium`/`get_limit_list` | **已修复** — 两个方法已存在于抽象接口和路由中 |
| #2 | `DataLoader` 无视 `adjust` 参数 | **待验证** — DataLoader 文件在当前代码库中位置可能已变更 |
| #3 | `FactorBase` 三种数据获取路径混用 | **仍存在** — `fetch_ohlcv`, `data_source`, `_fetch_ohlcv` 三种方式依然共存 |
| #4 | 返回值类型不一致（DataFrame vs None vs 空列表） | **部分修复** — 路由器统一了空返回值逻辑，但类型注解问题仍在 |
| #5 | `compute()` 返回类型注解与实际不一致 | **仍存在** — 仍声明为 `-> pd.Series` |
| #6 | 日期参数命名不一致 (`date` vs `end_date`) | **仍存在** |
| #7 | `DataLoader.get_index_components` 忽略 `date` | **待验证** — DataLoader 可能已重构 |
| #8 | `DataSourceContext` 单例与类方法不匹配 | **仍存在** — `__new__` 冗余 |
| #9 | 多列因子列名展开规则不透明 | **仍存在** — `{col}_{symbol}` 格式未文档化 |
| #10 | `normalize_date` 错误信息不友好 | **仍存在** |
| #11 | `safe_divide` 死代码分支 | **仍存在** |

---

## 新增问题汇总

| 编号 | 问题 | 严重程度 | 审计方向 |
|------|------|---------|---------|
| A1 | 约 35 个抽象方法在所有数据源中均为 STUB | **中** | Data Source Contract |
| A2 | EastMoney 适配器中存在死代码和重复方法定义 | **高** | Data Source Contract |
| A3 | 方法级与数据类型级路由优先级不一致 | **低** | Data Source Contract |
| A4 | `get_ah_premium` 忽略 symbol/start_date/end_date 参数 | **高** | Data Source Contract |
| A5 | `get_index_components` 返回格式不一致（mock 带后缀，akshare 不带） | **中** | Data Source Contract |
| A6 | `get_analyst_forecast` 返回单行 DataFrame 而非时间序列 | **中** | Data Source Contract |
| B1 | `compute()` 返回类型注解 `pd.Series` 但实际返回 `DataFrame` | **中** | Return Type Consistency |
| B2 | `_try_sources` 空结果判断无法区分"无数据"和"源不可用" | **低** | Return Type Consistency |
| B3 | `get_factor_kanban_values` 静默吞没所有异常 | **中** | Return Type Consistency |
| B4 | `FetchMixin.fetch_valuation` 缺少 `start_date` 参数 | **中** | Return Type Consistency |
| C1 | `FactorStore.merge()` SQL 注入风险（f-string 拼接） | **低** | Cache Interface Contract |
| C2 | `FactorStore.read()` 同样存在 SQL 拼接 | **低** | Cache Interface Contract |
| C3 | `FactorStore` 缺少输入参数验证 | **低** | Cache Interface Contract |
| C4 | `FactorCacheManager` 与 `FactorStore` 接口边界模糊 | **低** | Cache Interface Contract |
| D1 | `EmptyDataError` 在 _shared.py 和 exceptions.py 中重复定义且基类不同 | **中** | Error Type Consistency |
| D2 | `RequiredColumnsError` 同样重复定义 | **中** | Error Type Consistency |
| D3 | `check_numeric_columns` 硬编码依赖特定子模块的异常类 | **中** | Error Type Consistency |
| D4 | `@cached_fetch` 装饰器在 fetcher 中不一致应用 | **低** | Error Type Consistency |

---

## 补充审计发现（Data Source / Factor 层详细审查）

### A4: `get_ah_premium` 忽略 `symbol`、`start_date`、`end_date` 参数

**文件**: `data/akshare_adapter.py:1461-1502`

`get_ah_premium` 方法按照 AbstractDataSource 契约接受 `symbol`、`start_date`、`end_date` 参数，但实现中调用 `ak.ah_market()` 返回所有 AH 溢价数据的静态快照，完全未按 symbol 或日期范围过滤。

```python
def get_ah_premium(self, symbol, start_date, end_date):
    df = ak.ah_market()  # 返回全部数据，忽略所有参数
    return df
```

**影响**: 传入特定股票代码或日期范围的调用方会收到全部数据，导致分析结果错误。

**修复方向**: 在返回前按 `symbol` 列和日期范围过滤 DataFrame。

---

### A5: `get_index_components` 返回格式不一致

**文件**: `data/akshare_adapter.py:985-1015`, `data/mock_adapter.py:1078-1125`

- **MockDataSource** 返回带 `.XSHG/.XSHE` 后缀的代码：`"600001.XSHG"`（第 1123 行）
- **AKShareDataSource** 通过 `_normalize_symbol` 标准化，去除后缀：`"600001"`（第 1010 行）

**影响**: 调用方无法可靠依赖返回代码的格式。切换数据源可能导致下游解析逻辑崩溃。

**修复方向**: 在 `AbstractDataSource.get_index_components` 文档字符串中标准化返回格式。

---

### A6: `get_analyst_forecast` 返回单行 DataFrame 而非时间序列

**文件**: `data/akshare_adapter.py:1577-1608`

抽象契约文档说明返回按日期索引的时间序列，但实现将所有行设为今天的日期：

```python
df["date"] = pd.Timestamp.today().normalize()  # 所有行都是今天
df = self._set_datetime_index(df, "date")
```

**影响**: 返回的 DataFrame 具有非唯一的 DatetimeIndex，会导致时间序列分析或合并操作出错。

**修复方向**: 使用源数据中有意义的日期列作为索引，或文档化说明这是横截面端点。

---

### B4: `FetchMixin.fetch_valuation` 缺少 `start_date` 参数

**文件**: `factors/base.py:45-54`

`FetchMixin.fetch_valuation` 只传递 `end_date`，忽略 `start_date`：

```python
# AbstractDataSource 契约:
def get_valuation(self, symbol, start_date=None, end_date=None): ...

# FetchMixin 实现:
def fetch_valuation(self, symbol, end_date=None):
    return ds.get_valuation(symbol, end_date=end_date)  # start_date 从未传递
```

**影响**: 使用 `fetch_valuation` 的因子无法请求日期范围，始终获取从开始到结束的全部数据。

**修复方向**: 将 `start_date` 参数添加到 `fetch_valuation` 并透传。

---

### D1: `EmptyDataError` 在两个位置重复定义，基类不同

**文件**: `core/interfaces/_shared.py:50-52`, `core/interfaces/exceptions.py:193`

```python
# _shared.py (第 50 行):
class EmptyDataError(Exception):
    pass

# exceptions.py (第 193 行):
class EmptyDataError(StockMinuteValidationError):
    pass
```

两者均在 `core/interfaces/__init__.py` 中被导入。

**影响**: 根据导入路径不同，`try/except EmptyDataError` 可能捕获不同的异常类型。

**修复方向**: 统一到单一位置定义。`_shared` 版本更适合作为通用异常。

---

### D2: `RequiredColumnsError` 同样重复定义

**文件**: `core/interfaces/_shared.py:45`, `core/interfaces/exceptions.py:181`

与 `EmptyDataError` 同样的问题，两处定义有不同的基类。

---

### D3: `check_numeric_columns` 硬编码依赖特定子模块

**文件**: `core/interfaces/_quality.py:58`

```python
def check_numeric_columns(df, columns):
    from .market_data.get_stock_minute.validator import StockMinuteValidationError
```

`_quality` 模块本应提供可复用的数据质量检查，但 `check_numeric_columns` 硬编码导入了特定子模块的异常类。

**影响**: 创建了从通用质量模块到特定数据接口的不必要依赖。

**修复方向**: 从共享的 `exceptions.py` 导入异常，或在 `_shared.py` 中定义新的 `NumericTypeError`。

---

### D4: `@cached_fetch` 装饰器在 fetcher 中不一致应用

**文件**: `data/fetcher.py`

大部分 `fetcher.py` 函数有 `@cached_fetch` 装饰，但所有扩展数据函数（第 768-1041 行）均未装饰：

- 无 `@cached_fetch`: `get_dragon_tiger_list`, `get_concept_list`, `get_etf_list`, `get_cpi_data`, `get_top_shareholders` 等约 50 个函数
- 有 `@cached_fetch`: `get_stock_daily`, `get_valuation`, `get_index_daily`, `get_bond_yield` 等约 20 个函数

**影响**: 扩展数据函数调用完全绕过缓存层。

**修复方向**: 对所有 fetcher 函数一致应用 `@cached_fetch`，或文档化缓存策略。

---

## 建议优先级

1. **[高] A2** — 删除 EastMoney 适配器中的死代码和重复方法定义，避免未来维护中引入错误
2. **[高] A4** — `get_ah_premium` 忽略所有参数，导致调用方获取错误数据
3. **[中] A1** — 对 STUB 方法进行标记或拆分接口，降低新开发者的认知负担
4. **[中] B1** — 修正 `compute()` 返回类型注解，使类型系统与实际行为一致
5. **[中] B3** — 在 `get_factor_kanban_values` 中添加异常日志记录
6. **[中] B4** — `fetch_valuation` 添加 `start_date` 参数
7. **[中] D1/D2** — 统一 `EmptyDataError` 和 `RequiredColumnsError` 的单一位置定义
8. **[中] D3** — 消除 `check_numeric_columns` 的硬编码依赖
9. **[低] C1/C2** — 对 SQL 拼接进行参数化或转义，消除潜在注入路径
10. **[低] D4** — 统一 `@cached_fetch` 装饰策略

---

## 契约测试用例

已编写包含 5 个测试类、14 个测试用例的契约测试文件：

**文件**: `tests/test_api_contracts.py`

| 测试类 | 覆盖内容 |
|---|---|
| `TestAbstractDataSourceContracts` | 验证 MockDataSource 实现所有抽象方法且签名匹配；测试 `get_ah_premium` 的 symbol 过滤 |
| `TestFactorResultContracts` | 验证 `to_wide()`, `to_long()`, `to_panel()`, `summary()` 返回正确类型和预期键 |
| `TestErrorTypeContracts` | 检测 `EmptyDataError` 重复定义；验证 `_shared.EmptyDataError` 基类；检查 `_quality.py` 中的硬编码导入 |
| `TestDataSourceContextContract` | 验证单例行为、AbstractDataSource 类型、核心方法存在性 |
| `TestFetcherContract` | 验证核心 fetcher 函数有 `@cached_fetch` 装饰器 |
