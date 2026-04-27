# API 契约一致性与接口设计审计报告

本文档从**接口契约一致性、参数规范、返回值约定、多层接口对齐**的角度对 analysis_v2 代码库进行审查。

---asdfasdf---

## 1. `AbstractDataSource` 契约不完整 — `fetcher.py` 调用了未声明的方法

**文件：**
- `analysis_v2/data/abstract_data_source.py`（抽象接口定义）
- `analysis_v2/data/fetcher.py`（便捷封装层）

`fetcher.py` 中有 3 个函数调用了 `AbstractDataSource` 上**不存在**的抽象方法：

```python
# fetcher.py:605-621
def get_ah_premium(symbol, ...):
    return ds.get_ah_premium(symbol, start, end)   # AbstractDataSource 没有此方法

# fetcher.py:646-662
def get_limit_list(symbol, ...):
    return ds.get_limit_list(symbol, start, end)   # AbstractDataSource 没有此方法

# fetcher.py 中 get_market_spot 的 date 参数签名不一致
def get_market_spot(date=None):
    return ds.get_market_spot(date)                # AbstractDataSource 要求 date 为必填
```

### 问题

| 方法 | fetcher.py 签名 | AbstractDataSource 签名 | 差异 |
|------|-----------------|------------------------|------|
| `get_market_spot` | `date: Optional[str] = None` | `date: str`（必填） | fetcher 允许 None，抽象接口要求必填 |
| `get_index_components` | `date: Optional[str] = None` | `date: str`（必填） | 同上 |
| `get_ah_premium` | 存在 | **不存在** | 抽象接口缺失 |
| `get_limit_list` | 存在 | **不存在** | 抽象接口缺失 |

### 影响

- 新实现 `AbstractDataSource` 的开发者不知道需要实现 `get_ah_premium` 和 `get_limit_list`
- 调用 `get_market_spot()` 不传 date 时，在 `DataLoader` 中会静默返回空 DataFrame，但其他实现可能抛 `TypeError`
- 接口的"契约"不再是可靠的文档——实现者必须以 `fetcher.py` 为准而非以 `AbstractDataSource` 为准

### 修复方向

在 `AbstractDataSource` 中补全缺失的抽象方法声明，并统一可选参数的默认值约定。

---

## 2. `DataLoader` 无视 `adjust` 参数 — 缓存数据丢失复权类型信息

**文件：** `analysis_v2/daily_job/data_loader.py:188-202`

```python
def get_stock_daily(
    self,
    symbol: str,
    start_date=None,
    end_date=None,
    count=None,
    adjust="qfq",   # ← 签名中有 adjust 参数
) -> pd.DataFrame:
    df = self._daily_by_symbol.get(symbol)  # ← 但从未使用 adjust
    if df is None or df.empty:
        return pd.DataFrame()
    if count is not None and count > 0:
        df = df.tail(count)
    return df  # ← 总是返回预加载的数据，忽略 adjust
```

`_load_daily` 内部调用 `get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)` 时也没有传 `adjust`，意味着使用默认前复权。

### 问题

- 因子如果通过 `data_source.get_stock_daily(symbol, adjust="hfq")` 请求后复权数据，实际拿到的仍然是前复权
- 参数 `adjust` 在签名中存在但行为上被忽略，违反**最小惊讶原则**
- 任何依赖后复权/不复权数据的因子会静默得到错误数据

### 影响

- 需要后复权的因子（如某些动量因子、收益率计算）结果偏差
- 无法通过接口签名发现这个问题——只有仔细阅读实现才会发现

### 修复方向

选项 A：在 `_load_daily` 中加载多份复权数据（内存开销大）

选项 B：在 `DataLoader` 的方法签名中去掉 `adjust` 参数，文档中明确说明缓存数据固定使用前复权

选项 C（推荐）：在方法开头检查 `adjust != "qfq"` 时抛 `ValueError` 或记录 warning，避免静默错误

---

## 3. `FactorBase` 数据获取路径混乱 — 三种方式共存

**文件：** `analysis_v2/factors/base.py`

`FactorBase` 同时提供了三种获取数据的方式，但没有统一的使用约定：

```python
# 路径 1：FetchMixin.fetch_ohlcv() → data.fetcher.get_ohlcv() → DataSourceContext
def fetch_ohlcv(self, symbol, end_date=None, count=100):
    from ..data.fetcher import get_ohlcv
    return get_ohlcv(symbol, end_date=end_date, count=count)

# 路径 2：data_source 属性 → DataSourceContext.get_data_source()
@property
def data_source(self):
    from ..data.abstract_data_source import DataSourceContext
    return DataSourceContext.get_data_source()

# 路径 3：_fetch_ohlcv() → self.data_source.get_stock_daily()
def _fetch_ohlcv(self, symbol, end_date, kwargs, default_count=100, warmup=50):
    return self.data_source.get_stock_daily(symbol, end_date=end_date,
                                            count=fetch_count, adjust="qfq"), count
```

### 问题

| 维度 | fetch_ohlcv | data_source | _fetch_ohlcv |
|------|-------------|-------------|--------------|
| 默认 count | 100 | 无默认 | 100（可配置） |
| warmup | 无 | 无 | 50 |
| adjust | 通过 fetcher 默认 qfq | 由调用方决定 | 硬编码 qfq |
| 缓存 | 经过 @cached_fetch | 取决于实现 | 无 |
| 使用场景 | ExpressionFactor 使用 | 部分因子直接使用 | refactor 文档计划废弃 |

实际因子代码中三种方式混用：

```python
# ExpressionFactor 用 fetch_ohlcv
df = self.fetch_ohlcv(symbol, end_date=end_date, count=count + 50)

# technical.py 中的因子用 _fetch_ohlcv
df, count = self._fetch_ohlcv(symbol, end_date, kwargs)

# 部分因子直接 self.data_source
df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
```

### 影响

- 新开发者无法确定应该用哪种方式获取数据
- 三种路径的缓存行为、warmup 逻辑、复权类型全部不同
- `refactor_fetch_ohlcv.md` 计划废弃 `_fetch_ohlcv`，但没有明确替代方案中是否统一走 `data_source`

### 修复方向

- 明确**唯一推荐路径**：因子统一使用 `self.data_source.get_stock_daily(...)`
- 废弃 `FetchMixin.fetch_ohlcv`（它绕过了 `data_source` 属性，直接走 fetcher 全局函数）
- 如果 warmup 是通用需求，在 `FactorBase` 上提供一个统一的 `_get_data_with_warmup` 方法

---

## 4. 返回值类型不一致 — DataFrame vs 空 DataFrame vs None vs 空列表

`AbstractDataSource` 的方法声明了不同的返回类型，但 `DataLoader` 实现在各种"数据不可用"场景下的返回值不一致：

```python
# 返回空 DataFrame
def get_stock_minute(self, ...):  return pd.DataFrame()
def get_call_auction(self, ...):  return pd.DataFrame()
def get_market_spot(self, ...):   return pd.DataFrame()
def get_macro_indicator(self, ...): return pd.DataFrame()
def get_margin_trading(self, ...):  return pd.DataFrame()
def get_index_valuation(self, ...): return pd.DataFrame()
def get_industry_daily(self, ...):  return pd.DataFrame()

# 返回空列表
def get_industry_list(self, ...):  return []

# 返回空字典
def get_stock_info(self, ...):     return {}  # 声明为 Dict

# 返回空 DatetimeIndex
def get_trading_calendar(self, ...): return pd.DatetimeIndex([])
```

### 问题

虽然每种类型的"空值"在类型层面是对的，但问题在于：

1. **调用方无法区分"数据源确实没有数据"和"此方法在 DataLoader 中未实现"**。两者都返回空容器。
2. **没有统一的"未实现"标记**。如果 `DataLoader` 应该告诉调用方"这个方法我没有数据，请走其他方式获取"，它应该抛 `NotImplementedError` 而非返回空容器。
3. `get_stock_info` 声明返回 `Dict` 但调用方可能期望 `None` 表示股票不存在——空字典 `{}` 和"不存在"无法区分。

### 影响

- 下游代码必须为每种方法写不同的"空值检查"逻辑
- 静默返回空容器导致下游因子计算时不会报错，但会产生全 NaN 结果

### 修复方向

定义统一的"未实现"语义：

```python
class DataSourceMethodNotAvailable(Exception):
    """数据源不支持此方法"""
    pass

# DataLoader 中：
def get_stock_minute(self, symbol, date, freq="5min"):
    raise DataSourceMethodNotAvailable(
        "DataLoader does not cache minute-level data"
    )
```

或者在 `AbstractDataSource` 中提供默认的"返回空"实现，让子类选择 override 或 raise。

---

## 5. `compute()` 接口声明与多列因子返回值不一致

**文件：** `analysis_v2/factors/base.py:96-120`

```python
@abstractmethod
def compute(
    self,
    symbol: str,
    end_date: Optional[str] = None,
    **kwargs
) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
    pass
```

但实际中大量因子返回 `pd.DataFrame`：

```python
# MACD 因子返回 DataFrame（3列）
# KDJ 因子返回 DataFrame（3列）
# Boll 因子返回 DataFrame（3列）
# ADX 因子返回 DataFrame（多列）
```

`compute_batch` 方法（base.py:145-218）虽然处理了多列情况，但 `compute` 的声明与实际行为不匹配。

### 问题

- 类型注解声明 `-> pd.Series` 但实际返回 `pd.DataFrame`
- 调用方如果只信任类型注解（如 IDE 提示、静态类型检查），会误以为只有单列
- `FactorRegistry.compute_factors_batch` 的文档说返回 `{factor_name: DataFrame}`，但 `compute_factors`（base.py:1000-1035）的实现中又对 DataFrame 返回值做了特殊处理（展开为 `{name}_{col}`）

### 修复方向

修改 `compute` 的返回类型注解：

```python
def compute(...) -> Union[pd.Series, pd.DataFrame]:
    """Returns: 因子值序列（pd.Series）或多列数据（pd.DataFrame）"""
```

或者引入明确的协议：

```python
# 单列因子返回 Series
# 多列因子返回 DataFrame，并在类上标注：
multi_column: bool = False
output_columns: List[str] = []
```

---

## 6. 日期参数在不同层的命名和类型不一致

同一份"日期"概念在代码中使用了不同的参数名和类型：

```python
# AbstractDataSource.get_stock_daily
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq")

# AbstractDataSource.get_stock_minute
def get_stock_minute(self, symbol, date, freq="5min")     # ← 用 date 而非 end_date

# AbstractDataSource.get_call_auction
def get_call_auction(self, symbol, date)                   # ← 用 date

# AbstractDataSource.get_index_components
def get_index_components(self, index_symbol, date)         # ← 用 date

# AbstractDataSource.get_market_spot
def get_market_spot(self, date)                            # ← 用 date

# FactorBase.compute
def compute(self, symbol, end_date=None, **kwargs)         # ← 用 end_date

# FactorBase.fetch_ohlcv
def fetch_ohlcv(self, symbol, end_date=None, count=100)    # ← 用 end_date

# DataLoader._build_daily_index 内部
# 使用 "date" 作为 DataFrame 列名

# runner.py main()
date = args.date or datetime.now().strftime("%Y-%m-%d")   # ← 用 date
```

### 问题

| 场景 | 参数名 | 类型 | 可为 None |
|------|--------|------|-----------|
| 时间区间查询 | `end_date` | `Optional[str]` | 是 |
| 单日数据查询 | `date` | `str` | 否（但 DataLoader 允许 None） |
| 因子计算 | `end_date` | `Optional[str]` | 是 |
| DataLoader._load_index_components | 内部使用 `date` | `str` | - |

更严重的是 `fetcher.py` 中部分函数允许 `date=None` 而 `AbstractDataSource` 要求必填：

```python
# fetcher.py
def get_market_spot(date: Optional[str] = None) -> pd.DataFrame:
    return ds.get_market_spot(date)  # date=None 传入

# AbstractDataSource
@abstractmethod
def get_market_spot(self, date: str) -> pd.DataFrame:  # 要求必填
```

### 影响

- 开发者容易混淆应该传 `date` 还是 `end_date`
- 静态类型检查无法捕获 None 传给必填参数的错误
- DataLoader 中 `get_index_components(self, index_symbol, date)` 的 `date` 参数被忽略（见 Section 7）

---

## 7. `DataLoader.get_index_components` 忽略 `date` 参数

**文件：** `analysis_v2/daily_job/data_loader.py:284-293`

```python
def get_index_components(self, index_symbol, date) -> List[str]:
    df = self._data.get("index_components")
    if df is None or df.empty:
        return []
    mask = df["index_symbol"] == index_symbol
    result = df.loc[mask]
    if "symbol" in result.columns:
        return result["symbol"].tolist()
    return []
```

`date` 参数在签名中但完全未使用。这意味着：

- 请求 "2026-01-01" 的成分股和 "2026-04-26" 的成分股返回的是同一份数据
- 指数成分股调整期间（如沪深300每半年调仓），使用过期日期不会有任何警告

### 修复方向

如果 DataLoader 只缓存了一份成分股数据，应在方法中加入日期校验：

```python
def get_index_components(self, index_symbol, date) -> List[str]:
    df = self._data.get("index_components")
    if df is None or df.empty:
        return []

    # 如果缓存中有 date 列，进行日期过滤
    if "date" in df.columns:
        mask = (df["index_symbol"] == index_symbol) & (df["date"] == date)
    else:
        mask = df["index_symbol"] == index_symbol

    result = df.loc[mask]
    if "symbol" in result.columns:
        return result["symbol"].tolist()
    return []
```

或在文档中明确说明 `date` 参数在 DataLoader 模式下被忽略。

---

## 8. `DataSourceContext` 单例模式与 `__new__` 实现不一致

**文件：** `analysis_v2/data/abstract_data_source.py:628-671`

```python
class DataSourceContext:
    _instance = None
    _data_source: Optional[AbstractDataSource] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def set_data_source(cls, data_source):
        cls._data_source = data_source

    @classmethod
    def get_data_source(cls):
        if cls._data_source is None:
            raise RuntimeError("数据源未初始化")
        return cls._data_source
```

### 问题

1. **`__new__` 实现了单例，但所有方法都是 `@classmethod`**——这意味着 `DataSourceContext()` 的实例化和 `DataSourceContext.set_data_source()` 的使用模式完全不匹配。调用方实际上不需要创建实例，直接用类方法即可。`__new__` 的存在是多余的。

2. **类级别的可变状态**：`_data_source` 是类属性，所有模块共享同一个可变状态。在 `FactorComputer.compute` 中：

```python
old_ds = DataSourceContext.get_data_source()
DataSourceContext.set_data_source(data_loader)
try:
    results = FactorRegistry.compute_factors_batch(...)
finally:
    DataSourceContext.set_data_source(old_ds)
```

如果 `compute_factors_batch` 中有异步操作或回调使用了数据源，它们可能读到切换过程中的中间状态。

3. **与之前文档重复**：`concurrency_resource_audit.md` 已提到此问题，但这里从 API 设计角度补充——`DataSourceContext` 的存在本身就暴露了接口设计的不完整。如果因子计算需要明确的数据源，应该通过参数传递而不是全局状态。

### 修复方向

- 移除 `__new__` 单例实现，简化为纯静态工具类
- 或在 API 层面改为显式的数据源传递：`compute(data_source=...)` 而非隐式全局切换

---

## 9. `FactorBase.compute_batch` 中多列因子的列名展开规则不透明

**文件：** `analysis_v2/factors/base.py:193-200`

```python
if is_multi_col:
    frames = []
    for col_name, symbol_dict in results.items():
        df = pd.DataFrame(symbol_dict)
        df.columns = [f"{col_name}_{c}" for c in df.columns]  # ← 列名格式
        frames.append(df)
    return pd.concat(frames, axis=1)
```

多列因子的列名被格式化为 `{subcol}_{symbol}`，但这个规则没有在任何地方文档化：

- `FactorComputer._parse_multi_column` 用 `col.rsplit("_", 1)` 来反向解析
- 如果子列名本身包含下划线（如 `macd_dif`），解析会正确工作因为 `rsplit(_, 1)` 从右侧分割
- 但如果将来有因子使用 `{subcol_with_underscore}_{symbol_with_underscore}` 格式，解析可能出错

### 影响

- 列名解析规则依赖"股票代码不包含下划线"的隐含假设——但部分代码使用 `000001.XSHE`（含点号）和 `000001_SZ`（含下划线）两种格式
- `FactorComputer._detect_multi_column` 的探测逻辑 `parts = col.rsplit("_", 1)` 依赖同样的假设

### 修复方向

在 `FactorBase` 的 docstring 中明确列名展开规则，或使用不会与股票代码冲突的分隔符（如 `|`）。

---

## 10. `normalize_date` 的异常行为不一致

**文件：** `analysis_v2/core/utils.py:83-99`

```python
def normalize_date(date):
    if date is None:
        return None
    if isinstance(date, str):
        return pd.Timestamp(date)  # ← 无效字符串抛 ValueError
    return pd.Timestamp(date)
```

`fetcher.py` 中所有函数都调用了 `normalize_date`：

```python
def get_stock_daily(symbol, start_date=None, end_date=None, ...):
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    return ds.get_stock_daily(symbol, start, end, count, adjust)
```

如果用户传入 `"2026/13/45"` 这样的无效日期：

- `pd.Timestamp("2026/13/45")` 会抛 `ValueError`
- 错误信息是 pandas 内部格式，不会告诉用户哪个函数的哪个参数有问题
- 调用链很长，最终用户看到的 traceback 可能没有提到 `normalize_date`

### 修复方向

```python
def normalize_date(date, param_name="date"):
    if date is None:
        return None
    try:
        if isinstance(date, str):
            return pd.Timestamp(date)
        return pd.Timestamp(date)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid {param_name}: {date!r}. Expected YYYY-MM-DD.") from e
```

---

## 11. `safe_divide` 中存在永远不会执行的死代码分支

**文件：** `analysis_v2/core/utils.py:27-41`

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):  # ← 死分支
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result
```

第三个分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 永远不会执行：
- 如果 `b` 是 ndarray，第二个分支已经捕获了
- 如果 `a` 是 Series 且 `b` 不是 Series，第二个分支检查了 `isinstance(b, np.ndarray)`，如果不满足则进入第三分支——但此时 `a` 是 Series、`b` 既不是 Series 也不是 ndarray，这个组合很少见（例如 `a=Series, b=int`），而且除法 `a / b` 在 pandas 中 Series / scalar 本身就能正确处理

### 修复方向

删除死分支，简化为：

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) or isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result
```

---

## 总结

| # | 问题 | 严重程度 | 影响范围 |
|---|------|---------|---------|
| 1 | `AbstractDataSource` 缺失 `get_ah_premium`/`get_limit_list` | **高** | 新数据源实现不完整 |
| 2 | `DataLoader.get_stock_daily` 忽略 `adjust` 参数 | **高** | 后复权数据静默错误 |
| 3 | `FactorBase` 三种数据获取路径混用 | **中** | 代码一致性差 |
| 4 | "未实现"方法返回空容器而非抛异常 | **中** | 调用方无法区分无数据/未实现 |
| 5 | `compute()` 返回类型注解与实际不一致 | **中** | 静态类型检查失效 |
| 6 | 日期参数名在不同层混用 `date`/`end_date` | **中** | 开发者困惑 |
| 7 | `DataLoader.get_index_components` 忽略 `date` | **中** | 过期成分股无警告 |
| 8 | `DataSourceContext` 单例与类方法不匹配 | **低** | 设计冗余 |
| 9 | 多列因子列名展开规则不透明 | **低** | 未来扩展风险 |
| 10 | `normalize_date` 错误信息不友好 | **低** | 调试困难 |
| 11 | `safe_divide` 死代码分支 | **低** | 维护负担 |

建议优先处理：**问题 1**（补全抽象接口）和**问题 2**（修复 adjust 参数），这两个问题会导致静默的数据错误且难以排查。
