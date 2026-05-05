# API 契约与类型安全审计报告

**日期:** 2026-04-28 17:40
**审计方向:** 数据源契约、因子返回类型、错误类型一致性、缓存接口契约

---

## 审计范围

| 审计方向 | 覆盖范围 |
|----------|----------|
| 数据源契约 | `AbstractDataSource` 抽象方法签名 vs `fetcher.py` 封装层 vs `MockDataSource` 实现 |
| 因子返回类型 | `FactorBase.compute()` 类型注解 vs `compute_batch` 实际处理逻辑 |
| 错误类型一致性 | `core/interfaces/_shared.py` vs `core/interfaces/exceptions.py` 异常类 |
| 缓存接口契约 | `FactorCacheManager` vs `FactorStore` 方法签名对齐 |

---

## 发现的契约违背

### P0 — `fetcher.py` 与 `AbstractDataSource` 参数必填性不一致

**严重程度:** P0（破坏性变更风险）
**影响范围:** 所有数据源实现

三个方法的 `date` 参数在 `AbstractDataSource` 中声明为必填（无默认值），但在 `fetcher.py` 中标记为可选（`Optional[str] = None`）：

| 方法 | `AbstractDataSource` | `fetcher.py` |
|------|---------------------|--------------|
| `get_market_spot` | `date: str`（必填） | `date: Optional[str] = None` |
| `get_index_components` | `date: str`（必填） | `date: Optional[str] = None` |
| `get_analyst_forecast` | `symbol: str`（必填）| `symbol: str, start_date/end_date: Optional[Union[str, datetime]]` |

**具体风险：**

`get_index_components` 最为严重。`fetcher.py` 中：
```python
def get_index_components(index_symbol: str, date: Optional[str] = None) -> List[str]:
    ds = DataSourceContext.get_data_source()
    return ds.get_index_components(index_symbol, date)  # date=None 传入
```

`MockDataSource` 实现将 `None` 转为字符串 `"None"` 用于确定性种子生成，这意味着请求不同日期的成分股会返回相同结果。真实数据源（如 `AKShareDataSource`）如果未处理 `None`，会产生 `TypeError`。

**修复建议：**
1. 在 `AbstractDataSource` 中将 `date` 改为 `Optional[str] = None`
2. 在各具体实现中添加 `date=None` 时的默认行为（如使用当前日期）

---

### P1 — `FactorBase.compute()` 返回类型注解不完整

**严重程度:** P1（类型检查失效）
**影响范围:** 所有因子计算

```python
# 基类声明
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
```

但 `compute_batch` 方法（`base.py:152-217`）明确处理了 `pd.DataFrame` 返回值：
```python
if isinstance(result, pd.DataFrame) and not result.empty:
    ...
```

MACD、KDJ、Boll、ADX 等多列因子实际返回 `DataFrame`，但类型注解只声明了 `pd.Series`。这导致：
- IDE 自动补全提示不完整
- mypy 等静态类型检查器会误报或漏报
- 调用方如果依赖类型注解做后续处理，可能出错

**修复建议：**
```python
def compute(...) -> Union[pd.Series, pd.DataFrame]:
```

或在类上增加明确的 `multi_column: bool = False` 属性来标记多列因子。

---

### P1 — 异常类重复定义

**严重程度:** P1（异常捕获失败风险）
**影响范围:** 所有接口验证模块

`core/interfaces/_shared.py` 和 `core/interfaces/exceptions.py` 分别定义了同名但不同的异常类：

| 异常类 | `_shared.py` | `exceptions.py` | 相同对象？ |
|--------|-------------|-----------------|-----------|
| `ReturnTypeError` | 继承 `Exception` | 继承 `InterfaceError` | 否 |
| `RequiredColumnsError` | 继承 `Exception` | 继承 `InterfaceError` | 否 |
| `EmptyDataError` | 继承 `Exception` | 继承 `StockMinuteValidationError` | 否 |

**风险场景：**
```python
from analysis_v2.core.interfaces._shared import ReturnTypeError

try:
    validate_return_type(result)
except ReturnTypeError:  # 只捕获 _shared 版本
    pass

# 但如果 validate 内部抛出的是 exceptions.ReturnTypeError，
# 这个 except 不会捕获它
```

**修复建议：**
在 `exceptions.py` 中使用别名而非重复定义：
```python
from ._shared import ReturnTypeError, RequiredColumnsError, EmptyDataError
```

---

### P2 — `FactorResult.dates` 类型注解与实际存储类型不符

**严重程度:** P2（文档化问题）
**影响范围:** FactorResult 使用者

`FactorResult` 声明 `dates: List[str]`，但 `QueryBuilder.run()` 传入的是从 `DataFrame.index` 提取的日期对象（通常是 `pd.Timestamp`）：

```python
# query.py:217
dates = list(data[factors[0]].index) if factors else []  # 这是 pd.Timestamp 列表

return FactorResult(data=data, securities=securities, factors=factors, dates=dates)
```

**修复建议：** 将类型注解改为 `List[Any]` 或 `List[Union[str, datetime]]`。

---

### P2 — `get_industry_classification` 参数可选性不一致

**严重程度:** P2
**影响范围:** 行业分类数据获取

```python
# abstract_data_source.py
def get_industry_classification(self, symbols: List[str], level: IndustryLevel = "sw_l1")

# fetcher.py
def get_industry_classification(symbols: Optional[List[str]] = None, level = "sw_l1")
```

`fetcher.py` 允许 `symbols=None`（返回全部），但 `AbstractDataSource` 要求必填。`MockDataSource` 中 `symbols=None` 会触发 `TypeError`（`None` 无法迭代）。

---

### P2 — `check_numeric_columns` 存在不必要的跨模块依赖

`core/interfaces/_quality.py` 中的 `check_numeric_columns` 导入了 `StockMinuteValidationError`：

```python
from .market_data.get_stock_minute.validator import StockMinuteValidationError
```

这个依赖使 `_quality.py`（通用质量检查模块）依赖于具体接口实现（get_stock_minute）。如果 `get_stock_minute/validator.py` 被重构或移除，`_quality.py` 会直接崩溃。

---

## 确认已解决的问题（从历史审计）

| 历史问题 | 当前状态 |
|----------|----------|
| `AbstractDataSource` 缺失 `get_ah_premium`/`get_limit_list` | **已修复** — 已在 abstract_data_source.py 中声明 |
| `DataSourceContext.__new__` 单例与类方法不匹配 | **仍存在** — `__new__` 单例实现存在但从未被使用（所有方法都是 `@classmethod`） |
| `normalize_date` 错误信息不友好 | **仍存在** — 未加参数名，错误信息不够明确 |

## 正面发现

| 项目 | 状态 |
|------|------|
| `MockDataSource` 完整实现所有抽象方法 | 通过 — 共 66 个抽象方法全部实现 |
| `MockDataSource` 关键方法签名匹配 | 通过 — 参数名和数量与 `AbstractDataSource` 完全一致 |
| `FactorCacheManager` 与 `FactorStore` 接口对齐 | 通过 — `put`、`get`、`exists`、`invalidate` 等方法签名一致 |
| `FactorResult` 各输出方法返回类型一致 | 通过 — `to_wide/to_long/to_panel/to_dict/summary` 均返回预期类型 |

---

## 修复优先级

| 优先级 | 问题 | 建议修复方式 |
|--------|------|-------------|
| P0 | `fetcher.py` 与 `AbstractDataSource` 参数必填性不一致 | 统一 `AbstractDataSource` 中的可选参数为 `Optional[str] = None` |
| P1 | `compute()` 返回类型注解不完整 | 改为 `Union[pd.Series, pd.DataFrame]` |
| P1 | 异常类重复定义 | `exceptions.py` 中使用别名引用 `_shared.py` 的异常 |
| P2 | `FactorResult.dates` 类型注解不准 | 改为 `List[Any]` 或更精确的类型 |
| P2 | `get_industry_classification` 参数可选性不一致 | 在 `AbstractDataSource` 中标为 `Optional[List[str]] = None` |
| P2 | `check_numeric_columns` 跨模块依赖 | 改用 `_shared.py` 中的基础异常类 |

---

## 附录：测试文件

验证测试已写入 `tests/test_api_contract_20260428_v2.py`，包含 8 个测试用例覆盖上述所有审计方向。
