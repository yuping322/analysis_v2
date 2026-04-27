# API 契约审计报告

**日期**: 2026-04-27 19:28
**分支**: api-contract-audit-2026-04-27-1928
**审计范围**: data/ 层和 factors/ 层的接口契约

---

## 一、审计方向

本次审计选择了以下三个方向：

1. **数据源契约**：AbstractDataSource 的接口定义与各实现类（MockDataSource、Jk2btDataAdapter、AKShareDataSource）的方法一致性
2. **返回类型一致性**：因子返回值类型是否符合声明，公开 API 返回类型是否与文档一致
3. **缓存接口契约**：FactorCacheManager / FactorStore 的接口一致性和方法对齐

---

## 二、发现的契约违背

### P0 — 破坏性 API 变更

#### 1. fetcher.py 调用了 AbstractDataSource 中不存在的方法

**文件**: `analysis_v2/data/fetcher.py`

`fetcher.py` 中有两个函数调用了数据源上的方法，但这些方法**未声明在 AbstractDataSource 接口中**：

| fetcher 函数 | 调用的 DS 方法 | 是否在 AbstractDataSource 中 |
|---|---|---|
| `get_ah_premium()` | `ds.get_ah_premium()` | **否** |
| `get_limit_list()` | `ds.get_limit_list()` | **否** |

**影响**：
- 任何新的 AbstractDataSource 实现都会缺少这两个方法，运行时触发 `AttributeError`
- `AKShareDataSource` 也未实现这两个方法，调用将直接失败
- MockDataSource 和 Jk2btDataAdapter 虽然实现了，但属于非契约扩展

**修复建议**：将 `get_ah_premium` 和 `get_limit_list` 添加为 AbstractDataSource 的抽象方法，或在 fetcher.py 中添加 `hasattr` 防御检查。

### P1 — 类型注解不一致

#### 2. 日期参数类型注解不匹配

**文件**: `analysis_v2/data/abstract_data_source.py` vs `analysis_v2/data/jk2bt_data_adapter.py`

AbstractDataSource 声明的日期参数类型为 `Optional[str]`：

```python
# AbstractDataSource (abstract_data_source.py)
def get_stock_daily(
    self,
    symbol: str,
    start_date: Optional[str] = None,  # str
    end_date: Optional[str] = None,     # str
    ...
) -> pd.DataFrame:
```

但 Jk2btDataAdapter 使用了 `Optional[datetime]`：

```python
# Jk2btDataAdapter (jk2bt_data_adapter.py)
def get_stock_daily(
    self,
    symbol: str,
    start_date: Optional[datetime] = None,  # datetime!
    end_date: Optional[datetime] = None,     # datetime!
    ...
) -> pd.DataFrame:
```

而 `fetcher.py` 通过 `normalize_date()` 将参数转换为 `datetime` 后传给抽象方法：

```python
start = normalize_date(start_date)  # returns datetime or None
end = normalize_date(end_date)      # returns datetime or None
return ds.get_stock_daily(symbol, start, end, count, adjust)
```

**影响**：类型检查工具（mypy）会报告类型不兼容；实际运行时因 Python 的动态类型不会出错，但造成代码可读性和维护性下降。

**受影响的方法**（Jk2btDataAdapter 中使用 `Optional[datetime]` 而非 `Optional[str]`）：
- `get_stock_daily`
- `get_stock_daily_batch`
- `get_valuation`
- `get_index_valuation`
- `get_finance_indicators`
- `get_index_daily`
- `get_industry_daily`
- `get_bond_yield`
- `get_money_flow`
- `get_north_money`
- `get_north_money_holdings`
- `get_trading_calendar`
- `get_ah_premium`
- `get_margin_trading`
- `get_analyst_forecast`
- `get_shareholder_data`
- `get_macro_indicator`
- `get_limit_list`

#### 3. `get_index_components` 的 `date` 参数必填/可选不一致

| 层 | 签名 |
|---|---|
| AbstractDataSource | `date: str` （必填） |
| fetcher.py | `date: Optional[str] = None` （可选） |
| Jk2btDataAdapter | `date: Optional[str] = None` （可选） |
| AKShareDataSource | `date: str` （必填） |
| MockDataSource | `date: str` （必填） |

**影响**：调用方使用 `get_index_components("000300")` 不带 date 参数时，对 MockDataSource 和 AKShareDataSource 会因缺少必填参数而报错。

**修复建议**：统一将 AbstractDataSource 中的 `date` 参数改为 `Optional[str] = None`，并确保所有实现类都处理 `None` 的情况。

#### 4. `get_stock_info` 返回类型缺少泛型参数

```python
# AbstractDataSource
def get_stock_info(self, symbol: str) -> Dict:  # 裸 Dict
```

应为 `Dict[str, Any]` 以提供完整的类型信息。

### P2 — 潜在问题

#### 5. `get_market_spot` 的 date 参数处理不一致

| 层 | 签名 | date 处理 |
|---|---|---|
| AbstractDataSource | `date: str` （必填） | 无默认值 |
| fetcher.py | `date: Optional[str] = None` | 传 `None` 给 DS |
| MockDataSource | `date: str` | 签名必填，但使用 `date` 变量做 hash |
| AKShareDataSource | `date: str` | 参数存在但未使用（调用 `stock_zh_a_spot()` 获取实时数据） |

fetcher.py 可能将 `None` 传给 AKShareDataSource 的 `get_market_spot(date: str)`，导致类型不匹配。

#### 6. `get_dividend` 返回列与文档不一致

AbstractDataSource 文档声明返回列包括 `ex_date`，但 MockDataSource 使用 `DatetimeIndex` 存储日期，DataFrame 中没有 `ex_date` 列。fetcher.py 文档还声明了 `record_date` 和 `dividend_yield` 列，但 AbstractDataSource 接口中未包含。

#### 7. `cached_fetch` 装饰器未使用 `functools.wraps`

**文件**: `analysis_v2/core/cache/memory.py`

```python
def cached_fetch(func):
    def wrapper(*args, **kwargs):
        ...
    return wrapper  # 没有 @functools.wraps(func)
```

这导致被装饰的函数丢失 `__name__`、`__doc__` 等元数据，影响调试和内省。

#### 8. FactorCacheManager 与 FactorStore 的 `delete` 方法不一致

`FactorStore` 有 `delete(date: str)` 方法，但 `FactorCacheManager` 没有对应的委托方法。调用方只能使用 `invalidate()` 方法。

---

## 三、类型注解问题列表

| # | 文件 | 问题 | 严重度 |
|---|---|---|---|
| 1 | abstract_data_source.py | `get_stock_info` 返回 `Dict` 缺少泛型参数 | P1 |
| 2 | jk2bt_data_adapter.py | 18+ 个方法的日期参数使用 `Optional[datetime]` 而非 `Optional[str]` | P1 |
| 3 | fetcher.py | `get_ah_premium` 和 `get_limit_list` 调用不存在于接口的方法 | P0 |
| 4 | fetcher.py | `get_index_components` 的 `date` 参数为 Optional，但接口声明为必填 | P1 |
| 5 | fetcher.py | `get_market_spot` 传 None 给需要 str 的方法 | P2 |
| 6 | mock_adapter.py | `get_dividend` 缺少文档声明的 `ex_date` 列 | P2 |
| 7 | memory.py | `cached_fetch` 缺少 `functools.wraps` | P2 |
| 8 | manager.py | `FactorCacheManager` 缺少 `delete()` 方法委托 | P2 |

---

## 四、兼容性检查

最近 15 次 commit 中涉及的 API 相关变更：

| Commit | 描述 | 是否破坏性 |
|---|---|---|
| 858926a | refactor: classify API errors and tighten adjusted_profit fallback | 否 — 内部错误分类 |
| f591d68 | fix: correct quality factor weights and add technical factor metadata | 否 — 因子元数据变更 |

未发现明显的破坏性 API 变更。主要风险来自上述未解决的契约不一致问题。

---

## 五、修复优先级和建议

### P0 — 立即修复

1. **将 `get_ah_premium` 和 `get_limit_list` 添加为 AbstractDataSource 的抽象方法**
   - 在 `abstract_data_source.py` 中添加 `@abstractmethod` 声明
   - 在 `AKShareDataSource` 中实现（或在 fetcher 中添加 try/except 防御）

### P1 — 尽快修复

2. **统一 Jk2btDataAdapter 的日期参数类型注解为 `Optional[str]`**
   - 内部实现可以继续处理 `datetime`，但签名应与接口一致
   - 或在 AbstractDataSource 中将类型改为 `Optional[Union[str, datetime]]`

3. **统一 `get_index_components` 的 `date` 参数为 `Optional[str] = None`**
   - 修改 AbstractDataSource 接口
   - 修改 AKShareDataSource 和 MockDataSource 处理 `None` 的情况

4. **修复 `get_stock_info` 返回类型为 `Dict[str, Any]`**

### P2 — 建议修复

5. 在 `cached_fetch` 装饰器上添加 `@functools.wraps(func)`
6. 为 `FactorCacheManager` 添加 `delete()` 方法委托
7. 统一 `get_dividend` 的返回列声明与实现
8. 统一 `get_market_spot` 的 date 参数处理

---

## 六、契约测试

已编写契约测试文件：`tests/test_api_contract_20260427_1928.py`

测试覆盖：
- AbstractDataSource 所有抽象方法在 MockDataSource 中的实现检查
- 方法签名参数一致性验证
- 返回类型正确性验证（DataFrame / List / Dict / DatetimeIndex）
- 错误处理验证（未知因子、空输入、无效日期、未初始化数据源）
- FactorRegistry 的 compute 返回类型验证

注意：由于 `akshare` 模块在当前环境不可用，完整测试需要在安装 akshare 的环境中运行。

---

## 七、结论

代码库的数据源接口设计整体清晰，但存在以下核心问题：

1. **接口膨胀未同步**：AbstractDataSource 接口与实际使用之间存在方法缺失（get_ah_premium, get_limit_list），这是最严重的契约违背
2. **类型注解漂移**：Jk2btDataAdapter 中大量方法的日期参数类型与接口声明不一致
3. **参数必填/可选不一致**：多个方法的参数在接口和实现中存在必填/可选的差异

建议优先修复 P0 问题，防止新数据源实现出现运行时错误。
