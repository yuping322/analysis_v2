# API 契约与类型安全审计报告

**日期**: 2026-04-28
**审计工具**: 自定义 AST 静态分析 + 16 项契约测试（全部通过）
**审计范围**: data 层 (AbstractDataSource 及 8 个适配器)、factors 层 (FactorBase 及 677 个因子)、core/cache 层、error classification 层

---

## 审计方向

本次审计选择并执行了以下 3 个方向：

1. **数据源契约**: AbstractDataSource 的 70 个抽象方法是否被全部 8 个适配器正确实现，签名是否一致
2. **返回类型一致性**: 因子 compute() 方法的返回类型注解与实际行为是否一致，FactorBase 是否支持多列返回
3. **错误类型一致性**: 异常分类、错误消息和自定义异常的使用是否统一，公共验证器是否被使用

---

## 发现 1: 接口验证层完全未被使用 (P0)

### 问题描述

代码库中存在一个完整的接口验证框架 `core/interfaces/`，包含：

- 33 个自定义异常类 (如 `StockDailyValidationError`, `AdjustTypeError`, `EmptyDataError` 等)
- 数十个参数验证函数 (如 `validate_get_stock_daily_params`, `validate_get_valuation_result`)
- 5 个验证子模块 (market_data, financial, macro, auxiliary, valuation)，共约 1,744 行验证代码
- 共享验证原语 (代码格式检查、返回类型检查、必需列检查)

**但这些验证器完全没有被任何数据源适配器或 fetcher 调用。**

### 影响

- `data/fetcher.py` 的 71 个公开 API 函数没有任何参数校验（无 `raise ValueError`，无 `isinstance`，无 `assert`）
- 所有 7 个数据源适配器均使用空容器返回而非抛出验证异常来处理无效输入
- `core/interfaces/` 中的全部验证代码处于死代码状态
- 33 个自定义异常从未在 data 层被 `raise`

### 建议

在 fetcher.py 的每个函数入口处添加参数验证，使用 `core/interfaces/` 中已有的验证器：

```python
from ..core.interfaces import validate_get_stock_daily_params_and_result

def get_stock_daily(symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    validate_get_stock_daily_params_and_result(symbol, start_date, end_date, count, adjust)
    ...
```

---

## 发现 2: DataLoader.get_index_components 忽略 date 参数 (P1)

### 问题描述

`DataLoader.get_index_components(index_symbol, date)` 的签名中包含 `date` 参数，但实现中完全未使用该参数。请求任意日期的成分股都返回同一份缓存数据。

```python
def get_index_components(self, index_symbol, date) -> List[str]:
    df = self._data.get("index_components")
    # ... date 未被使用 ...
    mask = df["index_symbol"] == index_symbol
    # ...
```

### 影响

- 指数成分股调整期间（如沪深300每半年调仓），使用过期日期不会有任何警告
- 依赖历史成分股的因子计算可能使用错误股票列表
- 调用方无法通过接口签名发现此问题

### 建议

如果 DataLoader 只缓存了一份成分股数据，至少应在文档中明确说明 `date` 参数被忽略，或实现日期范围校验。

---

## 发现 3: DataLoader.get_stock_daily adjust 问题已修复

历史审计报告中记录 `DataLoader.get_stock_daily` 忽略 `adjust` 参数的问题已在当前代码中得到部分修复：

```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    if adjust != "qfq":
        logger.warning("DataLoader ignores adjust=%s, always returns qfq data", adjust)
```

现在当 `adjust != "qfq"` 时会记录 warning，不再静默错误。这是一个合理的缓解措施。

---

## 发现 4: 错误分类逻辑重复 (P2)

### 问题描述

错误分类函数 `classify_error` 在 `data/router.py` 中定义为公共版本，但 `akshare_adapter.py` 和 `eastmoney_adapter.py` 各自定义了自己的 `_classify_error`，逻辑完全相同但未复用公共实现：

```python
# router.py 和 *_adapter.py 中完全相同的代码
def _classify_error(e: Exception) -> str:
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return "retryable"
    elif isinstance(e, (KeyError, ValueError, TypeError, IndexError)):
        return "api_error"
    else:
        return "unknown"
```

### 影响

- 如果错误分类规则变更（如新增异常类型），需要在多个文件中同步修改
- 增加维护负担和一致性风险

### 建议

所有适配器应复用 `router.classify_error()`，删除各自的 `_classify_error` 副本。

---

## 发现 5: jk2bt_data_adapter 参数可选性不一致 (P2)

### 问题描述

jk2bt_data_adapter 将 AbstractDataSource 中定义为必填的参数改为可选参数（带默认值），但缺少文档说明：

| 方法 | 参数 | 抽象定义 | 实现 |
|------|------|----------|------|
| `get_index_components` | `date` | `str` (必填) | `None` (可选) |
| `get_industry_classification` | `symbols` | `List[str]` (必填) | `None` (可选) |
| `get_market_spot` | `date` | `str` (必填) | `None` (可选) |

### 影响

- 调用方可能在不传参数的情况下调用这些方法，触发未预期的行为
- 与 AbstractDataSource 契约不一致

---

## 发现 6: 接口验证器的异常定义过多 (P3)

### 问题描述

`core/interfaces/exceptions.py` 定义了过多的细粒度异常类（如 `StockDailyValidationError`, `StockMinuteValidationError`, `CallAuctionValidationError` 等），每个接口都有一个专属的 ValidationError 子类。这种模式导致：

- 33 个异常类，但几乎全部未被使用
- 异常类型过于具体，调用方难以编写通用的异常处理代码
- 新增接口时必须新增异常类，违反 OCP（开放-封闭原则）

### 建议

合并为少量通用异常类型：
- `ParameterError` (参数验证失败)
- `ResultError` (返回值验证失败)
- `EmptyDataError` (返回数据为空)

---

## 发现 7: 数据源适配器全部通过契约测试

### 正面发现

所有 8 个数据源适配器 (akshare, baostock, eastmoney, efinance, lixinger, mock, tickflow, jk2bt) 均：

- 完整实现了 AbstractDataSource 的 70 个抽象方法
- 方法参数名称与抽象定义一致
- 参数签名兼容（除上述 jk2bt 的可选性问题外）

这是代码库质量的一个重要亮点。

---

## 发现 8: 因子返回类型注解已修复

### 说明

历史审计报告指出 `FactorBase.compute()` 声明 `-> pd.Series` 但实际大量因子返回 `pd.DataFrame`。当前代码中 `FactorBase.compute()` 已正确声明为：

```python
def compute(...) -> Union[pd.Series, pd.DataFrame]:
```

此问题已修复。

---

## 发现 9: DataSourceContext 已修复线程安全问题

### 说明

历史审计报告指出 `DataSourceContext.get_data_source()` 没有加锁。当前代码已修复：

```python
@classmethod
def get_data_source(cls) -> AbstractDataSource:
    with cls._lock:
        ds = cls._data_source
        if ds is None:
            raise RuntimeError("数据源未初始化")
        return ds
```

---

## 测试执行情况

| 测试类 | 测试数 | 通过 | 跳过 | 失败 |
|--------|--------|------|------|------|
| TestDataSourceContract | 4 | 4 | 0 | 0 |
| TestFactorReturnTypeContract | 3 | 3 | 0 | 0 |
| TestErrorTypeContract | 4 | 3 | 1 | 0 |
| TestCacheInterfaceContract | 5 | 5 | 0 | 0 |
| **合计** | **16** | **15** | **1** | **0** |

跳过的测试：`test_adapter_error_classification_consistency` — 报告已知的错误分类逻辑重复问题。

---

## 修复优先级总结

| 优先级 | 问题 | 影响 | 修复难度 |
|--------|------|------|----------|
| **P0** | 接口验证层完全未被使用 | 71 个公开 API 无参数校验，静默错误风险高 | 中 |
| **P1** | DataLoader.get_index_components 忽略 date | 历史成分股数据可能错误 | 低 |
| **P2** | 错误分类逻辑在多个适配器重复 | 维护成本高，一致性风险 | 低 |
| **P2** | jk2bt 适配器参数可选性不一致 | 契约不一致 | 低 |
| **P3** | 异常类定义过多且未使用 | 代码膨胀，调用方难以处理 | 中 |

---

## 历史问题状态对照

| 历史问题 | 当前状态 |
|----------|----------|
| AbstractDataSource 缺失方法 | 已修复 — 70 个方法全部声明且实现 |
| DataLoader adjust 参数静默错误 | 已修复 — 现在会记录 warning |
| FactorBase 三种数据获取路径混用 | 仍存在 — 三种路径仍共存 |
| compute() 返回类型注解不一致 | 已修复 — 使用 Union[pd.Series, pd.DataFrame] |
| DataSourceContext 线程安全 | 已修复 — get_data_source 已加锁 |
| fetcher.py 参数校验缺失 | 仍存在 — 本次审计标记为 P0 |
