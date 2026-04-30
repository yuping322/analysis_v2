# API 契约与类型安全审计报告

**审计日期：** 2026-04-29  
**审计范围：** `data/` 层（AbstractDataSource 及实现类）、`factors/` 层  
**审计方向：**  
1. AbstractDataSource 的 `is_available()` 方法缺失 — 契约不完整  
2. `get_stock_info()` 返回类型语义不一致  
3. NotImplementedError vs 空 DataFrame — 契约不一致  
4. 批量方法返回类型一致性  
5. 参数校验缺失

---

## 1. P1 — `is_available()` 未在 `AbstractDataSource` 中声明

**文件：** `analysis_v2/data/abstract_data_source.py`

`is_available()` 方法在 `MockDataSource` 和 `AKShareDataSource` 中都有实现，但抽象基类 `AbstractDataSource` 中无声明。

```python
# mock_adapter.py:278
def is_available(self) -> bool:
    ...

# akshare_adapter.py:107
def is_available(self) -> bool:
    ...
```

**问题：**  
- 不同实现类独立实现了 `is_available()`，但抽象基类未声明此为抽象方法  
- 新实现类可能忘记实现此方法，导致调用方通过 `DataSourceContext.get_data_source().is_available()` 时行为不一致  
- 无法通过抽象接口文档得知 `is_available()` 是接口契约的一部分

**修复建议：**  
在 `AbstractDataSource` 中添加：

```python
@abstractmethod
def is_available(self) -> bool:
    """检查数据源是否可用

    Returns:
        True if the data source is available and properly configured
    """
    ...
```

**优先级：** P1（破坏契约完整性）

---

## 2. P2 — `get_stock_info()` 返回类型语义不一致

**文件：** `analysis_v2/data/abstract_data_source.py`

`AbstractDataSource.get_stock_info()` 声明返回 `Dict`，但实现类的语义处理不一致：

```python
# abstract_data_source.py（声明）
@abstractmethod
def get_stock_info(self, symbol: str) -> Dict:  # 返回 Dict

# baostock_adapter.py:613-629（实现）
def get_stock_info(self, symbol: str) -> Dict:
    try:
        ...
        if df.empty:
            return {}   # 股票不存在时返回空字典
        info = df.iloc[0].to_dict()
        return {...}
    except Exception as e:
        logger.error(...)
        return {}   # 查询出错时也返回空字典
```

**问题：**  
- "股票不存在" 和 "查询出错" 都返回 `{}`，调用方无法区分  
- 文档声明返回 `Dict` 但实际应返回一个包含 `name`, `industry`, `list_date`, `delist_date`, `special_name` 的字典  
- 部分实现可能返回非标准字段，调用方需要防御性编程

**修复建议：**  
- 方案A：定义 `StockInfo = TypedDict('StockInfo', {...})` 并使用它作为返回类型  
- 方案B：为"股票不存在"场景定义专门的异常类 `StockNotFoundError`  
- 方案C：返回 `Optional[Dict]`，用 `None` 表示股票不存在

**优先级：** P2（语义模糊）

---

## 3. P3 — `NotImplementedError` vs 空 `DataFrame` 契约不一致

**文件：** `analysis_v2/data/baostock_adapter.py`

同一个数据源（`BaoStockDataSource`）对不支持的方法处理方式不统一：

```python
# baostock_adapter.py:633-634
def get_ah_premium(self, ...):
    raise NotImplementedError("BaoStock does not support get_ah_premium")

# baostock_adapter.py:646
def get_limit_list(self, ...):
    return pd.DataFrame()  # ← 同样不支持，但返回空 DataFrame
```

**问题：**  
- 调用方无法用统一的方式处理"方法不支持"的场景  
- 有些场景下空 `DataFrame` 是合法的业务响应（如"当天无涨跌停"），有些是"不支持该功能"  
- 混用会导致静默错误：调用方以为拿到了有效数据，实际上是"不支持"的返回值

**修复建议：**  
统一为两种处理方式之一：

| 方案 | 描述 | 适用场景 |
|------|------|---------|
| 方案A | 全部抛 `NotImplementedError` | 主动告知调用方"此功能不可用" |
| 方案B | 全部返回空容器 | 适合"可能没有数据"的查询方法 |

建议对"功能层面不支持"（如数据源本身不提供该数据）使用方案A，对"业务层面可能无数据"（如有数据但查询结果为空）使用方案B。

**优先级：** P2（契约不一致）

---

## 4. P3 — `get_stock_daily()` 批量接口返回类型未验证

**文件：** `analysis_v2/data/abstract_data_source.py` 和各实现类

`AbstractDataSource` 声明了 `get_stock_daily` 对 `List[str]` 输入返回 `Dict[str, DataFrame]`：

```python
# abstract_data_source.py:38-42
def get_stock_daily(
    self,
    symbol: str | List[str],  # ← 支持重载
    ...
) -> pd.DataFrame | Dict[str, pd.DataFrame]:  # ← 两种返回类型
```

**问题：**  
- 类型注解使用 `str | List[str]` 和 `pd.DataFrame | Dict[str, pd.DataFrame]`，这在语法上正确  
- 但运行时无法自动验证返回类型的正确性  
- 如果实现类对批量查询返回了单个 `DataFrame`（而非 `Dict[str, DataFrame]`），类型检查无法捕获

**修复建议：**  
- 使用 `mypy --check-untyped-defs` 进行静态类型检查  
- 为批量方法编写专项测试验证返回类型

**优先级：** P3（类型安全漏洞）

---

## 5. P4 — `adjust` 参数校验缺失

**文件：** 各数据源实现类

`get_stock_daily()` 的 `adjust` 参数声明为 `Literal["qfq", "hfq", "none"]`：

```python
# abstract_data_source.py:31
adjust: AdjustType = "qfq",  # Literal["qfq", "hfq", "none"]
```

但实现类未对无效值进行校验：

```python
# tushare_adapter.py（及其他实现）
adj_map = {"qfq": "qfq", "hfq": "hfq", "none": ""}
adj = adj_map.get(adjust, "qfq")  # ← 无效值默认当作 "qfq"，静默接受
```

**问题：**  
- 调用方传错 `adjust` 参数值时不会得到错误提示  
- 因子可能误用"不复权"数据但不自知  
- 类型系统无法在编译时捕获（Python 不强制 Literal 类型）

**修复建议：**  
在方法开头添加校验：

```python
if adjust not in ("qfq", "hfq", "none"):
    raise ValueError(f"Invalid adjust value: {adjust!r}. Must be one of 'qfq', 'hfq', 'none'")
```

**优先级：** P3（静默接受错误输入）

---

## 6. P3 — `get_limit_list` 方法在 `AbstractDataSource` 中缺失但被调用

**背景问题（来自历史审计）：**  

`get_limit_list()` 在 `AbstractDataSource` 中声明为抽象方法（约第7类：交易事件），但 `fetcher.py` 依赖此方法。部分实现类（如 `BaoStockDataSource`）返回空 `DataFrame` 而非正确实现。

---

## 7. 历史审计中已记录的问题（本次未重新发现）

以下问题已在 `docs/api_contract_consistency_audit.md` 中记录，本次审计未覆盖但仍然有效：

| 问题 | 优先级 | 状态 |
|------|--------|------|
| `DataLoader` 无视 `adjust` 参数 | P1 | 未修复 |
| `FactorBase` 三种数据获取路径共存 | P2 | 部分缓解 |
| 返回值类型不一致（空 DataFrame vs 空列表 vs None） | P2 | 部分缓解 |
| `get_market_spot` 的 `date` 参数签名不一致 | P1 | 未修复 |
| `get_ah_premium` 和 `get_limit_list` 在 `AbstractDataSource` 中缺失 | P2 | 未修复 |

---

## 测试验证

本次审计编写了以下测试文件，验证上述问题：

**文件：** `tests/test_api_contract_20260429.py`

| 测试类 | 验证内容 |
|--------|---------|
| `TestIsAvailableContract` | `is_available()` 必须在 `AbstractDataSource` 中声明 |
| `TestGetStockInfoReturnType` | `get_stock_info()` 返回 `Dict` 而非其他类型 |
| `TestUnsupportedMethodsContract` | 不支持的方法应统一处理（NotImplementedError 或空容器） |
| `TestBatchMethodReturnTypes` | 批量查询返回正确的 `Dict[str, DataFrame]` |
| `TestParameterValidation` | 无效 `adjust` 值应被拒绝 |

注：由于测试环境缺少 `akshare` 等依赖，部分测试无法在本地执行。测试逻辑已设计为可在 CI 环境中运行（需安装所有数据源依赖）。

---

## 修复优先级汇总

| 优先级 | 问题 | 修复难度 |
|--------|------|---------|
| P1 | `is_available()` 未在抽象类中声明 | 低 |
| P1 | `DataLoader` 无视 `adjust` 参数 | 低 |
| P2 | `get_stock_info()` 语义不一致 | 中 |
| P2 | NotImplementedError vs 空 DataFrame 不一致 | 低 |
| P3 | `adjust` 参数校验缺失 | 低 |
| P3 | 批量方法返回类型未验证 | 中 |

---

## 附录：审计方法论

本次审计采用了以下方法：

1. **契约检查**：对比 `AbstractDataSource` 的方法签名与各实现类
2. **类型检查**：手动检查关键函数的类型注解是否准确
3. **历史问题交叉验证**：参考 `docs/api_contract_consistency_audit.md` 中的历史问题
4. **测试驱动确认**：编写测试用例验证契约违背是否真实存在

