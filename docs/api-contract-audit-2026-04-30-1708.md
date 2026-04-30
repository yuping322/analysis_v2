# API 契约与类型安全审计报告

**审计日期**: 2026-04-30
**审计方向**: 数据源契约、因子注册契约、返回类型一致性、参数校验
**审计范围**: analysis_v2/data/、analysis_v2/factors/、analysis_v2/core/

---

## 1. 审计方向与范围

本次审计随机选择了以下 3 个方向：

1. **数据源契约** — AbstractDataSource 接口完整性检查
2. **因子注册契约** — FactorRegistry 线程安全与一致性
3. **返回类型一致性** — 因子 compute() 返回类型与声明一致性

---

## 2. 发现的问题

### 2.1 P0 — `safe_divide` 中存在永远不会执行的死代码分支

**文件**: `analysis_v2/core/utils.py:27-41`

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):      # 分支1
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):    # 分支2
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):    # 分支3 ← 死分支
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            ...
```

**问题分析**: 第三分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 永远不会执行：

- 如果 `b` 是 ndarray，分支 2 的 `isinstance(b, np.ndarray)` 已经捕获
- 如果 `a` 是 pd.Series 且 `b` 不是 ndarray：分支 1 要求 `isinstance(b, pd.Series)` 为 True，不满足则进入分支 2 检查 `isinstance(a, np.ndarray)` 和 `isinstance(b, np.ndarray)`，两者都不满足才可能进入分支 3 —— 但此时 `a` 是 Series，`b` 既不是 Series 也不是 ndarray。这个组合在实际上下文之外只有 `a=Series, b=scalar`（如 `int`、`float`），此时 pandas 的广播行为已经由分支 1 处理了（Series / scalar 会触发 pandas 的广播）

**修复方向**: 删除第三个 elif 分支：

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

### 2.2 P1 — `is_available()` 未在 `AbstractDataSource` 中声明

**文件**: `analysis_v2/data/abstract_data_source.py`

`mock_adapter.py` 中实现了 `is_available()` 方法：

```python
def is_available(self) -> bool:
    return True
```

但 `AbstractDataSource` 中没有对应的 `@abstractmethod def is_available()`。

这导致：
- `AKShareDataSource`、`JoinQuantDataSource` 等实现类可能实现了 `is_available`，但契约不强制要求
- 调用方无法通过 `AbstractDataSource` 接口统一判断数据源可用性
- 无法静态检查所有数据源是否实现此方法

**修复方向**: 在 `AbstractDataSource` 中添加：

```python
@abstractmethod
def is_available(self) -> bool:
    """检查数据源是否可用"""
    ...
```

---

### 2.3 P1 — `DataRouter.get_stock_daily` 忽略 `adjust` 参数

**文件**: `analysis_v2/data/router.py:463`

```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    return self._try_sources("daily_ohlcv", "get_stock_daily", symbol, start_date, end_date, count, adjust)
```

`adjust` 参数传递给了底层调用，但 `_try_sources` 方法内部如何处理该参数取决于具体实现。问题在于：

- `AbstractDataSource.get_stock_daily` 的 `adjust` 参数类型是 `AdjustType = Literal["qfq", "hfq", "none"]`
- `DataRouter` 将 `adjust` 作为字符串传递，未验证其值是否符合字面量类型
- 如果用户传入 `adjust="invalid"`，错误会在数据源层面才抛出，位置不明确

**修复方向**: 在 `DataRouter.get_stock_daily` 入口添加参数校验：

```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    if adjust not in ("qfq", "hfq", "none"):
        raise ValueError(f"adjust must be one of 'qfq', 'hfq', 'none', got {adjust!r}")
    return self._try_sources("daily_ohlcv", "get_stock_daily", symbol, start_date, end_date, count, adjust)
```

---

### 2.4 P2 — `FactorRegistry.register_expression_func` 缺少线程锁保护

**文件**: `analysis_v2/factors/base.py`

`register_expression_func` 方法直接调用 `ExpressionFactor.register_func`，没有加锁：

```python
@classmethod
def register_expression_func(cls, name: str, func: Callable) -> None:
    ExpressionFactor.register_func(name, func)  # 无锁调用
```

而 `FactorRegistry.register()`、`FactorRegistry.get()` 都使用 `with cls._lock` 保护。

**问题**: 如果两个线程同时调用 `register_expression_func`，`ExpressionFactor.register_func` 的内部状态更新可能产生竞态条件。

**修复方向**: 添加锁保护：

```python
@classmethod
def register_expression_func(cls, name: str, func: Callable) -> None:
    with cls._lock:
        ExpressionFactor.register_func(name, func)
```

---

### 2.5 P2 — `get_market_spot` 参数签名不一致

**文件**: `analysis_v2/data/abstract_data_source.py`

`AbstractDataSource.get_market_spot` 定义为：

```python
def get_market_spot(self, date: str) -> pd.DataFrame:
```

`date` 为必填参数 `str`。但 `router.py` 中路由方法为：

```python
def get_market_spot(self, date=None):
    return self._try_sources("market_spot", "get_market_spot", date)
```

允许 `date=None`，会传递给数据源的 `get_market_spot(date=None)`。

**影响**: 如果调用方通过 `DataRouter` 调用 `get_market_spot(date=None)`，会静默传递给实际数据源。某些数据源在 `date=None` 时行为不确定。

**修复方向**: 统一 `date` 参数语义，要么在 `AbstractDataSource` 中将 `date` 改为 `Optional[str]`，要么在 `DataRouter` 中校验 `date` 不为 None。

---

### 2.6 P3 — `router.py` 方法缺乏类型注解

**文件**: `analysis_v2/data/router.py:463-520`

`DataRouter` 的所有公共方法都缺少返回类型注解。`AbstractDataSource` 定义了完整的类型签名，但 `DataRouter` 作为中间层没有反映这些类型。

**影响**: 静态类型检查工具（mypy）无法追踪类型信息通过 `DataRouter` 的传递。

**修复方向**: 为 `DataRouter` 的方法添加完整类型注解。

---

## 3. 历史审计已记录问题（验证状态）

来自 `docs/api_contract_consistency_audit.md` 的问题状态：

| # | 问题 | 状态 |
|---|------|------|
| 1 | `AbstractDataSource` 缺失 `get_ah_premium`/`get_limit_list` | ✅ 已在 AbstractDataSource 中实现 |
| 2 | `DataLoader.get_stock_daily` 忽略 `adjust` 参数 | ⚠️ 仍存在于 `DataRouter` 层 |
| 3 | "未实现"方法返回空容器而非抛异常 | ⚠️ 部分适配器仍返回空 DataFrame |
| 4 | `compute()` 返回类型注解不一致 | ⚠️ 部分因子仍返回 `pd.Series` 标注为 `pd.DataFrame` |
| 5 | `normalize_date` 错误信息不友好 | ⚠️ 未改进 |

---

## 4. 总结

| 问题 | 严重程度 | 文件 |
|------|---------|------|
| `safe_divide` 死代码分支 | **P0** | `analysis_v2/core/utils.py` |
| `is_available()` 未在抽象接口中声明 | **P1** | `analysis_v2/data/abstract_data_source.py` |
| `DataRouter.get_stock_daily` adjust 参数未校验 | **P1** | `analysis_v2/data/router.py` |
| `register_expression_func` 缺少线程锁 | **P2** | `analysis_v2/factors/base.py` |
| `get_market_spot` date 参数不一致 | **P2** | `analysis_v2/data/router.py` |
| `DataRouter` 方法缺少类型注解 | **P3** | `analysis_v2/data/router.py` |

**建议优先处理**：`safe_divide` 死分支（不影响运行时，但存在维护隐患）和 `is_available()` 契约缺失（P1），然后处理 `adjust` 参数校验问题（可能导致静默数据错误）。