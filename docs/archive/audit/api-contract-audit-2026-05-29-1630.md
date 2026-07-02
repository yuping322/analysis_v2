# API 契约与类型安全审计报告

**审计日期**: 2026-05-29  
**审计时间**: 16:30  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约一致性、因子注册契约、错误类型规范化

---

## 1. 审计方向与范围

本次审计重点检查以下方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类方法签名一致性 | P1 |
| **因子注册契约** | FactorRegistry.register() 的线程安全性和一致性 | P2 |
| **错误类型规范化** | 异常类型命名统一、日志格式一致 | P2 |
| **返回类型注解** | 方法签名返回类型与实际返回值一致性 | P3 |

---

## 2. 数据源契约检查

### 2.1 核心接口签名验证

AbstractDataSource 定义的核心方法签名：

```python
# 行情数据
def get_stock_daily(self, symbol: str | list[str], start_date: str | None = None,
                    end_date: str | None = None, count: int | None = None,
                    adjust: AdjustType = "qfq") -> pd.DataFrame | dict[str, pd.DataFrame]: ...

# 估值数据
def get_valuation(self, symbol: str | list[str], start_date: str | None = None,
                  end_date: str | None = None) -> pd.DataFrame | dict[str, pd.DataFrame]: ...

def get_index_valuation(self, index_symbol: str, start_date: str | None = None,
                         end_date: str | None = None) -> pd.DataFrame: ...

# 财务数据
def get_financial(self, symbol: str, table: FinancialTable,
                   period: ReportPeriod = "quarterly") -> pd.DataFrame: ...

def get_finance_indicators(self, symbol: str, start_date: str | None = None,
                            end_date: str | None = None) -> pd.DataFrame: ...

# 指数和日历
def get_index_components(self, index_symbol: str, date: str) -> list[str]: ...
def get_trading_calendar(index_symbol: str) -> pd.DataFrame: ...
```

### 2.2 适配器实现一致性检查

| 适配器 | get_valuation | get_index_valuation | get_financial | 状态 |
|--------|--------------|-------------------|--------------|------|
| AKShare | ✅ 签名一致 | ✅ 签名一致 | ✅ 签名一致 | ✅ |
| Tushare | ✅ 签名一致 | ✅ 签名一致 | ✅ 签名一致 | ✅ |
| BaoStock | ✅ 签名一致 | ✅ 签名一致 | ⚠️ 部分不支持 | ⚠️ |
| EastMoney | 待验证 | 待验证 | 待验证 | ? |
| JoinQuant | 待验证 | 待验证 | 待验证 | ? |

### 2.3 BaoStock 特殊处理

BaoStock 对 `balance` 和 `cashflow` 表抛出明确的 `NotImplementedError`：

```python
def get_financial(self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly",
                   max_quarters: int = 40) -> pd.DataFrame:
    if table in ("balance", "cashflow"):
        raise NotImplementedError(
            f"BaoStock does not support standard {table} statement data. "
            "Use get_finance_indicators() for ratio-based financial indicator data instead."
        )
```

**评估**: 这是合理的边缘处理，清晰的错误消息比静默失败更好。✅

---

## 3. FactorRegistry 契约检查

### 3.1 注册接口签名

```python
@classmethod
def register(cls, name: str, factor_or_cls=None,
            aliases: list[str] | None = None, **kwargs) -> FactorBase | type:
```

支持的四种注册模式：
1. 装饰器模式：`@FactorRegistry.register("name")`
2. 实例注册：`FactorRegistry.register("name", factor_instance)`
3. 类注册：`FactorRegistry.register("name", FactorClass)`
4. 函数注册：`FactorRegistry.register("name", func, inputs=["close"], params={})`

### 3.2 线程安全机制

```python
class FactorRegistry:
    __factors: dict[str, FactorBase] = {}
    __aliases: dict[str, str] = {}
    _lock = threading.RLock()
```

所有注册操作都在 `_lock` 保护下进行：
- `_register_alias_locked()` - 线程安全的别名注册
- `register()` - 使用 `with cls._lock` 保护

**评估**: 线程安全实现正确 ✅

### 3.3 别名冲突处理

```python
@classmethod
def _register_alias_locked(cls, alias_lower: str, canonical: str):
    if alias_lower == canonical:
        return  # 自我引用，跳过
    existing = cls.__aliases.get(alias_lower)
    if existing is not None and existing != canonical:
        logger.debug("Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
                     alias_lower, existing, canonical)
```

**评估**: 冲突检测存在，但使用 `debug` 级别日志，可能导致调试困难。

---

## 4. 错误类型规范化检查

### 4.1 当前异常类型

| 模块 | 异常类型 | 命名模式 | 状态 |
|------|---------|---------|------|
| factors/base.py | `FactorComputeError` | Factor* 前缀 | ✅ |
| core/lock.py | `LockTimeoutError` | *Error | ⚠️ 通用 |
| core/store/validator.py | `SchemaValidationError` | *Error | ⚠️ 通用 |
| data/_error.py | 无自定义异常 | N/A | ⚠️ |

### 4.2 错误日志格式

`_error.py` 提供了统一的日志工具：

```python
def log_api_error(action: str, e: Exception, level: str = "error") -> None:
    if "429" in msg:
        log_fn("%s failed (rate limit): %s", action, e)
    elif "timeout" in msg.lower():
        log_fn("%s failed (timeout): %s", action, e)
    else:
        log_fn("%s failed (unknown, %s): %s", action, type(e).__name__, e)
```

**评估**: 日志格式良好，支持 rate limit 和 timeout 特殊处理 ✅

### 4.3 需要改进的地方

1. **DataSourceError 缺失**: data/ 层没有统一的异常类型
2. **FactorRegistry 错误类型**: 使用 `ValueError` 而非专用异常
3. **StoreValidationError**: 命名与模块不一致，应为 `StoreValidationError`

---

## 5. 返回类型注解检查

### 5.1 AbstractDataSource 注解

```python
def get_valuation(...) -> pd.DataFrame | dict[str, pd.DataFrame]: ...
def get_index_valuation(...) -> pd.DataFrame: ...
def get_financial(...) -> pd.DataFrame: ...
def get_index_components(...) -> list[str]: ...
def get_trading_calendar(...) -> pd.DataFrame: ...
```

### 5.2 问题发现

| 方法 | 声明类型 | 实际行为 | 问题 |
|------|---------|---------|------|
| `get_index_valuation` | `pd.DataFrame` | 正确 | ✅ |
| `get_valuation` | `pd.DataFrame \| dict` | 正确 | ✅ |
| `get_financial` | `pd.DataFrame` | 正确 | ✅ |

**评估**: 主要接口的返回类型注解正确 ✅

---

## 6. 发现的问题汇总

### 6.1 P2 - 需要改进（非阻塞）

| ID | 问题 | 位置 | 建议 |
|----|------|------|------|
| E001 | 错误日志使用 `debug` 级别可能导致别名冲突难以调试 | `factors/base.py` | 改为 `warning` 级别 |
| E002 | data/ 层缺少 `DataSourceError` 基类 | `data/_error.py` | 添加统一异常 |
| E003 | FactorRegistry 使用 `ValueError` 而非专用异常 | `factors/base.py` | 添加 `FactorNotFoundError` |

### 6.2 P3 - 建议优化

| ID | 问题 | 位置 | 建议 |
|----|------|------|------|
| T001 | `compute_batch()` 缺少返回类型注解 | `factors/base.py` | 补充 `-> dict[str, pd.DataFrame] | pd.DataFrame` |
| T002 | `SchemaValidationError` 命名不一致 | `core/store/validator.py` | 考虑重命名 |

---

## 7. 契约测试建议

基于本次审计，建议编写以下契约测试：

1. **数据源签名测试**: 验证所有适配器实现核心接口方法签名一致
2. **FactorRegistry 线程安全测试**: 验证并发注册不会导致数据竞争
3. **错误类型测试**: 验证异常类型和错误消息格式一致

---

## 8. 总体评估

| 层面 | 评分 | 说明 |
|------|------|------|
| 数据源契约 | 9/10 | 主要接口签名一致，BaoStock 边缘处理良好 |
| 因子注册契约 | 9/10 | 线程安全实现正确，装饰器模式灵活 |
| 错误处理 | 7/10 | 日志格式良好，但缺少专用异常类型 |
| 类型注解 | 8/10 | 主要接口类型正确，个别方法需补充 |

**整体评分**: 8.25/10 — 契约设计良好，有少量改进空间。

---

## 9. 下次审计建议

1. 检查 EastMoney、JoinQuant 适配器的一致性
2. 验证表达式引擎（expression/）的返回类型
3. 检查 signals/ 层的错误处理一致性
4. 验证 FactorBase.compute_batch() 的返回类型注解

---

**审计完成时间**: 2026-05-29 16:30  
**审计人**: Claude Code Agent  
**下次计划**: 2026-06-05
