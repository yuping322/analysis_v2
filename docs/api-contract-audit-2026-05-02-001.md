# API 契约与类型安全审计报告

**审计日期**: 2026-05-02  
**审计范围**: data/ 模块数据源契约、factors/ 模块类型一致性、API 参数校验

---

## 1. 审计方向与范围

本次审计选择以下 3 个方向：

1. **数据源契约一致性**：验证 AbstractDataSource 实现类是否完全遵循接口契约
2. **返回类型一致性**：检查公开 API 的返回类型是否符合声明
3. **API 参数校验**：验证关键 API 是否对无效输入进行适当的参数校验

---

## 2. 发现的问题

### 2.1 数据源契约问题（高优先级）

**问题 1**: `router.py` 缺少完整类型注解

**位置**: `analysis_v2/data/router.py:469-478`

**描述**:
```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    # 缺少类型注解
```

**影响**: 
- 违反 AbstractDataSource 接口契约
- 类型检查工具（如 mypy）无法正确检查代码
- 代码可读性和可维护性下降

**建议修复**:
```python
from typing import Optional, List, Dict
import pandas as pd
from .abstract_data_source import AdjustType

def get_stock_daily(
    self, 
    symbol: str | List[str], 
    start_date: Optional[str] = None, 
    end_date: Optional[str] = None, 
    count: Optional[int] = None, 
    adjust: AdjustType = "qfq"
) -> pd.DataFrame | Dict[str, pd.DataFrame]:
    # 实现...
```

---

### 2.2 类型注解问题（中优先级）

**问题 2**: 部分适配器实现可能存在方法签名不一致

**潜在影响**: 多个数据源适配器的方法签名需要统一检查以确保完全匹配 AbstractDataSource 接口

**建议**: 为所有适配器运行自动化签名一致性检查

---

### 2.3 参数校验问题（中优先级）

**问题 3**: 公开 API 缺少输入参数验证

**描述**: 
- 数据获取 API（如 `get_stock_daily`）缺少对参数的验证
- 因子计算 API 缺少对参数范围和类型的验证

**潜在风险**:
- 无效参数可能导致数据源抛出难以理解的异常
- 可能产生无效或错误的计算结果

**建议修复**: 在关键 API 入口处添加参数验证装饰器或验证函数

---

## 3. 修复优先级

| 优先级 | 问题描述 | 影响范围 |
|--------|----------|----------|
| P0 | router.py 缺少类型注解 | 整个 data 模块 |
| P1 | 统一验证所有数据源适配器的接口一致性 | 所有适配器实现 |
| P1 | 为公开 API 添加参数校验 | 所有对外暴露的 API |

---

## 4. 建议的改进措施

### 4.1 接口契约验证

建议添加自动化测试来验证所有数据源适配器是否正确实现了 AbstractDataSource 接口。测试文件应创建于 `tests/test_api_contract.py`，核心测试思路如下：

```python
import inspect
import pkgutil
import importlib
from typing import List, Type

from analysis_v2.data.abstract_data_source import AbstractDataSource


def get_all_adapters() -> List[Type[AbstractDataSource]]:
    """加载所有数据源适配器"""
    from analysis_v2 import data
    adapters = []
    for _, module_name, _ in pkgutil.iter_modules(data.__path__):
        if module_name == 'abstract_data_source':
            continue
        try:
            module = importlib.import_module(f'analysis_v2.data.{module_name}')
            for name, obj in inspect.getmembers(module):
                if (inspect.isclass(obj) and
                    issubclass(obj, AbstractDataSource) and
                    obj != AbstractDataSource):
                    adapters.append(obj)
        except Exception:
            pass
    return adapters


def test_all_adapters_implement_required_methods():
    """验证所有适配器实现了所有抽象方法"""
    abstract_methods = [
        name for name, member in inspect.getmembers(AbstractDataSource)
        if inspect.isfunction(member) and
        getattr(member, '__isabstractmethod__', False)
    ]

    for adapter_cls in get_all_adapters():
        implemented = [name for name, _ in inspect.getmembers(adapter_cls, inspect.isfunction)]
        for method in abstract_methods:
            assert method in implemented, f"{adapter_cls.__name__} 缺少 {method}"
```

### 4.2 类型注解完善

1. **立即修复**: 为 router.py 添加完整类型注解（见第 2.1 节建议修复代码）
2. **持续改进**: 运行 mypy 进行类型检查并逐步修复所有类型错误
3. **流程集成**: 在 CI/CD 流程中集成类型检查步骤

### 4.3 参数校验框架

建议实现统一的参数校验框架。可以使用以下方式：

**方案一：使用装饰器**
```python
from functools import wraps
from typing import Any, Callable


def validate_params(validators: dict):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 进行参数验证...
            return func(*args, **kwargs)
        return wrapper
    return decorator
```

**方案二：使用 pydantic**
```python
from pydantic import BaseModel, validator


class GetStockDailyParams(BaseModel):
    symbol: str | list[str]
    start_date: str | None = None
    end_date: str | None = None
    count: int | None = None
    adjust: str = "qfq"

    @validator('adjust')
    def adjust_must_be_valid(cls, v):
        assert v in ('qfq', 'hfq', 'none'), '无效的复权类型'
        return v
```

---

## 5. 总结

本次审计发现了 3 类主要问题，其中 router.py 缺少类型注解的问题影响最广，建议优先修复。通过完善类型注解、添加自动化接口契约测试、实现统一的参数校验框架，可以显著提升代码的健壮性和可维护性。

审计报告已保存至：`docs/api-contract-audit-2026-05-02-001.md`
