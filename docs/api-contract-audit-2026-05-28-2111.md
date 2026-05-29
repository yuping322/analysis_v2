# API 契约与类型安全审计报告

**审计日期**: 2026-05-28 21:11  
**审计范围**: analysis_v2/data/、analysis_v2/factors/ 层接口  
**审计方向**: 数据源契约、因子注册契约、类型注解一致性

---

## 1. 审计范围概览

本次审计覆盖以下模块：

| 模块 | 文件数 | 主要接口 |
|------|--------|----------|
| data/ | 30+ | AbstractDataSource, Mixin 类 |
| factors/ | 50+ | FactorBase, FactorRegistry |

AbstractDataSource 继承 13 个 Mixin 类，定义 134 个抽象方法。

---

## 2. 发现的契约违背

### P1 - 关键问题

#### 2.1 BaoStock 缺失核心方法实现

**严重程度**: P1  
**问题**: BaoStockDataSource 实现了 `get_financial()` 方法但对 `balance` 和 `cashflow` 表抛出 `NotImplementedError`，而非在方法签名上标记为可选。

**现状**:
```python
# baostock_adapter.py
def get_financial(self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly") -> pd.DataFrame:
    if table == "balance":
        raise NotImplementedError("BaoStock does not support balance sheet")
    # ...
```

**问题**: 调用方无法通过方法签名判断是否支持，只能运行时捕获异常。

**建议**:
1. 将不支持的 table 类型移到类级别的 `__init__` 中检查，抛出更友好的 `ValueError`
2. 或创建 `BaoStockFinancialMixin` 限制支持的 table 类型

#### 2.2 返回类型注解不完整

**严重程度**: P1  
**问题**: 部分 Mixin 方法缺少返回类型注解。

**示例**:
- `get_revenue_composition()`: 返回类型未标注
- `get_audit_opinion()`: 返回类型未标注  
- `get_disclosure_date()`: 返回类型未标注

**建议**: 为所有公开方法添加完整的类型注解。

### P2 - 中等问题

#### 2.3 因子 compute() 返回类型不一致

**严重程度**: P2  
**问题**: AbstractDataSource 定义 `compute()` 返回 `pd.Series | pd.DataFrame`，但实现类中存在仅返回 `pd.Series` 的情况。

**示例**:
```python
# technical.py
def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
    # 只返回 Series
    return ma(df["close"], 5)
```

**问题**: 类型注解声明联合类型，但实际只返回一种类型，可能导致调用方误解。

**建议**: 
1. 如果因子确定只返回 Series，类型注解改为 `-> pd.Series`
2. 如果因子确实可能返回 DataFrame，在文档中说明场景

#### 2.4 FactorRegistry 线程安全验证

**严重程度**: P2（已部分解决）  
**现状**: FactorRegistry 使用 `threading.RLock()` 保护注册操作，但存在潜在问题：

```python
# base.py
@classmethod
def get(cls, name: str) -> FactorBase:
    name_lower = name.lower()
    while True:
        with cls._lock:
            canonical = cls.__aliases.get(name_lower, name_lower)
            factor = cls.__factors.get(canonical)
        if factor is not None:
            return factor
        if cls._lazy_loader is not None and cls._lazy_loader(name_lower):
            continue
        break
```

**问题**: `get()` 方法中锁被释放后、`_lazy_loader()` 调用期间存在竞态条件窗口。

**建议**: 在惰性加载期间保持锁或使用其他同步机制。

### P3 - 轻微问题

#### 2.5 文档字符串不一致

**严重程度**: P3  
**问题**: 部分方法有 docstring，部分没有，格式不统一。

**示例**:
```python
# 有些方法有完整文档：
def get_financial(self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly") -> pd.DataFrame:
    """获取财务报表数据...
    
    Args:
        symbol: 股票代码
        ...
    """
    
# 有些方法没有：
def get_adj_factor(self, symbol: str, ...) -> pd.DataFrame:
    raise NotImplementedError
```

**建议**: 建立 docstring 模板，保持风格一致。

#### 2.6 参数命名不一致

**严重程度**: P3  
**问题**: 不同适配器对同一概念使用不同参数名。

| 概念 | Tushare | BaoStock | AkShare |
|------|---------|----------|---------|
| 股票代码 | `ts_code` | `code` | `symbol` |
| 复权类型 | `adjust` | `adjust_type` | `adjust` |

**建议**: 在 AbstractDataSource 中统一定义参数名常量。

---

## 3. 类型注解问题汇总

| 文件 | 问题 | 严重程度 |
|------|------|----------|
| abstract_data_source.py | 多个 Mixin 方法缺少返回类型 | P1 |
| baostock_adapter.py | 运行时检查 vs 签名限制 | P2 |
| factors/technical.py | 返回类型与注解不符 | P2 |
| factors/momentum.py | 同上 | P2 |
| factors/base.py | FactorRegistry.get() 竞态条件 | P2 |

---

## 4. 最近提交中的 API 变更

以下文件在最近 10 次提交中发生了较大变化：

| 文件 | 变更类型 | 影响 |
|------|----------|------|
| factor_batch/batch_engine.py | 重构 | 新 API |
| factors/base.py | 扩展 | 向后兼容 |
| data/storage.py | 修改 | 需验证 |
| factors/qlib_alpha.py | 删除+新增 | 破坏性变更 |

---

## 5. 修复优先级与建议

### 立即修复 (P0)

无 P0 级问题。

### 尽快修复 (P1)

1. **补充类型注解**: 为所有 Mixin 方法添加完整类型注解
2. **BaoStock 改进**: 改进 `get_financial()` 的不支持表类型处理

### 计划修复 (P2)

1. **因子返回类型**: 统一 `compute()` 返回类型注解
2. **FactorRegistry**: 修复惰性加载竞态条件

### 持续改进 (P3)

1. 统一 docstring 格式
2. 统一参数命名规范

---

## 6. 结论

当前 API 契约整体良好：
- AbstractDataSource 接口设计清晰，Mixin 模式灵活
- FactorRegistry 线程安全机制基本完善
- 主要问题集中在类型注解不完整和边缘情况处理

建议优先补充类型注解，然后改进 BaoStock 的错误处理方式。

---

## 7. 附录：测试用例

测试文件: `tests/test_api_contracts.py`

```bash
# 运行契约测试
pytest tests/test_api_contracts.py -v
```
