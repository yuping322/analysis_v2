# API 契约与类型安全审计报告

**审计日期**: 2026-04-28 16:00
**审计人**: Automated Agent
**版本**: analysis_v2 2.0.0

---

## 1. 审计方向和范围

本次审计选择了以下三个方向：

| 审计方向 | 优先级 | 范围 |
|---------|--------|------|
| 数据源契约 | P1 | AbstractDataSource 接口 vs AKShareDataSource/EastMoneyDataSource 实现 |
| 因子注册契约 | P1 | FactorRegistry 线程安全、别名解析、冲突检测 |
| 返回类型一致性 | P2 | 因子 compute 方法返回值 vs 类型注解 |

---

## 2. 发现的契约问题

### 2.1 [P2] FactorBase.compute 返回类型注解不完整

**文件**: `analysis_v2/factors/base.py` (第 95-119 行)

**问题描述**:
`FactorBase.compute` 的返回类型注解声明为 `-> pd.Series`，但实际实现中 `compute_batch` 方法（第 152 行）明确处理了 `pd.DataFrame` 返回值的情况，且 `IndicatorFactor.compute`（factory.py 第 79-112 行）返回类型为 `Union[pd.Series, pd.DataFrame]`。

**具体代码对比**:
```python
# FactorBase.compute 声明
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    ...

# IndicatorFactor.compute 实际实现
def compute(self, symbol: str, end_date: Optional[str] = None, count: Optional[int] = None, **kwargs) -> Union[pd.Series, pd.DataFrame]:
    ...
```

**影响**: 静态类型检查工具（如 mypy）会将 `IndicatorFactor.compute` 的返回值误判为类型不匹配。调用方如果只期望 `pd.Series` 可能会在遇到 `DataFrame` 时发生运行时错误。

**修复建议**: 将 `FactorBase.compute` 的返回类型改为 `Union[pd.Series, pd.DataFrame]`，或在文档中明确说明多列因子（如 MACD、KDJ、BOLL、ADX）的 `compute` 方法可以返回 `DataFrame`。

---

### 2.2 [P2] AKShareDataSource 定义了 `is_available()` 方法但不在 AbstractDataSource 接口中

**文件**: `analysis_v2/data/akshare_adapter.py` (第 88-90 行)

**问题描述**:
`AKShareDataSource` 定义了 `is_available()` 和 `_require_available()` 方法用于检查数据源可用性，但 `AbstractDataSource` 接口中未定义这些方法。这意味着如果调用方切换到其他数据源（如 EastMoneyDataSource），这些方法将不可用。

**当前行为**:
```python
# AKShareDataSource
def is_available(self) -> bool:
    return self._available

def _require_available(self):
    if not self._available:
        raise RuntimeError("akshare is not available, please install it: pip install akshare")
```

**影响**: 如果代码依赖 `is_available()` 进行数据源可用性检查，切换数据源时将产生 `AttributeError`。

**修复建议**: 在 `AbstractDataSource` 中添加可选的 `is_available() -> bool` 方法（带默认实现返回 `True`），各实现类按需覆盖。

---

### 2.3 [P3] AKShareDataSource.get_ah_premium 缺少 `premium_rate` 列

**文件**: `analysis_v2/data/akshare_adapter.py` (第 1461-1502 行)

**问题描述**:
`AbstractDataSource.get_ah_premium` 的文档声明返回列应包括 `premium_rate: 溢价率`，但 `AKShareDataSource.get_ah_premium` 实现中没有计算或包含此字段。

**接口声明** (abstract_data_source.py 第 618-625 行):
```
Returns:
    DataFrame, columns include:
    - a_price: A股价格
    - h_price: H股价格
    - exchange_rate: 汇率
    - premium_rate: 溢价率
```

**实际实现** 中只有列映射，没有计算 `premium_rate`。

**修复建议**: 在返回前计算 `premium_rate = (a_price - h_price * exchange_rate) / (h_price * exchange_rate)`。

---

### 2.4 [P2] `get_stock_daily` 的 `count` 和 `start_date`/`end_date` 互斥但未校验

**文件**: `analysis_v2/data/akshare_adapter.py` (第 394-435 行)

**问题描述**:
文档声明 `count` 与 `start_date`/`end_date` 互斥，但实现中没有对同时传入 `count` 和日期范围的情况进行校验或告警。当 `count` 和日期范围同时存在时，`count` 的逻辑只截断最终结果（第 424-425 行），而日期范围过滤仍会先执行，可能导致结果与预期不符。

**修复建议**: 添加参数校验：
```python
if count is not None and (start_date is not None or end_date is not None):
    raise ValueError("count 与 start_date/end_date 互斥，不能同时指定")
```

---

### 2.5 [P3] DataSourceContext._lazy_init 硬编码了数据源类型

**文件**: `analysis_v2/data/abstract_data_source.py` (第 1128-1167 行)

**问题描述**:
`DataSourceContext._lazy_init` 内部硬编码了所有数据源类型的条件分支。每次添加新数据源都需要修改这个方法，违反了开闭原则（OCP）。

**影响**: 新增数据源需要修改核心框架代码，增加了引入 bug 的风险。

**修复建议**: 使用注册表模式，允许在 `data/__init__.py` 初始化时注册数据源工厂函数。

---

### 2.6 [P3] FactorRegistry.get 存在别名解析不一致

**文件**: `analysis_v2/factors/base.py` (第 854-866 行)

**问题描述**:
```python
@classmethod
def get(cls, name: str) -> Optional[FactorBase]:
    name_lower = name.lower()
    name = cls._aliases.get(name_lower, name_lower)  # 先转为小写查别名
    return cls._factors.get(name)  # 用结果查 factors
```

问题在于 `_aliases` 存储的是小写别名到大写因子名的映射，但 `_factors` 字典的 key 可能是大小写混合的。如果因子名本身是小写的，且有一个大写的别名，那么通过原始大写名查询时可能找不到。

**影响**: 因子名大小写不统一时可能导致 `get()` 返回 `None`。

**修复建议**: 在 `_factors.get(name)` 时也尝试大小写不敏感查找。

---

### 2.7 [P3] TUSHARE_TOKEN 在 config.py 中重复定义

**文件**: `analysis_v2/core/config.py` (第 111 行和第 195 行)

**问题描述**:
`TUSHARE_TOKEN` 在第 111 行和第 195 行各定义了一次。虽然 Python 以后定义覆盖前定义，但这是冗余代码，且 `__all__` 中只列出了一次。

**影响**: 代码维护混淆。

**修复建议**: 删除第 111 行的定义，只保留第 195 行（带环境变量的）。

---

### 2.8 [P2] `ExpressionFactor._expression_funcs` 是类变量，全局共享

**文件**: `analysis_v2/factors/base.py` (第 254 行)

**问题描述**:
```python
class ExpressionFactor(FactorBase):
    _expression_funcs: Dict[str, Callable] = {}
```

`_expression_funcs` 作为类变量在所有 `ExpressionFactor` 实例间共享。如果不同模块注册了同名表达式函数，会发生覆盖且没有告警。

**影响**: 模块间的表达式函数名冲突难以排查。

**修复建议**: 在 `ExpressionFactor.register_func` 中添加重复名检测告警。

---

## 3. 类型注解问题列表

| 文件 | 行号 | 问题 | 严重程度 |
|------|------|------|----------|
| `factors/base.py` | 95-119 | `FactorBase.compute` 返回类型声明 `pd.Series`，实际可返回 `Union[pd.Series, pd.DataFrame]` | P2 |
| `factors/factory.py` | 79-85 | `IndicatorFactor.compute` 返回 `Union[pd.Series, pd.DataFrame]`，与基类不协变 | P2 |
| `data/fetcher.py` | 30-36 | `get_stock_daily` 返回类型为 `pd.DataFrame`，但实际调用可能返回空 DataFrame（契约符合） | 无 |
| `data/abstract_data_source.py` | 567-582 | `get_trading_calendar` 返回 `pd.DatetimeIndex`，契约清晰 | 无 |
| `data/akshare_adapter.py` | 1381-1414 | `get_trading_calendar` 实现与接口一致 | 无 |
| `data/abstract_data_source.py` | 585-602 | `get_stock_info` 返回 `Dict`，未指定具体键类型 | P3 |
| `factors/base.py` | 254 | `_expression_funcs` 类变量无类型注解初始化值 | P3 |
| `data/akshare_adapter.py` | 88-90 | `is_available()` 不在接口中 | P2 |

---

## 4. 最近 API 兼容性分析

通过代码审查，以下变更值得关注：

### 4.1 `FactorRegistry.register` 统一入口（向后兼容）

`FactorRegistry.register` 现在支持四种调用方式：装饰器、实例注册、类注册、函数注册。`register_factor()` 函数被标记为 `@deprecated`，指向 `FactorRegistry.register`。

**兼容性**: 向后兼容，`register_factor()` 内部仍调用 `FactorRegistry.register`。

### 4.2 AutoDataSource 路由器

`data/router.py` 实现了 `_METHOD_PRIORITY` 配置，按方法级别指定数据源优先级。

**兼容性**: 新增功能，不影响现有调用。

### 4.3 新增多类数据源方法

AbstractDataSource 从最初的约 20 个方法扩展到了 60+ 个方法，新增了：
- 第七类：交易事件（7 个方法）
- 第八类：公司事件（7 个方法）
- 第九类：板块与概念（5 个方法）
- 第十类：基金与可转债（7 个方法）
- 第十一类：宏观扩展（12 个方法）
- 第十二类：股东深度（4 个方法）

**兼容性**: 纯新增，向后兼容。所有实现类需要更新以支持新接口。

---

## 5. 修复优先级和建议

### P0 (无)
本次审计未发现破坏性 API 变更。

### P1 (无)
本次审计未发现阻塞性契约违背。

### P2 (3 项，建议尽快修复)

1. **修复 `FactorBase.compute` 返回类型注解** - 改为 `Union[pd.Series, pd.DataFrame]`
2. **在 `AbstractDataSource` 中添加 `is_available()` 可选方法** - 统一数据源可用性检查接口
3. **添加 `count` 与 `start_date`/`end_date` 的互斥校验** - 避免参数混淆

### P3 (4 项，建议排期修复)

1. **修复 `get_ah_premium` 缺少 `premium_rate` 列** - 补充计算逻辑
2. **DataSourceContext 改用注册表模式** - 消除硬编码
3. **修复 `FactorRegistry.get` 别名解析** - 统一大小写处理
4. **删除 `TUSHARE_TOKEN` 重复定义** - 清理冗余代码
5. **ExpressionFactor._expression_funcs 添加重名检测** - 防止模块间冲突

---

## 6. 总结

整体而言，analysis_v2 的 API 契约设计较为完善：

**优点**:
- AbstractDataSource 接口定义了清晰的 60+ 个方法分类，文档详尽
- FactorRegistry 使用 `RLock` 实现了线程安全的注册操作
- 别名系统支持大小写不敏感查找，并检测冲突
- 数据获取层（fetcher）统一通过 DataSourceContext 路由，支持数据源替换
- AutoDataSource 提供了方法级别的优先级配置

**改进空间**:
- 部分方法缺少参数校验（count/date 互斥）
- 返回类型注解与实际实现存在不一致
- 新增数据源需要修改多处代码（DataSourceContext._lazy_init）
- 部分实现方法未在接口中定义（如 `is_available()`）

---

*审计报告由自动化代理生成，基于对源代码的静态分析。建议配合运行时测试验证。*
