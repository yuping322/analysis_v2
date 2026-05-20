# API 契约与类型安全审计报告

> Status: frozen

**日期**: 2026-05-18  
**审计员**: 自动任务 (api-contract-audit)  
**范围**: data/ 层接口、factors/ 层因子注册与返回类型、模块间 API 契约  

---

## 审计方向

1. **数据源契约** — AbstractDataSource 的所有 Mixin 和实现类的方法签名一致性
2. **因子注册契约** — FactorRegistry 的注册/查找线程安全性与一致性
3. **返回类型一致性** — 因子 compute 方法返回类型与声明的一致性

---

## 发现摘要

| 等级 | 数量 | 说明 |
|------|------|------|
| P0 | 1 | 破坏性接口变更 / 签名冲突 |
| P1 | 3 | 接口不一致 / 抽象方法缺失 / 实现覆盖行为差异 |
| P2 | 3 | 类型注解不准确 / 设计建议 |

---

## P0 — 破坏性问题

### 1. `get_stock_hot_rank` 签名冲突 (AbstractDataSource vs NewsEventMixin)

**文件**: `analysis_v2/data/abstract_data_source.py`  
**位置**:  
- NewsEventMixin (line 862): `def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame:`
- AbstractDataSource (line 2258): `def get_stock_hot_rank(self) -> pd.DataFrame:`

**问题**: AbstractDataSource 继承自 NewsEventMixin (line 959-975)，但在主体中重新定义了
`get_stock_hot_rank` 并**删除了 `date` 参数**。这违反了 Liskov 替换原则：
- 调用方如果依赖 NewsEventMixin 定义的 `date` 参数，在 AbstractDataSource 实例上将无法传递
- MRO 解析时会使用 AbstractDataSource 的版本（无 `date` 参数），导致类型安全漏洞

**影响**: NewsEventMixin 的实现类如 `NewsNowDataSource` 如果接受 `date` 参数，通过
AbstractDataSource 引用调用时将丢失参数。

**建议**: 统一签名为 `def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame:`，
让 AbstractDataSource 中的重写版保留参数（可选，默认 None 向后兼容）。

---

## P1 — 接口不一致

### 2. AKShareDataSource 覆盖 `_set_datetime_index` 行为不一致

**文件**:  
- `analysis_v2/data/abstract_data_source.py` (line 2408): 基类版本使用 `pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None)`
- `analysis_v2/data/akshare_adapter.py` (line 216): AKShare 版本使用 `normalize_chinese_date(df[date_col])`（来自 `core.utils`）

**问题**: 两个实现对日期列的处理逻辑不同：
- 基类: 显式 UTC 转换 → 移除时区 → 排序
- AKShare: 「中文日期」规范化（如 "2025年1月1日" → "2025-01-01"）→ 转换 → 排序

这导致同一个 DataFrame 经过不同适配器的 `_set_datetime_index` 后得到不同的 index 类型。
虽然两者都返回 `DatetimeIndex`，但时间语义可能不同。

**影响**: 因子计算间接收到的数据时间索引可能不一致，导致 join/merge 出错。

**建议**:  
- 统一日期处理逻辑到基类，AKShare 特有的中文日期规范化在调用 `_set_datetime_index` 之前单独处理
- 或者将 `normalize_chinese_date` 逻辑合并到基类的 `_set_datetime_index` 中

### 3. StorageDataSource 缺失 19 个抽象方法

**文件**: `analysis_v2/data/storage.py`  
**类**: `StorageDataSource(AbstractDataSource)`

**缺失的抽象方法** (19个):
```
get_ah_premium          get_block_deal           get_dividend
get_dragon_tiger_summary get_equity_pledge        get_finance_indicators
get_goodwill_data        get_institution_holdings  get_institutional_research
get_limit_list           get_margin_trading        get_money_flow
get_name_history         get_north_money_holdings  get_performance_express
get_performance_forecast get_repurchase_data       get_restricted_release
get_shareholder_changes
```

**问题**: 这些方法全部继承自 AbstractDataSource 中的 `raise NotImplementedError` 实现。
当调用方使用 StorageDataSource 实例调用这些方法时，会得到无上下文的
`NotImplementedError`，而非有意义的错误信息。

**影响**: Runtime 错误，缺乏可发现性 — 调用方无法在编译期或 IDE 中得知哪些方法不可用。

**建议**:  
- 明确声明 StorageDataSource 支持的数据类别边界（目前它主要覆盖 `get_stock_daily`, 
  `get_index_daily`, `get_market_spot`, `get_trading_calendar` 等从 Parquet 读取的方法）
- 考虑为 StorageDataSource 添加 `_supported_methods` 属性，在基类 `__getattr__` 中拦截
  不支持的调用并提供有意义的错误消息

### 4. AutoDataSource 绕过 ABC 抽象方法检查

**文件**: `analysis_v2/data/router.py` (line 1311-1312)  
```python
if hasattr(AutoDataSource, "__abstractmethods__"):
    AutoDataSource.__abstractmethods__ = frozenset(
        m for m in AutoDataSource.__abstractmethods__ if m not in _ROUTER_CATEGORY
    )
```

**问题**: 通过动态修改 `__abstractmethods__` 来绕过 Python ABC 的实例化检查。虽然
`_ROUTER_CATEGORY` 字典覆盖了 86 个方法，但这种做法绕过了类型系统的安全保证。
如果 `_ROUTER_CATEGORY` 漏掉了某个新添加的抽象方法，AutoDataSource 仍然可以
实例化并静默失败。

**当前状态**: 经过验证，`_ROUTER_CATEGORY` 覆盖了所有 67 个抽象方法（以及部分非抽象
可选方法），当前没有遗漏。但缺乏自动化验证。

**建议**:  
- 添加 CI 检查（pytest 用例）：验证 `_ROUTER_CATEGORY` 覆盖了 AbstractDataSource 
  的全部抽象方法
- 或者改用元类在模块加载时自动验证

---

## P2 — 类型注解与设计建议

### 5. `compute_factor` 返回类型与实际不符

**文件**: `analysis_v2/factors/base.py` (line 865)  
```python
def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series:
```

**问题**: 声明返回 `pd.Series`，但 `FactorBase.compute` 的抽象签名返回
`pd.Series | pd.DataFrame`。对于返回多列 DataFrame 的因子（如 MACD、KDJ、BOLL），
实际返回值是 DataFrame，类型注解不准确。

**影响**: mypy/pyright 类型检查可能误报，IDE 补全不准确。

**建议**: 修改为 `-> pd.Series | pd.DataFrame`。

### 6. FactorRegistry `compute_batch` 返回类型

**文件**: `analysis_v2/factors/base.py` (line 685)  
```python
def compute_batch(cls, name, ...) -> pd.DataFrame:
```

**问题**: 对于返回多列 DataFrame 的因子，FactorRegistry.compute_batch 内部有展开逻辑
（将 DataFrame 列展开为 `{col_name}_{c}`），但展开后的列名约定未在任何文档中说明。
调用方需要知道展开规则才能正确使用结果。

**建议**: 在方法 docstring 中说明多列因子的展开规则。

### 7. `compute_factor` 对异常的静默处理

**文件**: `analysis_v2/factors/base.py` (line 920-927)  
在 `compute_factors` 函数中，单个因子计算失败被静默捕获并替换为空 Series。
与 `FactorBase.compute_batch` 的 `error_policy` 机制不一致 — 后者提供
`strict`/`tolerant` 两种策略。

**建议**: 为 `compute_factors` 也添加 `error_policy` 参数。

---

## 线程安全审计

### FactorRegistry — 通过 ✅

- 所有 `__factors` 和 `__aliases` 的读写都在 `threading.RLock` 保护下
- 别名冲突检测有日志记录
- 自我引用检测正确（`alias_lower == canonical` 时跳过）

### DataSourceContext — 通过 ✅

- 使用 `threading.Lock` 保护全局默认值
- 线程本地存储通过 `threading.local()` 隔离
- 子线程首次访问时继承主线程的全局默认值，逻辑正确

### ExpressionFactor._expression_funcs — 通过 ✅

- 使用 `threading.Lock` 保护函数注册表
- 默认函数在模块加载时注册，无竞态条件

---

## 修复优先级

| 优先级 | 问题 | 预计工作量 | 建议时间 |
|--------|------|-----------|---------|
| P0 | `get_stock_hot_rank` 签名冲突 | 5分钟 | 立即 |
| P1 | `_set_datetime_index` 行为不一致 | 1小时 | 本周 |
| P1 | StorageDataSource 缺失方法 | 2小时 | 本周 |
| P1 | AutoDataSource `__abstractmethods__` 验证 | 30分钟 | 本周 |
| P2 | `compute_factor` 返回类型 | 5分钟 | 下个迭代 |
| P2 | 多列因子展开文档 | 15分钟 | 下个迭代 |
| P2 | `compute_factors` error_policy | 30分钟 | 下个迭代 |

---

## 附录: 已检查的适配器方法覆盖率

| 适配器 | 公开方法数 | 继承方式 | 状态 |
|--------|-----------|---------|------|
| AKShareDataSource | 95 | 直接实现 + `__getattr__` 动态委托 | 覆盖全部抽象方法 |
| StorageDataSource | 60 | 直接实现，19个抽象方法未覆盖 | ⚠️ 有缺口 |
| MockDataSource | 80 | 直接实现 | 覆盖全部抽象方法 |
| AutoDataSource | 24 (动态生成) | `_ROUTER_CATEGORY` 驱动的 `__getattr__` | 覆盖全部86个方法 |

---

## 清理步骤

无需清理（使用只读源码分析，未创建 git worktree，未修改任何源文件）。
