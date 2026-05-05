# API 契约与类型安全审计报告

**审计日期**: 2026-04-30
**审计范围**: alt_data_pipeline 模块
**审计方向**: 数据源契约、因子注册契约、缓存接口契约

---

## 1. 审计执行概述

本次审计重点检查了以下三个方向的 API 契约一致性:

1. **数据源契约**: AbstractDataSource 的实现类是否完全遵循接口
2. **因子注册契约**: FactorRegistry 注册/查找的线程安全和一致性
3. **缓存接口契约**: CacheManager/CacheStore 的接口一致性

---

## 2. 数据源契约违背 (P0 - 严重)

### 2.1 JoinQuantAdapter.get_stock_daily 签名违反 Liskov 替换原则

**文件**: `alt_data_pipeline/data/joinquant_adapter.py:223-230`

**问题描述**:
AbstractDataSource.get_stock_daily 的参数签名是:
```python
def get_stock_daily(
    self,
    symbol: str | List[str],  # ← 接受 str 或 List[str]
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
) -> pd.DataFrame | Dict[str, pd.DataFrame]
```

但 JoinQuantAdapter.get_stock_daily 的签名是:
```python
def get_stock_daily(
    self,
    symbol: str,  # ← 只接受 str，违反 Liskov 原则
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
):
```

虽然内部实现用 `isinstance(symbol, list)` 做了运行时检查，但类型注解声明比抽象接口更限制，违反了 **Liskov 替换原则**: 子类实例应该能在任何需要父类实例的地方使用。

**影响**:
- 静态类型检查工具（如 mypy）会报错
- 开发者如果只看类型注解会误以为 JoinQuantAdapter 不支持批量查询
- 调用方代码可能因为类型提示而不敢传入 List[str]

**修复方向**:
```python
# JoinQuantAdapter.get_stock_daily
def get_stock_daily(
    self,
    symbol: str | List[str],  # ← 与抽象接口一致
    ...
)
```

---

### 2.2 JoinQuantCLIAdapter.get_stock_daily 同样问题

**文件**: `alt_data_pipeline/data/joinquant_cli_adapter.py:204-211`

**问题描述**:
与 2.1 相同，JoinQuantCLIAdapter.get_stock_daily 的 symbol 参数声明为 `str` 而非 `str | List[str]`。

**影响**: 同 2.1

---

## 3. 因子注册契约 (P1 - 中等)

### 3.1 FactorRegistry 线程安全实现正确

**文件**: `alt_data_pipeline/factors/base.py:652-764`

FactorRegistry 使用 `threading.RLock()` 保护注册表操作，实现是正确的:
- `register()` 方法在写入时加锁
- `get()` 方法使用类级别的 `_aliases` 字典查询，无写操作所以不需要锁
- 别名冲突检测是原子性的

**结论**: 线程安全实现符合预期。

---

### 3.2 compute_batch 的 error_policy 默认值问题

**文件**: `alt_data_pipeline/factors/base.py:43`

```python
class FactorBase(ABC):
    # 统一错误处理策略: "strict" 严格模式(默认), "tolerant" 容错模式
    error_policy: str = "strict"
```

问题: `compute_batch` 方法中的错误处理逻辑是:
- strict 模式: 任何错误直接 raise
- tolerant 模式: 单股错误记录日志，继续计算其他股票

但默认的 "strict" 模式会导致批量计算时一旦有任何一个股票出错，整个批量计算就会中断。这可能不是调用方的期望行为。

**建议**: 考虑将 `tolerant` 作为默认行为，或者在 `compute_batch` 的文档中明确说明 strict 模式的预期行为。

---

## 4. 缓存接口契约 (P1 - 中等)

### 4.1 FactorCacheManager 与 FactorStore 接口对齐

**文件**: `alt_data_pipeline/core/cache/manager.py` 和 `alt_data_pipeline/core/cache/store.py`

检查结果:
- FactorCacheManager 正确代理了 FactorStore 的所有公共方法
- 返回类型一致

**结论**: 接口对齐正确。

---

### 4.2 SQL 注入风险 - _escape_sql_str 使用场景

**文件**: `alt_data_pipeline/core/cache/store.py:30-32`

```python
def _escape_sql_str(s: str) -> str:
    """Escape single quotes in a string for safe SQL interpolation."""
    return str(s).replace("'", "''")
```

此函数只转义单引号，没有处理其他 SQL 特殊字符。检查调用场景:
- `merge()` 方法: 文件路径通过此函数转义后拼入 SQL
- `read()` 和 `read_range()` 方法: 列名和路径使用类似转义

潜在问题: 如果文件路径包含反斜杠或其他特殊字符，可能会导致 SQL 注入或查询失败。

**建议**: 考虑使用参数化查询或更全面的转义策略。

---

## 5. 历史审计问题跟踪

根据 `docs/api_contract_consistency_audit.md` (历史审计报告)，以下问题需要跟踪:

| # | 问题 | 严重程度 | 状态 |
|---|------|---------|------|
| 1 | AbstractDataSource 缺失 get_ah_premium/get_limit_list | P0 | **已修复** - 两个方法已在抽象接口中声明 |
| 2 | DataLoader.get_stock_daily 忽略 adjust 参数 | P0 | **未修复** - 需确认 daily_job 目录是否有此问题 |
| 3 | FactorBase 三种数据获取路径混用 | P1 | **部分改善** - refactor_fetch_ohlcv.md 有记录 |
| 4 | "未实现"方法返回空容器而非抛异常 | P1 | **未修复** - 建议统一 NotImplementedError |
| 5 | compute() 返回类型注解与实际不一致 | P1 | **未修复** - 注解为 pd.Series，实际可能返回 DataFrame |
| 6 | 日期参数名在不同层混用 date/end_date | P1 | **部分改善** - AbstractDataSource 已统一 |
| 7 | DataLoader.get_index_components 忽略 date | P1 | **未修复** - 见 daily_job 目录 |
| 8 | DataSourceContext 单例与类方法不匹配 | P2 | **未修复** - __new__ 实现多余 |
| 9 | 多列因子列名展开规则不透明 | P2 | **未修复** - 需文档化 |
| 10 | normalize_date 错误信息不友好 | P2 | **未修复** |
| 11 | safe_divide 死代码分支 | P3 | **未修复** - 第三个分支永远不会执行 |

---

## 6. 修复优先级建议

### P0 (立即修复):
1. **JoinQuantAdapter.get_stock_daily 签名** - Liskov 原则违背
2. **JoinQuantCLIAdapter.get_stock_daily 签名** - 同上

### P1 (近期修复):
3. FactorBase.compute 返回类型注解修正为 `Union[pd.Series, pd.DataFrame]`
4. 数据获取路径统一 - 废弃三种路径并存的状态
5. "未实现"方法统一抛出 NotImplementedError 而非返回空容器

### P2 (规划中):
6. DataSourceContext 单例简化
7. 多列因子列名规则文档化
8. normalize_date 错误信息改进

---

## 7. 契约测试

已创建以下契约测试文件:

- `tests/contract/test_datasource_signature_contract.py` - 验证数据源适配器方法签名与抽象接口一致

测试用例包括:
- JoinQuantAdapter.get_stock_daily 签名检查 (预期 FAIL 直到修复)
- JoinQuantCLIAdapter.get_stock_daily 签名检查 (预期 FAIL 直到修复)
- 各主流适配器 (AKShare, EastMoney, Tushare, Lixinger, Baostock, EFinance, BigQuant) 签名检查

---

## 8. 附录: 审计中检查的文件

### 数据源接口
- `alt_data_pipeline/data/abstract_data_source.py` - 抽象接口定义
- `alt_data_pipeline/data/router.py` - 多源路由器
- `alt_data_pipeline/data/joinquant_adapter.py` - JoinQuant 适配器
- `alt_data_pipeline/data/joinquant_cli_adapter.py` - JoinQuant CLI 适配器
- `alt_data_pipeline/data/akshare_adapter.py` - AKShare 适配器
- `alt_data_pipeline/data/eastmoney_adapter.py` - EastMoney 适配器
- `alt_data_pipeline/data/tushare_adapter.py` - Tushare 适配器
- `alt_data_pipeline/data/lixinger_adapter.py` - Lixinger 适配器
- `alt_data_pipeline/data/baostock_adapter.py` - Baostock 适配器
- `alt_data_pipeline/data/efinance_adapter.py` - EFinance 适配器
- `alt_data_pipeline/data/bigquant_data_adapter.py` - BigQuant 适配器

### 因子注册
- `alt_data_pipeline/factors/base.py` - FactorBase 和 FactorRegistry

### 缓存接口
- `alt_data_pipeline/core/cache/store.py` - FactorStore
- `alt_data_pipeline/core/cache/manager.py` - FactorCacheManager

### 类型定义
- `alt_data_pipeline/core/types.py` - TypedDict 定义
- `alt_data_pipeline/core/interfaces/_shared.py` - 共享异常和验证原语
- `alt_data_pipeline/core/interfaces/_quality.py` - 数据质量检查