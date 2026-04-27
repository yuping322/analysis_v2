# API 契约与类型安全审计报告

**日期**: 2026-04-28 16:50
**审计人**: Scheduled Task (automated)
**版本**: 第三轮审计
**范围**: data/ 层 (AbstractDataSource, 实现适配器, AutoDataSource 路由器, fetcher 便捷层), factors/ 层 (FactorBase, FactorRegistry)

## 审计方向

本次审计选择了以下 3 个方向：

1. **数据源契约**：AbstractDataSource 方法签名与各实现类是否一致，AutoDataSource 路由是否完整
2. **返回类型一致性**：因子 compute() 返回类型注解与实际行为，fetcher 与抽象接口参数对齐
3. **错误类型一致性**：异常层次结构、错误分类机制、线程安全

## 1. 数据源契约问题

### 问题 1.1: AutoDataSource 绕过路由直接返回空容器 [P0]

**位置**: `data/router.py`

AutoDataSource 中有 9 个方法完全绕过了 `_try_sources()` 路由机制，直接返回空容器，即使对应的适配器中有真实实现：

| 方法 | 行号 | 直接返回 | 有实现的适配器 |
|------|------|----------|----------------|
| `get_call_auction` | 231 | `pd.DataFrame()` | AKShare, EastMoney |
| `get_name_history` | 359 | `pd.DataFrame()` | AKShare, EastMoney |
| `get_convert_bond_hist` | 377 | `pd.DataFrame()` | AKShare |
| `get_fund_portfolio` | 380 | `pd.DataFrame()` | AKShare |
| `get_lof_list` | 383 | `pd.DataFrame()` | AKShare |
| `get_social_financing` | 410 | `pd.DataFrame()` | AKShare |
| `get_foreign_trade` | 413 | `pd.DataFrame()` | AKShare |
| `get_institution_holdings` | 428 | `pd.DataFrame()` | AKShare |
| `get_shareholder_changes` | 431 | `pd.DataFrame()` | AKShare |

**影响**: 即使用户配置了 `auto` 模式，这些方法的真实实现永远不会被调用。这是功能完全失效，不是性能问题。

**修复**: 将每个 `return pd.DataFrame()` 替换为对应的 `self._try_sources(...)` 调用，并在 `_METHOD_PRIORITY` 中添加有真实实现的源。

### 问题 1.2: EastMoneyDataSource 存在不可达死代码 [P2]

**位置**: `data/eastmoney_adapter.py`

在 `get_macro_indicator` (行 719-737)、`get_ppi_data` (行 201-234)、`get_gdp` (行 1231-1296) 和 `get_m2_supply` (行 1256-1281) 中，`return` 语句后面还有重复的代码块。这些代码永远无法执行，说明是之前的 merge/patch 操作留下了冗余代码。

```python
# get_macro_indicator — 第 719 行 return 后还有重复的 try/except 块
return df.sort_index()
except Exception as e:
    _log_api_error(...)
    return pd.DataFrame()
    if df is None or df.empty:  # ← 不可达
        return pd.DataFrame()
    ...  # 重复的逻辑
except Exception as e:  # ← 语法正确但永远无法执行
    ...
```

**影响**: 代码可读性下降，维护者可能被误导。不会造成运行时错误但增加了理解成本。

**修复**: 删除每个方法中 `return` 后面的不可达代码块。

### 问题 1.3: get_index_components 的 fetcher 参数与抽象接口不一致 [P2]

**位置**: `data/abstract_data_source.py:306` vs `data/fetcher.py:368`

AbstractDataSource 声明 `date: str` (必填)，而 fetcher 声明 `date: Optional[str] = None`。当 fetcher 传入 `None` 时，会直接传递给抽象方法。虽然各实现类（AKShare, EastMoney）在代码中使用了 `date` 参数但并未校验其不为 None。

此外，`get_industry_classification` 在 fetcher 中声明 `symbols: Optional[List[str]] = None`，但 AbstractDataSource 声明 `symbols: List[str]` (必填)。

**影响**: 传递 None 到需要非空参数的实现中可能导致 AttributeError 或静默返回错误结果。

**修复**: 在抽象接口中将 `date` 和 `symbols` 改为 `Optional`，或在 fetcher 层增加 None 校验和默认值处理。

### 问题 1.4: AutoDataSource 方法缺少类型注解 [P3]

**位置**: `data/router.py` 全部方法

AutoDataSource 的方法签名缺少类型注解，与 AbstractDataSource 的完整类型注解形成对比。例如：

```python
# AutoDataSource (router.py)
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):

# AbstractDataSource
def get_stock_daily(self, symbol: str, start_date: Optional[str] = None, ...) -> pd.DataFrame:
```

**影响**: mypy 等类型检查工具无法验证 AutoDataSource 是否符合 AbstractDataSource 的接口契约。

**修复**: 添加完整类型注解，或在 Python 3.12+ 下使用 `@typing.override` 装饰器。

## 2. 返回类型一致性问题

### 问题 2.1: FactorBase.compute 返回类型注解仍为 pd.Series [P2]

**位置**: `factors/base.py:96-101`

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
```

类型注解声明返回 `pd.Series`，但 `compute_batch` (行 152) 明确处理了 `pd.DataFrame` 返回值。多输出因子 (MACD, KDJ, BOLL, ADX) 实际返回 DataFrame。

**影响**: 类型检查器会将合法的多列因子误报为类型错误，开发者也无法通过 IDE 推断得知因子可能返回 DataFrame。

**修复**: 将返回类型改为 `Union[pd.Series, pd.DataFrame]`。

### 问题 2.2: ExpressionFactor.compute 静默截断 DataFrame 结果 [P3]

**位置**: `factors/base.py:296-297`

```python
if isinstance(result, pd.DataFrame):
    result = result.iloc[:, 0]
```

ExpressionFactor 在表达式计算结果为 DataFrame 时，静默取第一列丢弃其余列。没有日志、没有警告。

**影响**: 如果表达式产生多列结果，数据静默丢失，难以排查。

**修复**: 当 DataFrame 被截断时记录 warning 日志。

## 3. 错误类型一致性问题

### 问题 3.1: DataSourceContext 线程安全机制已改进 [已修复]

**位置**: `data/abstract_data_source.py:1075-1174`

DataSourceContext 现在使用了双重检查锁定模式 (double-checked locking) 和 `threading.Lock` 来保证 `get_data_source()` 的线程安全性。`_lazy_init` 方法也在锁保护下执行。相比历史审计报告，此问题已修复。

### 问题 3.2: 适配器错误分类机制存在但不统一 [P3]

AKShareDataSource 和 EastMoneyDataSource 都实现了 `_classify_error()` 函数，将错误分为 "retryable"、"api_error" 和 "unknown" 三类。但这种分类是适配器私有的，与 `core/interfaces/exceptions.py` 中的验证异常体系没有集成。

**影响**: 调用方无法以统一方式处理不同类型的错误（如重试策略）。

**修复**: 定义统一的 `DataSourceError` 基类，带有 `error_type` 属性，供适配器分类和接口验证共同使用。

## 发现的修复（与历史审计对比）

| 历史问题 | 状态 | 说明 |
|---------|------|------|
| AbstractDataSource 缺失 get_ah_premium/get_limit_list | **已修复** | 两个方法已在抽象接口中声明 |
| DataLoader.get_stock_daily 忽略 adjust 参数 | 未审计 | 本次未覆盖 DataLoader 层 |
| DataSourceContext 无锁保护 | **已修复** | 现已使用 threading.Lock 双重检查锁定 |
| get_market_spot fetcher/abstract 参数不一致 | **仍存在** | fetcher 允许 None 但直接传给抽象接口 |

## 修复优先级

### 立即修复 (P0)
1. **AutoDataSource 硬编码空返回**: 9 个方法替换为 `_try_sources()` 调用。这是功能完全失效问题。

### 短期修复 (P1)
2. **EastMoneyDataSource 死代码**: 清理 4 个方法中的不可达代码块。

### 中期修复 (P2)
3. **fetcher 参数对齐**: `get_index_components`、`get_industry_classification` 的 Optional 参数处理
4. **FactorBase.compute 返回类型**: 更新为 `Union[pd.Series, pd.DataFrame]`

### 长期改进 (P3)
5. **AutoDataSource 类型注解**: 添加完整类型签名
6. **ExpressionFactor DataFrame 警告**: 静默截断时记录 warning
7. **统一错误分类**: 定义 `DataSourceError` 基类

## 审计覆盖范围

本次审计覆盖的文件：
- `analysis_v2/data/abstract_data_source.py` — 完整阅读
- `analysis_v2/data/akshare_adapter.py` — 完整阅读
- `analysis_v2/data/eastmoney_adapter.py` — 完整阅读
- `analysis_v2/data/router.py` — 完整阅读
- `analysis_v2/data/fetcher.py` — 完整阅读
- `analysis_v2/data/__init__.py` — 完整阅读
- `analysis_v2/factors/base.py` — 完整阅读
- `docs/api_contract_consistency_audit.md` — 历史问题参考
- `analysis_v2/docs/api-contract-audit-2026-04-28-1630.md` — 前序轮次参考
