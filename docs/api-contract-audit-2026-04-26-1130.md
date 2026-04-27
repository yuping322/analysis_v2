# API 契约与类型安全审计报告

**日期：** 2026-04-26 11:30
**分支：** `api-contract-audit-2026-04-26-1130`
**审计方向：**
1. 数据源契约 — AbstractDataSource 与实现类的接口一致性
2. 因子注册与返回类型契约 — FactorBase.compute() 的类型注解与返回值一致性
3. 缓存接口契约 — FactorStore 与 FactorCacheManager 的接口一致性

---

## 1. 数据源契约审计

### 1.1 P0 — `fetcher.py` 调用了 AbstractDataSource 未声明的方法

**涉及文件：**
- `analysis_v2/data/abstract_data_source.py`（接口定义）
- `analysis_v2/data/fetcher.py`（便捷封装层）
- `analysis_v2/data/akshare_adapter.py`（默认数据源实现）

`fetcher.py` 中有 2 个函数调用了 `AbstractDataSource` 上**不存在**的抽象方法：

| fetcher.py 函数 | 调用的方法 | AbstractDataSource 是否声明 | AKShareDataSource 是否实现 |
|---|---|---|---|
| `get_ah_premium()` | `ds.get_ah_premium(...)` | **否** | **否** |
| `get_limit_list()` | `ds.get_limit_list(...)` | **否** | **否** |

**影响：** 使用默认 `AKShareDataSource` 时，调用 `get_ah_premium()` 或 `get_limit_list()` 会抛出 `AttributeError`，因为 `AKShareDataSource` 没有实现这些方法。只有 `Jk2btDataAdapter` 实现了它们（且 `Jk2btDataAdapter` 缺少 `get_valuation_batch`）。

**修复建议：** 在 `AbstractDataSource` 中声明 `get_ah_premium` 和 `get_limit_list` 为抽象方法（或提供带 `NotImplementedError` 的默认实现），并在 `AKShareDataSource` 中实现。

---

### 1.2 P1 — 参数签名不一致：fetcher vs AbstractDataSource

| 方法 | fetcher.py 签名 | AbstractDataSource 签名 | 问题 |
|---|---|---|---|
| `get_market_spot` | `date: Optional[str] = None` | `date: str`（必填） | fetcher 允许传入 None 传给必填参数 |
| `get_index_components` | `date: Optional[str] = None` | `date: str`（必填） | 同上 |
| `get_industry_classification` | `symbols: Optional[List[str]] = None` | `symbols: List[str]`（必填） | fetcher 允许 None，抽象接口要求必填 |

**影响：** 调用方通过 fetcher 传入 `date=None` 时，如果底层数据源实现严格遵循抽象接口，会收到 `TypeError`。`DataLoader` 中这些方法实际能处理 `None`，但契约层面缺乏保证。

**修复建议：** 统一为 `Optional[str] = None` 并在接口文档中说明 `None` 表示使用最新可用日期。

---

### 1.3 P1 — DataLoader.get_stock_daily 忽略 adjust 参数

**文件：** `analysis_v2/daily_job/data_loader.py:188-202`

```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
    df = self._daily_by_symbol.get(symbol)  # ← 完全忽略 adjust
    ...
```

`_load_daily` 调用 `get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)` 时也未传 `adjust`，导致缓存数据固定使用前复权。

**影响：** 因子请求 `adjust="hfq"` 或 `adjust="none"` 时，静默返回前复权数据。

---

### 1.4 P1 — DataLoader.get_index_components 忽略 date 参数

**文件：** `analysis_v2/daily_job/data_loader.py:284-293`

`date` 参数在签名中但完全未使用。请求不同日期的成分股返回同一份数据。

---

### 1.5 P2 — Jk2btDataAdapter 缺少 get_valuation_batch 实现

`AbstractDataSource` 声明了 `get_valuation_batch` 抽象方法，但 `Jk2btDataAdapter` 未实现。`AKShareDataSource`、`MockAdapter`、`DataLoader` 均有实现。

---

## 2. 因子返回类型契约审计

### 2.1 P1 — FactorBase.compute() 返回类型注解与实际不符

**文件：** `analysis_v2/factors/base.py:94-99`

```python
@abstractmethod
def compute(self, symbol, end_date=None, **kwargs) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
```

但以下因子明确返回 `pd.DataFrame`（且类型注解正确声明了 `pd.DataFrame`）：

| 因子 | 返回类型注解 | 实际返回 |
|---|---|---|
| `MACDFactor.compute()` | `-> pd.DataFrame` | DataFrame (3列) |
| `KDJFactor.compute()` | `-> pd.DataFrame` | DataFrame (3列) |
| `BollFactor.compute()` | `-> pd.DataFrame` | DataFrame (3列) |

`IndicatorFactor.compute()` 的类型注解为 `-> Union[pd.Series, pd.DataFrame]`，这是正确的。但 `FactorBase.compute()` 的抽象方法声明 `-> pd.Series` 是一个不准确的契约。

**影响：** 静态类型检查（如 mypy）会将返回 DataFrame 的因子标记为类型错误。调用方如果只信任基类注解，无法预知多列因子的存在。

**修复建议：** 修改 `FactorBase.compute()` 返回类型注解为 `Union[pd.Series, pd.DataFrame]`。

---

### 2.2 P2 — 多列因子列名展开规则依赖隐含假设

**文件：** `analysis_v2/factors/base.py:193-196`

```python
df.columns = [f"{col_name}_{c}" for c in df.columns]  # {subcol}_{symbol}
```

`FactorComputer._parse_multi_column` 用 `col.rsplit("_", 1)` 反向解析。如果子列名含下划线（如 `macd_dif`），解析因使用 `rsplit(_, 1)` 而正确——但前提是**股票代码不含下划线**。部分代码使用 `000001_SZ` 格式（含下划线），存在解析歧义风险。

---

### 2.3 P2 — FactorRegistry.compute_factors_batch 对错误因子的处理

**文件：** `analysis_v2/factors/base.py:920-934`

当 `collect_errors=False`（默认）时，失败因子返回空 `pd.DataFrame()` 但不记录任何错误。调用方无法区分"因子计算结果为空"和"因子计算失败"。

---

## 3. 缓存接口契约审计

### 3.1 P3 — FactorCacheManager 与 FactorStore 接口高度重叠

`FactorCacheManager` 的所有方法都是对 `FactorStore` 的薄封装，两层之间没有新增逻辑。`FactorCacheManager` 没有定义自己的接口协议（如 `CacheProtocol`），而是直接组合 `FactorStore`。

**当前状态：** 不构成契约问题，但如果未来有第二个存储后端（如 Redis），`FactorCacheManager` 无法直接替换而不修改代码。

---

### 3.2 P3 — FactorStore.exists 与 FactorCacheManager.exists 默认参数不一致

| 类 | 方法签名 | 默认 category |
|---|---|---|
| `FactorStore` | `exists(date, category="factors")` | `"factors"` |
| `FactorCacheManager` | `exists(date, category)` | **无默认（必填）** |

`FactorCacheManager.exists(date)` 调用会失败，而 `FactorStore.exists(date)` 正常工作。

---

## 4. 类型注解问题列表

| 位置 | 问题 | 严重程度 |
|---|---|---|
| `base.py:FactorBase.compute()` | 返回类型声明 `pd.Series`，但子类可返回 `DataFrame` | P1 |
| `base.py:FactorBase._fetch_ohlcv()` | 返回 `tuple` 未指定类型参数，应为 `tuple[pd.DataFrame, int]` | P2 |
| `base.py:data_source` 属性 | 未声明返回类型，应为 `Optional[AbstractDataSource]` | P2 |
| `data_loader.py:get_stock_daily()` | 参数缺少类型注解（`symbol`, `start_date`, `end_date`, `count`, `adjust`） | P2 |
| `data_loader.py:get_valuation()` | 参数缺少类型注解 | P2 |
| `data_loader.py:get_financial()` | 参数缺少类型注解 | P2 |
| `data_loader.py` 多个 `get_*` 方法 | 几乎所有 `get_*` 方法都缺少参数类型注解 | P2 |
| `utils.py:normalize_date()` | 返回类型 `Optional[pd.Timestamp]`，但未处理 `pd.Timestamp` 输入 | P3 |
| `utils.py:safe_divide()` | 第三个分支是死代码（永远不会执行） | P3 |
| `factory.py:IndicatorFactor.compute()` | 返回类型 `Union[pd.Series, pd.DataFrame]`，正确 | OK |

---

## 5. 错误类型一致性审计

### 5.1 P2 — 错误类型不统一

| 场景 | 当前异常类型 | 建议 |
|---|---|---|
| 数据源未初始化 | `RuntimeError` | 统一为 `DataSourceNotInitialized` |
| 因子计算失败（strict） | `FactorComputeError`（正确） | 保持 |
| 因子计算失败（tolerant） | 静默记录日志，返回空值 | 保持 |
| 无效日期字符串 | `ValueError`（pandas 内部格式） | 封装为带上下文信息的 `ValueError` |
| 未知因子名称 | `ValueError`（`compute_factor`）/ `None`（`get`） | 保持一致 |

### 5.2 P2 — normalize_date 错误信息不友好

传入 `"not-a-date"` 时，`pd.Timestamp("not-a-date")` 抛出的错误信息不包含参数名或调用方上下文。建议包装为：

```python
def normalize_date(date, param_name="date"):
    try:
        ...
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid {param_name}: {date!r}. Expected YYYY-MM-DD.") from e
```

---

## 6. 最近 10 次 commit 中的 API 变更

| Commit | 信息 | 变更范围 | 向后兼容性 |
|---|---|---|---|
| `2a61b42` | df | `data_loader.py`, `data/akshare_adapter.py` | 需详细审查 |
| `858926a` | refactor: classify API errors and tighten adjusted_profit fallback | `data/akshare_adapter.py`, `factors/financials.py` | 兼容 |
| `f591d68` | fix: correct quality factor weights and add technical factor metadata | `factors/technical.py` | 兼容（因子值会变） |
| `845fb10` | df | 大量 factor 层和 API 层变更 | 需详细审查 |
| `62c71eb` | df | `data/abstract_data_source.py`, `data/fetcher.py` | 兼容 |
| `95c5b5b` | sdr | cache/config 变更 | 兼容 |
| `29b95f4` | sdr | cache/config 变更 | 兼容 |
| `b3ad0f6` | sdr | `data/mock_adapter.py` 大幅变更 | 兼容 |

未发现明显的破坏性 API 变更（P0）。主要的兼容性问题来自历史遗留的契约不一致（第 1、2 节），而非最近变更。

---

## 7. 修复优先级和建议

| 优先级 | 问题 | 影响 | 修复方向 |
|---|---|---|---|
| **P0** | fetcher 调用了 AbstractDataSource 未声明的 `get_ah_premium`/`get_limit_list` | AKShareDataSource 下调用直接崩溃 | 在 `AbstractDataSource` 中补全声明 |
| **P1** | `get_market_spot`/`get_index_components` date 参数 Optional 不一致 | None 传入时可能 TypeError | 统一为 `Optional[str] = None` |
| **P1** | `DataLoader.get_stock_daily` 忽略 `adjust` | 后复权/不复权请求静默返回前复权 | 加 warning 或抛 ValueError |
| **P1** | `DataLoader.get_index_components` 忽略 `date` | 不同日期返回相同成分股 | 日期过滤或文档说明 |
| **P1** | `FactorBase.compute()` 返回类型注解 `pd.Series` | 静态类型检查误报 | 改为 `Union[pd.Series, pd.DataFrame]` |
| **P2** | `Jk2btDataAdapter` 缺少 `get_valuation_batch` | 使用该数据源时批量估值失败 | 补充实现 |
| **P2** | `normalize_date` 错误信息不友好 | 调试困难 | 包装错误信息 |
| **P2** | `safe_divide` 死代码分支 | 维护负担 | 简化 |
| **P2** | `DataLoader` 大量方法缺少类型注解 | IDE 提示不完整 | 补全类型注解 |
| **P3** | `FactorCacheManager.exists` 无默认参数 | 调用方需显式传 category | 添加默认值 |
| **P3** | `DataSourceContext` 单例与类方法设计冗余 | 代码可读性 | 移除 `__new__` |

---

## 8. 测试用例

已编写 `tests/test_api_contract.py`，包含以下测试组：

1. **TestAbstractDataSourceContract** — 验证所有具体数据源（AKShareDataSource, MockAdapter, DataLoader）实现了 AbstractDataSource 的全部抽象方法，以及 fetcher 调用的方法均存在于抽象接口。
2. **TestParameterSignatureConsistency** — 验证 fetcher.py 与 AbstractDataSource 的参数签名一致。
3. **TestFactorReturnTypeConsistency** — 验证 compute() 返回类型注解的准确性和 compute_batch 对混合返回类型的处理。
4. **TestErrorTypeConsistency** — 验证无效输入时的错误类型一致性（RuntimeError, ValueError, FactorComputeError）。
