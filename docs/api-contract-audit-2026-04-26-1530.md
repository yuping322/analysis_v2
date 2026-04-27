# API 契约与类型安全审计报告

**日期**: 2026-04-26 15:30
**分支**: `api-contract-audit-2026-04-26-1530`
**审计范围**: data/ 层、factors/ 层、core/cache 层

---

## 审计方向

本次审计选择了以下三个方向：

1. **数据源契约**: AbstractDataSource 接口与各实现类（DataLoader、Jk2btDataAdapter、AKShareDataSource）的方法签名一致性
2. **因子返回类型一致性**: 因子 compute() 方法的返回类型注解与实际返回值是否匹配
3. **缓存接口契约**: FactorCacheManager 与 FactorStore 的接口对齐和参数一致性

---

## 发现的契约违背

### P0 — `AbstractDataSource` 缺失 `get_ah_premium` 和 `get_limit_list` 抽象方法

**文件**: `analysis_v2/data/abstract_data_source.py`、`analysis_v2/data/fetcher.py`、`analysis_v2/data/jk2bt_data_adapter.py`

`fetcher.py` 中有两个函数调用了 `AbstractDataSource` 上**不存在**的方法：

```python
# fetcher.py:605-621
def get_ah_premium(symbol, start_date, end_date):
    return ds.get_ah_premium(symbol, start, end)   # AbstractDataSource 没有此方法

# fetcher.py:646-662
def get_limit_list(symbol, start_date, end_date):
    return ds.get_limit_list(symbol, start, end)   # AbstractDataSource 没有此方法
```

`Jk2btDataAdapter` 实现了这两个方法，但 `AbstractDataSource` 没有声明它们。这意味着：

- 任何新的数据源实现者不会知道需要实现这两个方法
- 如果切换到不实现这两个方法的数据源，运行时才会发现错误
- `DataLoader` 没有实现这两个方法，调用时会抛出 `AttributeError`

**历史问题追踪**: 此问题在 `docs/api_contract_consistency_audit.md` 中已被标记为"高"优先级，但至今未修复。

**修复建议**: 在 `AbstractDataSource` 中补充这两个抽象方法的声明。

---

### P0 — `fetcher.get_market_spot()` 与 `AbstractDataSource.get_market_spot()` 的 date 参数契约不一致

**文件**: `analysis_v2/data/abstract_data_source.py:368`、`analysis_v2/data/fetcher.py:494`

```python
# AbstractDataSource — date 必填
@abstractmethod
def get_market_spot(self, date: str) -> pd.DataFrame:

# fetcher.py — date 可选
def get_market_spot(date: Optional[str] = None) -> pd.DataFrame:
    return ds.get_market_spot(date)  # date=None 直接传入抽象方法
```

当 `date=None` 时传入 `AbstractDataSource` 的实现，在 DataLoader 中虽然不会报错（DataLoader 忽略 date），但对于其他实现（如 AKShareDataSource）可能导致 TypeError。

**修复建议**: 要么在 `AbstractDataSource` 中将 `date` 改为 `Optional[str]`，要么在 `fetcher.py` 中要求必填。

---

### P1 — `FactorBase.compute()` 返回类型注解与实际不一致

**文件**: `analysis_v2/factors/base.py:96-120`

```python
@abstractmethod
def compute(
    self,
    symbol: str,
    end_date: Optional[str] = None,
    **kwargs
) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
```

但实际大量因子返回 `pd.DataFrame`：

| 因子文件 | 因子名称 | 声明返回 | 实际返回 |
|----------|----------|----------|----------|
| technical.py | MACDFactor | pd.Series | pd.DataFrame (3列) |
| technical.py | KDJFactor | pd.Series | pd.DataFrame (3列) |
| technical.py | BollFactor | pd.Series | pd.DataFrame (3列) |
| technical.py | ADXFactor | pd.Series | pd.DataFrame (多列) |
| factory.py | IndicatorFactor | Union[pd.Series, pd.DataFrame] | pd.Series / pd.DataFrame |

`IndicatorFactor.compute()` 在 `factory.py` 中正确使用了 `Union[pd.Series, pd.DataFrame]` 作为返回类型注解，但基类 `FactorBase.compute()` 只声明了 `-> pd.Series`。

**修复建议**: 修改 `FactorBase.compute()` 的返回类型注解为 `Union[pd.Series, pd.DataFrame]`。

---

### P1 — `DataLoader.get_stock_daily()` 忽略 `adjust` 参数

**文件**: `analysis_v2/daily_job/data_loader.py:188-202`

```python
def get_stock_daily(
    self,
    symbol: str,
    start_date=None,
    end_date=None,
    count=None,
    adjust="qfq",  # 签名中有此参数
) -> pd.DataFrame:
    df = self._daily_by_symbol.get(symbol)  # 但从未使用 adjust
    if df is None or df.empty:
        return pd.DataFrame()
    if count is not None and count > 0:
        df = df.tail(count)
    return df
```

**影响**: 通过 DataLoader 请求后复权数据时静默返回前复权数据。

**历史问题追踪**: 此问题在 `docs/api_contract_consistency_audit.md` 中已被标记为"高"优先级（问题 #2），仍未修复。

**修复建议**: 方案 A — 在方法开头检查 `adjust != "qfq"` 时抛出 `ValueError`；方案 B — 从签名中移除 `adjust` 参数。

---

### P1 — `DataLoader.get_index_components()` 忽略 `date` 参数

**文件**: `analysis_v2/daily_job/data_loader.py:284-293`

```python
def get_index_components(self, index_symbol, date) -> List[str]:
    df = self._data.get("index_components")
    # date 参数完全未使用
```

**影响**: 不同日期的成分股请求返回相同结果，指数调仓期间返回过期数据。

**历史问题追踪**: 此问题在 `docs/api_contract_consistency_audit.md` 中已被标记为"中"优先级（问题 #7），仍未修复。

---

### P2 — `Jk2btDataAdapter` 参数类型与 `AbstractDataSource` 不一致

**文件**: `analysis_v2/data/abstract_data_source.py` vs `analysis_v2/data/jk2bt_data_adapter.py`

`AbstractDataSource` 的方法签名使用 `Optional[str]` 表示日期参数：

```python
def get_stock_daily(self, symbol, start_date: Optional[str], end_date: Optional[str], ...)
```

但 `Jk2btDataAdapter` 使用 `Optional[datetime]`：

```python
def get_stock_daily(self, symbol, start_date: Optional[datetime], end_date: Optional[datetime], ...)
```

虽然这不会导致运行时错误（Python 不强制执行类型注解），但：

- 类型检查工具（mypy）会报告类型不兼容
- 调用方如果依赖类型提示，可能会传入错误的类型
- 这与 `fetcher.py` 中使用的 `Optional[Union[str, datetime]]` 也不一致

**修复建议**: 统一使用 `Optional[Union[str, datetime]]` 作为所有日期参数的类型注解。

---

### P2 — `FactorCacheManager` 与 `FactorStore` 接口重复且不一致

**文件**: `analysis_v2/core/cache/manager.py` vs `analysis_v2/core/cache/store.py`

`FactorCacheManager` 是 `FactorStore` 的包装层，但存在以下不一致：

1. **`is_ready()` 行为差异**:
   - `FactorStore.is_ready(date, category="factors")`: category 有默认值
   - `FactorCacheManager.is_ready(date, category)`: category 无默认值（必填）

2. **`exists()` 行为差异**:
   - `FactorStore.exists(date, category="factors")`: category 有默认值
   - `FactorCacheManager.exists(date, category)`: category 无默认值

3. **`invalidate()` 方法重复**: `FactorCacheManager.invalidate()` 和 `FactorStore.invalidate()` 实现几乎相同，但没有复用。如果 `FactorStore` 修改了 `invalidate` 逻辑，`FactorCacheManager` 不会同步更新。

4. **`FactorCacheManager.put()` 中的 `meta` 写入路径不一致**: `FactorCacheManager.put()` 直接操作 `date_dir` 而非通过 `self.store.put()` 代理，导致 `FactorStore.put()` 中的原子写入逻辑（先写 .tmp 再 rename）未被使用。

**修复建议**: 让 `FactorCacheManager` 的所有方法直接代理到 `self.store`，并统一 category 参数的默认值。

---

### P2 — `DataLoader` 中"未实现"方法返回空容器而非明确标记

`DataLoader` 实现了 `AbstractDataSource` 的所有抽象方法，但对于不支持的方法（如 `get_stock_minute`、`get_call_auction`、`get_market_spot`、`get_macro_indicator`），统一返回空 `pd.DataFrame()`。

这使得调用方无法区分：
- 数据源确实没有数据
- DataLoader 不支持此方法
- 数据加载失败

**历史问题追踪**: 此问题在 `docs/api_contract_consistency_audit.md` 中已被标记为"中"优先级（问题 #4），仍未修复。

**修复建议**: 在 `AbstractDataSource` 中为"未实现"的方法提供默认实现（返回空容器或抛 `NotImplementedError`），让 `DataLoader` 可以选择 override 或 inherit default。

---

## 类型注解问题列表

| 位置 | 问题 | 严重程度 |
|------|------|---------|
| `abstract_data_source.py` | `get_ah_premium`、`get_limit_list` 缺失抽象声明 | P0 |
| `abstract_data_source.py` vs `fetcher.py` | `get_market_spot(date)` 必填 vs Optional | P0 |
| `jk2bt_data_adapter.py` | 日期参数使用 `Optional[datetime]` 而非 `Optional[str]` | P2 |
| `factors/base.py` | `compute()` 声明 `-> pd.Series` 但实际返回 DataFrame | P1 |
| `factors/factory.py` | `IndicatorFactor.compute()` 返回类型正确但基类不正确 | P1 |
| `core/cache/manager.py` | `is_ready`/`exists` 的 category 参数缺少默认值 | P2 |
| `daily_job/data_loader.py` | `get_stock_daily(adjust=...)` 参数被忽略 | P1 |
| `daily_job/data_loader.py` | `get_index_components(date)` 参数被忽略 | P1 |
| `core/types.py` | `OHLCV` TypedDict 使用 `datetime` 但实际数据使用字符串索引 | P2 |

---

## 修复优先级

| 优先级 | 问题数 | 行动项 |
|--------|--------|--------|
| P0 | 2 | 1. 在 AbstractDataSource 中补全 `get_ah_premium`、`get_limit_list` 抽象声明<br>2. 统一 `get_market_spot(date)` 的必填/可选约定 |
| P1 | 4 | 3. 修改 `FactorBase.compute()` 返回类型为 `Union[pd.Series, pd.DataFrame]`<br>4. `DataLoader.get_stock_daily()` 对 `adjust != "qfq"` 明确报错<br>5. `DataLoader.get_index_components()` 添加日期过滤或文档警告<br>6. 统一 `Jk2btDataAdapter` 日期参数类型注解 |
| P2 | 3 | 7. `FactorCacheManager` 直接代理到 `FactorStore`，消除重复实现<br>8. 为"未实现"方法提供统一的默认语义<br>9. 修复 `OHLCV` TypedDict 中的日期类型 |

---

## 与历史审计对比

本次审计在 `docs/api_contract_consistency_audit.md` 的基础上进行了补充：

| 历史问题 | 状态 | 本次补充 |
|----------|------|----------|
| 抽象接口缺失 get_ah_premium / get_limit_list | **未修复** | 确认为 P0，补充了 fetcher.py 调用链分析 |
| DataLoader.get_stock_daily 忽略 adjust | **未修复** | 确认为 P1 |
| DataLoader.get_index_components 忽略 date | **未修复** | 确认为 P1 |
| FactorBase.compute 返回类型不一致 | **未修复** | 确认为 P1，补充了 IndicatorFactor 的对比 |
| 三种数据获取路径混用 | 本次未覆盖 | 上次已标记为"中" |
| DataSourceContext 单例问题 | 本次未覆盖 | 上次已标记为"低" |
| normalize_date 错误信息不友好 | 本次未覆盖 | 上次已标记为"低" |
| safe_divide 死代码 | 本次未覆盖 | 上次已标记为"低" |

---

## 附：契约测试

相关契约测试已写入 `tests/test_api_contract.py`，覆盖：

1. AbstractDataSource 抽象方法在各实现类中的完整性
2. 因子返回值类型一致性（Series vs DataFrame）
3. 错误类型和错误信息的一致性

运行方式: `pytest tests/test_api_contract.py -v`
