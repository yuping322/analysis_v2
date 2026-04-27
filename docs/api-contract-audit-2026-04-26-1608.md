# API 契约与类型安全审计报告

**审计日期：** 2026-04-26 16:08
**审计分支：** 定时任务自动执行
**代码版本：** 基于 main 分支最新提交

---

## 一、审计范围

本次审计从以下三个方向进行：

1. **数据源契约一致性** — 比较 `AbstractDataSource` 抽象方法与具体实现（AKShareDataSource、Jk2btDataAdapter、MockDataSource）的签名一致性
2. **返回值类型声明** — 检查因子计算基类 `FactorBase.compute()` 返回类型是否与实际返回值匹配
3. **缓存接口契约** — 验证 `FactorCacheManager` / `FactorStore` / `DataCache` 的接口一致性与行为正确性

参考历史审计文件：`docs/api_contract_consistency_audit.md`（前次审计发现 11 项问题）

---

## 二、审计发现

### P0 — 破坏性契约违规（必须修复）

#### P0-1：`AbstractDataSource` 缺少 `fetcher.py` 依赖的抽象方法

**文件：** `analysis_v2/data/abstract_data_source.py`、`analysis_v2/data/fetcher.py`

`fetcher.py` 通过 `DataSourceContext.get_data_source()` 获取数据源实例后，调用了以下两个不在 `AbstractDataSource` 中声明的方法：

```python
# fetcher.py:621
return ds.get_ah_premium(symbol, start, end)   # AbstractDataSource 未声明

# fetcher.py:662
return ds.get_limit_list(symbol, start, end)   # AbstractDataSource 未声明
```

当前只有 `Jk2btDataAdapter` 实现了这两个方法。如果开发者实现新的数据源并注册到 `DataSourceContext`，调用 `get_ah_premium()` 或 `get_limit_list()` 时会在运行时抛出 `AttributeError`，而非在编译/导入阶段就发现问题。

**修复建议：** 在 `AbstractDataSource` 中补全 `get_ah_premium()` 和 `get_limit_list()` 的 `@abstractmethod` 声明，统一签名规范。

**历史对照：** 前次审计（#1）已记录此问题，尚未修复。

---

#### P0-2：`Jk2btDataAdapter` 日期参数类型违反契约

**文件：** `analysis_v2/data/jk2bt_data_adapter.py:50-57`

`AbstractDataSource` 声明日期参数为 `Optional[str]`：
```python
# abstract_data_source.py
def get_stock_daily(self, symbol: str,
    start_date: Optional[str] = None,   # str 类型
    end_date: Optional[str] = None,
    ...
) -> pd.DataFrame:
```

而 `Jk2btDataAdapter` 使用 `Optional[datetime]`：
```python
# jk2bt_data_adapter.py
def get_stock_daily(self, symbol: str,
    start_date: Optional[datetime] = None,   # datetime 类型
    end_date: Optional[datetime] = None,
    ...
) -> pd.DataFrame:
```

这种类型不匹配会导致两个问题：(1) 类型检查工具（mypy）会报类型不兼容错误；(2) 调用方按契约传入 `str` 时，Jk2bt 实现期望的是 `datetime` 对象，可能在下游方法中引发异常。同一问题的影响范围还包括 `get_stock_daily_batch`、`get_bond_yield` 等方法。

**修复建议：** 将 `Jk2btDataAdapter` 中所有日期参数的类型注解改为 `Optional[str]`，与方法体内实际调用 jk2bt.data 的位置做 `str -> datetime` 转换。

**历史对照：** 前次审计（#4）已记录此问题，尚未修复。

---

#### P0-3：`fetcher.py` 与 `AbstractDataSource` 在可选参数默认值上不一致

**文件：** `analysis_v2/data/fetcher.py`

| 方法 | fetcher.py 签名 | AbstractDataSource 签名 |
|------|-----------------|------------------------|
| `get_market_spot` | `date: Optional[str] = None` | `date: str`（必填） |
| `get_index_components` | `date: Optional[str] = None` | `date: str`（必填） |

`fetcher.py` 允许不传 `date`（默认为 `None`），但 `AbstractDataSource` 要求该参数必填。当调用 `get_market_spot()` 不传 date 时，`DataLoader` 会静默返回空 DataFrame，但其他实现（如 AKShareDataSource）可能因收到 `None` 而抛出 `TypeError`。

**修复建议：** 在 `AbstractDataSource` 中将这两个方法的 `date` 参数改为 `Optional[str] = None`，或在 `fetcher.py` 中做 `None -> default_date` 的转换。

---

### P1 — 类型声明与行为不一致（应当修复）

#### P1-1：`FactorBase.compute()` 返回类型注解不匹配

**文件：** `analysis_v2/factors/base.py`、`analysis_v2/factors/factory.py`

`FactorBase.compute()` 声明返回类型为 `pd.Series`，但多个实际因子返回 `pd.DataFrame`：
- `MACDFactor` — 返回多列 DataFrame（macd, signal, histogram）
- `KDJFactor` — 返回多列 DataFrame（k, d, j）
- `BollFactor` — 返回多列 DataFrame（upper, middle, lower）
- `ADXFactor` — 返回多列 DataFrame（adx, plus_di, minus_di）

对比之下，`IndicatorFactor.compute()` 正确地声明了 `-> Union[pd.Series, pd.DataFrame]`。

**修复建议：** 将 `FactorBase.compute()` 的返回类型注解改为 `Union[pd.Series, pd.DataFrame]`。

**历史对照：** 前次审计（#5）已记录此问题，尚未修复。

---

#### P1-2：`DataLoader.get_stock_daily()` 忽略 `adjust` 参数

**文件：** `analysis_v2/daily_job/data_loader.py:188-202`

方法签名包含 `adjust="qfq"` 参数，但实现中从未使用该参数。内部 `_load_daily` 调用 `get_stock_daily_batch()` 时也未传 `adjust`。这意味着请求后复权（`adjust="hfq"`）或不复权（`adjust="none"`）数据的调用方会静默拿到前复权数据。

**修复建议：** 在 `DataLoader._load_daily()` 中传递 `adjust` 参数，或在不支持多种复权模式时抛出明确的 `NotImplementedError`。

**历史对照：** 前次审计（#2）已记录此问题，尚未修复。

---

#### P1-3：`DataLoader.get_index_components()` 忽略 `date` 参数

**文件：** `analysis_v2/daily_job/data_loader.py:284-293`

方法签名包含 `date: str` 参数，但实现中从未使用该参数。指数成分股数据在不同日期可能不同，忽略日期参数会返回固定的成分股列表。

**修复建议：** 在实现中使用 `date` 参数过滤或标注成分股数据，或在方法文档中明确说明此实现不支持按日期查询。

---

### P2 — 改进建议（可选修复）

#### P2-1：缓存层 `FactorStore.exists()` 默认 category 为 `"factors"`

**文件：** `analysis_v2/core/cache/store.py:388`

`exists()` 方法默认 `category="factors"`，但 `read()` 方法要求 `category` 为必填。这可能导致调用方误以为 `"factors"` 是默认有效的 category，实际读取时却发现文件不存在。建议统一两方法的参数默认值策略。

#### P2-2：`DataCache` 的 TTL 精度受 `time.sleep` 影响

**文件：** `analysis_v2/core/cache/memory.py`

TTL 过期检查使用 `time.time()` 差值计算，在高并发场景下多个线程可能同时读到即将过期的缓存。当前设计在单进程场景下足够可靠，但若未来扩展到多进程缓存共享，需要考虑更精确的过期策略。

---

## 三、历史问题修复状态追踪

| 编号 | 前次审计发现 | 当前状态 |
|------|-------------|---------|
| #1 | AbstractDataSource 缺少 get_ah_premium / get_limit_list | **未修复** (P0-1) |
| #2 | DataLoader.get_stock_daily 忽略 adjust 参数 | **未修复** (P1-2) |
| #3 | FactorBase data path 混淆 | 部分改善 |
| #4 | Jk2btDataAdapter 日期参数类型为 datetime | **未修复** (P0-2) |
| #5 | FactorBase.compute 返回类型不匹配 | **未修复** (P1-1) |
| #6 | 日期参数命名不一致 | 已改善 |
| #7 | DataSourceContext 全局单例 | 未恶化 |
| #8 | 错误处理不规范 | 已改善 |
| #9 | 批量方法返回类型不一致 | 已改善 |
| #10 | mypy 类型检查缺失 | 仍存在 |
| #11 | 参数验证不足 | 部分改善 |

**总结：** 前次审计的 11 项发现中，3 项未修复，2 项部分改善，2 项已改善，其余维持现状。

---

## 四、修复优先级与行动计划

| 优先级 | 行动项 | 影响范围 | 预估工作量 |
|--------|--------|---------|-----------|
| P0 | 在 AbstractDataSource 中补全 get_ah_premium / get_limit_list | 所有新数据源实现者 | 30 分钟 |
| P0 | 修正 Jk2btDataAdapter 日期参数类型为 Optional[str] | Jk2bt 用户 | 1 小时 |
| P0 | 统一 get_market_spot / get_index_components 的 date 参数默认值 | fetcher 调用方 | 20 分钟 |
| P1 | 修正 FactorBase.compute 返回类型注解 | 所有因子 | 15 分钟 |
| P1 | 修复 DataLoader adjust 参数忽略问题 | DataLoader 用户 | 30 分钟 |
| P1 | 修复 DataLoader date 参数忽略问题 | DataLoader 用户 | 20 分钟 |

---

## 五、附录：本次生成的契约验证测试

测试文件位于 `tests/test_api_contract_verification_20260426.py`，包含 4 个测试类共 18 个测试用例：

- `TestDataSourceContract` — 验证抽象方法实现完整性、签名一致性、参数类型正确性
- `TestFactorReturnTypes` — 验证因子返回类型声明与实际行为匹配
- `TestErrorHandling` — 验证异常类型和错误消息一致性
- `TestCacheContract` — 验证缓存层接口委托正确性、TTL 和容量淘汰机制
