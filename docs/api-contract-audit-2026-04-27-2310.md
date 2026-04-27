# API 契约与类型安全审计报告

**审计日期**: 2026-04-27 23:10
**审计人**: Claude (Scheduled Task)
**分支**: api-contract-audit-2026-04-27-2310

---

## 一、审计范围和方向

本次审计覆盖以下三个方向：

1. **数据源契约审计** — AbstractDataSource 的 22 个抽象方法是否在 MockDataSource、Jk2btDataAdapter、AKShareDataSource、DataLoader 中完整实现且签名一致
2. **缓存接口契约** — FactorCacheManager / FactorStore 的接口一致性、类型注解准确性
3. **返回类型一致性与参数传递** — DataLoader 中参数是否被正确传递、因子注册类型注解

---

## 二、发现的契约违背

### P0 — 破坏性 API 变更（阻塞）

#### 1. `DataLoader.get_stock_daily` 忽略 `adjust` 参数

**严重程度**: P0（静默行为不一致）
**涉及文件**: `daily_job/data_loader.py:188-202`

**问题描述**: `AbstractDataSource.get_stock_daily` 定义了 `adjust: AdjustType = "qfq"` 参数，声明了复权类型的能力契约。但 `DataLoader.get_stock_daily` 虽然接收了 `adjust` 参数，却**完全忽略它**，内部直接调用缓存字典，不应用任何复权逻辑。

```python
# data_loader.py 第 188-202 行
def get_stock_daily(self, symbol, start_date=None, end_date=None,
                    count=None, adjust="qfq"):  # ← adjust 参数被声明但从未使用
    df = self._daily_by_symbol.get(symbol)
    # ... 直接返回缓存，忽略 adjust
```

这意味着：
- 调用方使用 `loader.get_stock_daily("000001", adjust="hfq")` 期望获取后复权数据，但实际返回的仍然是原始加载的数据
- 与 `AbstractDataSource` 的文档契约（声明 adjust 参数会影响返回数据）不一致
- 如果 DataLoader 内部加载的是默认的 qfq 数据，则 hfq 和 none 的请求都会返回错误数据

**修复建议**: 在 `_load_daily` 中为每种 adjust 类型加载数据，或在 `get_stock_daily` 中对非 qfq 请求抛出 NotImplementedError 以明确告知调用方不支持。

#### 2. `Jk2btDataAdapter` 日期参数类型与 AbstractDataSource 不一致

**严重程度**: P0（类型不兼容）
**涉及文件**: `data/abstract_data_source.py`, `data/jk2bt_data_adapter.py`

**问题描述**: `AbstractDataSource` 中所有日期参数使用 `Optional[str]` 类型，但 `Jk2btDataAdapter` 中所有日期参数使用 `Optional[datetime]` 类型。

| 方法 | AbstractDataSource 签名 | Jk2btDataAdapter 签名 |
|------|------------------------|----------------------|
| `get_stock_daily` | `start_date: Optional[str]` | `start_date: Optional[datetime]` |
| `get_stock_daily` | `end_date: Optional[str]` | `end_date: Optional[datetime]` |
| `get_valuation` | `start_date: Optional[str]` | `start_date: Optional[datetime]` |
| `get_valuation_batch` | `start_date: Optional[str]` | `start_date: Optional[datetime]` |
| `get_financial` | N/A（无日期参数） | N/A |
| `get_index_valuation` | `start_date: Optional[str]` | `start_date: Optional[datetime]` |

虽然 `fetcher.py` 通过 `normalize_date()` 将 `datetime` 转为 `str` 后传递，使得直接调用不会报错，但类型声明本身是错误的，任何使用类型检查工具（如 mypy）的用户会得到误导信息。

**修复建议**: 将 `Jk2btDataAdapter` 中所有日期参数统一为 `Optional[str]`。

#### 3. `DataLoader` 中 9 个方法返回空 DataFrame 但未实现功能

**严重程度**: P0（契约履行不完整）
**涉及文件**: `daily_job/data_loader.py`

**问题描述**: 以下方法继承了 `AbstractDataSource` 的接口契约（承诺返回特定结构的数据），但 `DataLoader` 直接返回空 `DataFrame()`，且没有任何警告或日志：

| 方法 | AbstractDataSource 承诺的返回列 | DataLoader 实际行为 |
|------|--------------------------------|-------------------|
| `get_stock_minute` | open, high, low, close, volume, amount | 返回空 DataFrame |
| `get_call_auction` | price, volume, amount, bid_volume, ask_volume | 返回空 DataFrame |
| `get_market_spot` | name, close, change_pct, volume, amount, market_cap, pe_ratio, pb_ratio, turnover_rate | 返回空 DataFrame |
| `get_index_valuation` | pe, pb | 返回空 DataFrame |
| `get_industry_daily` | open, high, low, close, volume, amount, change_pct | 返回空 DataFrame |
| `get_industry_list` | List[str] 行业名称列表 | 返回空列表 `[]` |
| `get_margin_trading` | margin_balance, margin_buy, margin_repay, short_balance, short_sell | 返回空 DataFrame |
| `get_macro_indicator` | 按 indicator_type 返回对应列 | 返回空 DataFrame |
| `get_analyst_forecast` | year, num_analysts, eps_mean, eps_min, eps_max | 返回空 DataFrame（但代码中实现了 `get_shareholder_data` 和 `get_analyst_forecast` 的缓存读取） |

其中 `get_analyst_forecast` 和 `get_shareholder_data` 虽然实现了从缓存读取，但如果缓存中缺少对应数据也会返回空，这与 MockDataSource 和 AKShareDataSource 会生成/获取数据的行为不一致。

**修复建议**: 对于确实不需要的数据，在文档中明确标注 "DataLoader 不支持"；对于应该支持的数据，在 `load_all` 中加入加载逻辑并在方法中添加日志说明数据来源。

### P1 — 高优先级（非破坏性但需要修复）

#### 4. `FactorCacheManager.put()` 与 `FactorStore.put()` 签名不一致

**严重程度**: P1
**涉及文件**: `core/cache/manager.py`, `core/cache/store.py`

**问题描述**:
- `FactorCacheManager.put()` 接受 `(date, category, data, meta)` 参数，委托给 `self.store`（FactorStore）
- 但 `FactorStore.put()` 的签名为 `(date, data, meta)`，没有 `category` 参数
- `FactorCacheManager.put()` 自行构建了 `target_path = date_dir / f"{category}.parquet"`，绕过了 `self.store.put()` 而是直接写 parquet

这导致 `FactorCacheManager.put()` 和 `FactorStore.put()` 是两套独立的实现路径，不是委托关系。如果将来修改了 `FactorStore.put()` 的逻辑（如添加原子写入），`FactorCacheManager.put()` 不会同步受益。

**修复建议**: 让 `FactorCacheManager.put()` 直接委托给 `self.store.put()` 或 `self.store.write()`，或将 `FactorStore` 的 API 增加 category 参数。

#### 5. `FactorStore.read()` 的 category 默认值与 `FactorCacheManager.get()` 不一致

**严重程度**: P1
**涉及文件**: `core/cache/manager.py:74`, `core/cache/store.py:313`

**问题描述**:
- `FactorCacheManager.get()` 要求 `category` 为必需参数（无默认值）
- `FactorStore.exists()` 有 `category: str = "factors"` 默认值
- `FactorStore.is_ready()` 有 `category: str = "factors"` 默认值
- 但 `FactorCacheManager` 没有暴露这些默认值，调用方必须显式传 category

这意味着 `FactorStore` 有 "factors" 作为默认类别的隐含假设，但 `FactorCacheManager` 层面没有反映这一假设。

**修复建议**: 统一默认值策略，要么都有默认值，要么都没有。

#### 6. `DataLoader.get_stock_info` 缺少 `Dict` 类型导入

**严重程度**: P1（运行时潜在 NameError）
**涉及文件**: `daily_job/data_loader.py:383`

**问题描述**: `DataLoader.get_stock_info` 的返回类型注解使用 `-> Dict`，但 `Dict` 未在 `from typing import Dict, List, Optional` 中导入。实际上该导入存在于文件头部的 `from typing import Dict, List, Optional`，经核实**已导入**。

此问题经检查后确认**不存在**，`Dict` 已在第 8 行导入。

#### 7. `FactorBase.data_source` 属性缺少返回类型注解

**严重程度**: P1
**涉及文件**: `factors/base.py:222-226`

**问题描述**:
```python
@property
def data_source(self):  # ← 无返回类型注解
    from ..data.abstract_data_source import DataSourceContext
    return DataSourceContext.get_data_source()
```

缺少 `-> AbstractDataSource` 返回类型注解，使得类型检查器无法推断 `self.data_source` 的类型，进而无法对 `self.data_source.get_stock_daily(...)` 等调用进行静态类型检查。

**修复建议**: 添加 `-> "AbstractDataSource"` 返回类型注解。

### P2 — 中优先级（改进建议）

#### 8. `FetchMixin` 中数据获取方式不一致

**严重程度**: P2
**涉及文件**: `factors/base.py:23-62`

**问题描述**: `FetchMixin` 提供了多种数据获取方法，但实现方式不统一：
- `fetch_ohlcv()`: 直接 `from ..data.fetcher import get_ohlcv` 导入函数调用
- `fetch_ohlcv_batch()`: 直接 `from ..data.fetcher import get_stock_daily_batch` 导入函数调用
- `fetch_valuation()`: 使用 `self.data_source.get_valuation(...)` 通过 `DataSourceContext` 获取
- `fetch_industry()`: 使用 `self.data_source.get_industry_classification(...)` 通过 `DataSourceContext` 获取

这种不一致意味着 `fetch_ohlcv` 和 `fetch_ohlcv_batch` 绕过了 `DataSourceContext`，不尊重运行时切换数据源的能力。

**修复建议**: 统一使用 `self.data_source` 获取所有数据，或者在文档中明确说明 `fetch_ohlcv` 系列方法的特殊性。

#### 9. `DataLoader._load_valuation` 仅使用 `end_date` 参数

**严重程度**: P2
**涉及文件**: `daily_job/data_loader.py:469-485`

**问题描述**: `DataLoader._load_valuation()` 接收 `date: str` 参数，调用 `get_valuation(symbol, end_date=date)` 只传入 `end_date`，没有 `start_date`。这意味着加载的是从历史起点到 `date` 的**全量估值数据**，而不仅仅是 `date` 当天的数据。

这与 `load_all` 的语义（加载指定日期的数据用于当天计算）可能不一致。

**修复建议**: 如果只需要当天估值数据，应同时传入 `start_date=date`。

#### 10. 缺少公开 API 参数校验

**严重程度**: P2
**涉及文件**: 全部数据源实现

**问题描述**: 所有数据源实现均不对输入参数进行校验（如 symbol 格式、日期格式、count 范围）。无效输入会传播到各种底层异常，错误信息难以理解。

例如：
- `MockDataSource.get_stock_daily(symbol="invalid")` 不会产生任何警告
- `DataLoader.get_stock_daily(symbol="nonexistent", count=-1)` 会直接调用 `.tail(-1)` 返回空数据

**修复建议**: 在 `AbstractDataSource` 基类中提供参数校验辅助方法，如 `_validate_symbol()`、`_validate_date()` 等。

---

## 三、类型注解问题列表

| # | 文件 | 行号 | 问题 | 严重程度 |
|---|------|------|------|----------|
| 1 | `data/jk2bt_data_adapter.py` | 53-56 | 日期参数使用 `Optional[datetime]` 而基类为 `Optional[str]` | P0 |
| 2 | `daily_job/data_loader.py` | 188-202 | `get_stock_daily` 接收 `adjust` 参数但未使用 | P0 |
| 3 | `factors/base.py` | 222-226 | `data_source` property 缺少 `-> AbstractDataSource` 返回类型注解 | P1 |
| 4 | `core/cache/manager.py` | 55-70 | `put()` 方法自行实现而非委托给 `FactorStore.put()` | P1 |
| 5 | `core/cache/store.py` | 388, 394 | `exists()` 和 `is_ready()` 有 `category="factors"` 默认值，与 Manager 层不一致 | P2 |
| 6 | `factors/base.py` | 33-41 | `fetch_ohlcv_batch` 通过直接导入获取数据，绕过 `DataSourceContext` | P2 |
| 7 | `data/abstract_data_source.py` | 644-666 | `DataSourceContext` 使用 `@classmethod` 和 `_instance` 模式的单例实现，但 `__new__` 中创建实例后不会设置 `_data_source`，导致 `set_data_source` 和实例是分离的概念，容易造成混淆 | 低 |

---

## 四、最近 Commit 中的 API 变更分析

通过审查最近 git 历史（结合已有审计报告），发现以下 API 相关变更：

1. **`FactorCacheManager` — 私有方法公开化**
   - `self.store._date_dir(date)` → `self.store.get_date_dir(date)`
   - 将私有方法 `_date_dir` 公开为 `get_date_dir`
   - **兼容性**: 向后兼容（旧方法名仍保留为 `_date_dir`）

2. **`CachedFactorAPI` — 内部函数迁移至公共模块**
   - 移除了 `_winsorize_series` 和 `_standardize_series` 内部函数
   - 改为从 `factors/preprocess` 导入 `winsorize_series` 和 `standardize_series`
   - **兼容性**: 内部变更，不影响外部 API

3. **`FetchMixin.fetch_ohlcv_batch` — 改用批量 API**
   - 从循环调用 `get_ohlcv` 改为调用 `get_stock_daily_batch`
   - **兼容性**: 向后兼容（返回类型相同）

4. **`ExpressionFactor` — 移除 `pd` 从表达式上下文**
   - 从 `_build_context` 中移除了 `pd`（pandas）的暴露
   - **兼容性**: 向后兼容，但依赖表达式中使用 `pd.xxx()` 的自定义因子会受到影响

5. **`style_quality.py` / `financials.py` — 移除 try-except 包装**
   - 多处将 `try: data_source.get_valuation(...) except: return` 改为直接检查 `df.empty`
   - **兼容性**: 行为一致，但错误传播路径变化

---

## 五、与历史审计报告的对比

对比 `docs/api-contract-audit-2026-04-27-2035.md` 中的历史问题：

| 历史问题 | 当前状态 |
|----------|----------|
| `get_ah_premium` / `get_limit_list` 未在 AbstractDataSource 中声明 | **仍未修复**：MockDataSource 依然没有这两个方法 |
| `Jk2btDataAdapter` 日期参数类型为 `datetime` 而非 `str` | **仍未修复**：本次审计依然标记为 P0 |
| `get_index_components` date 参数不一致 | **仍未修复**：AbstractDataSource 仍要求 `date: str` 为必需参数 |
| `get_industry_classification` symbols 参数不一致 | **仍需审查** |
| `get_dividend` 返回列名不一致 | **仍需统一** |
| `get_index_daily` 返回列不一致 | **仍需统一** |
| `get_financial` 返回列名语言不一致 | **仍需统一** |

**总结**: 历史审计中标记的 P0 和 P1 问题大部分尚未修复，建议将这些问题纳入后续迭代优先处理。

---

## 六、修复优先级和建议

| 优先级 | 问题 | 修复方案 | 工作量 |
|--------|------|----------|--------|
| **P0** | `DataLoader.get_stock_daily` 忽略 `adjust` 参数 | 实现 adjust 支持或明确抛出 NotImplementedError | 2h |
| **P0** | `Jk2btDataAdapter` 日期参数类型为 `datetime` 而非 `str` | 统一为 `Optional[str]`，或在方法内同时接受两种类型 | 1h |
| **P0** | `DataLoader` 9 个方法返回空 DataFrame 无警告 | 添加日志说明或在文档中明确标注不支持 | 2h |
| **P1** | `FactorCacheManager.put()` 自行实现而非委托 | 统一实现路径，委托给 `FactorStore` | 1h |
| **P1** | `FactorStore` / `FactorCacheManager` 默认值不一致 | 统一默认值策略 | 30min |
| **P1** | `FactorBase.data_source` 缺少返回类型注解 | 添加 `-> "AbstractDataSource"` | 5min |
| **P2** | `FetchMixin` 数据获取方式不一致 | 统一使用 `self.data_source` | 1h |
| **P2** | 缺少参数校验 | 添加参数校验辅助方法 | 4h |
| **P0（历史）** | `get_ah_premium` / `get_limit_list` 未声明 | 在 AbstractDataSource 添加抽象方法声明 | 1h |

---

## 七、总结

本次审计发现了 **3 个 P0 级问题**、**3 个 P1 级高优先级问题**和 **2 个 P2 级改进建议**。核心风险在于：

1. `DataLoader.get_stock_daily` 对 `adjust` 参数的静默忽略可能导致调用方获取错误的复权数据
2. `Jk2btDataAdapter` 的日期参数类型声明与实际调用不一致，影响类型安全
3. `DataLoader` 中大量方法返回空数据但无任何提示，调用方可能误以为数据正常

建议优先修复 P0 问题，同时推动历史审计中标记的未修复问题的解决。
