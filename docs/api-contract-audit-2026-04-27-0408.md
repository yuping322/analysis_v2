# API 契约与类型安全审计报告

**审计日期**: 2026-04-27 04:08
**分支**: api-contract-audit-2026-04-27-0408
**审计人**: Claude (Scheduled Task)

---

## 一、审计范围和方向

本次审计覆盖三个方向：

1. **因子注册契约**：FactorRegistry 的线程安全性和注册/查找一致性
2. **返回类型一致性**：因子 compute() 方法的类型注解与实际返回值是否匹配
3. **缓存接口契约**：FactorCacheManager 与 FactorStore 的接口一致性和委托关系

---

## 二、发现的契约违背

### P0 — 破坏性 API 变更（阻塞）

#### 1. Jk2btDataAdapter 缺失 `get_valuation_batch` 实现

**严重程度**: P0（实现类未完整实现抽象接口）
**涉及文件**: `data/jk2bt_data_adapter.py`, `data/abstract_data_source.py`

通过 AST 分析，确认 `AbstractDataSource` 定义了 28 个抽象方法：

- `MockDataSource` 完整实现全部 28 个方法 ✓
- `AKShareDataSource` 完整实现全部 28 个方法 ✓
- `Jk2btDataAdapter` 仅实现 27 个方法，缺失 `get_valuation_batch` ✗

这意味着：当 `DataSourceContext` 切换为 `Jk2btDataAdapter` 实例时，任何通过 `fetcher.get_valuation_batch()` 或 `ds.get_valuation_batch()` 的调用都会失败（因为 Python 不会在实例化时检查抽象方法完整性，而是在调用时触发 TypeError）。

**修复建议**: 在 `Jk2btDataAdapter` 中补全 `get_valuation_batch` 方法，逻辑与 `get_stock_daily_batch` 一致：循环调用 `get_valuation` 并合并结果。

#### 2. `DataLoader.get_stock_daily` 忽略 `adjust` 参数

**严重程度**: P0（静默行为不一致）
**涉及文件**: `daily_job/data_loader.py:188-202`

`AbstractDataSource.get_stock_daily` 定义了 `adjust: AdjustType = "qfq"` 参数，声明了复权类型的能力契约。但 `DataLoader.get_stock_daily` 虽然接收了 `adjust` 参数，却完全忽略它，内部直接从缓存字典返回数据，不应用任何复权逻辑。

```python
# data_loader.py 第 188-202 行
def get_stock_daily(self, symbol, start_date=None, end_date=None,
                    count=None, adjust="qfq"):  # ← adjust 参数被声明但从未使用
    df = self._daily_by_symbol.get(symbol)
    if df is None or df.empty:
        return pd.DataFrame()
    if count is not None and count > 0:
        df = df.tail(count)
    return df  # ← 直接返回，不应用 adjust
```

**影响**: 调用方使用 `loader.get_stock_daily("000001", adjust="hfq")` 期望获取后复权数据，但实际拿到的仍然是 `_load_daily` 加载时的默认复权数据。

**修复建议**: 在方法开头检查 `adjust != "qfq"` 时抛出 `NotImplementedError` 或在文档中明确标注 DataLoader 模式仅支持 qfq。

#### 3. `FactorBase.compute()` 返回类型注解与实际不一致

**严重程度**: P0（类型注解误导）
**涉及文件**: `factors/base.py:96-120`, `factors/technical.py`

`FactorBase.compute()` 的抽象方法声明：

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
```

但实际实现中有多个因子返回 `pd.DataFrame`：

| 因子 | 声明返回类型 | 实际返回类型 |
|------|-------------|-------------|
| `MACDFactor.compute()` | pd.Series | pd.DataFrame (3列: macd_dif, macd_dea, macd_hist) |
| `KDJFactor.compute()` | pd.Series | pd.DataFrame (3列: k, d, j) |
| `BollFactor.compute()` | pd.Series | pd.DataFrame (3列: boll_up, boll_mid, boll_down) |

虽然 `compute_batch()` 已处理多列情况（展开为 `{subcol}_{symbol}` 格式的列名），但基类的类型注解不反映这一点，静态类型检查会报错。

**修复建议**: 将 `FactorBase.compute()` 的返回类型改为 `Union[pd.Series, pd.DataFrame]`。

### P1 — 高优先级（非破坏性但需要修复）

#### 4. FactorCacheManager.put() 未委托给 FactorStore

**严重程度**: P1
**涉及文件**: `core/cache/manager.py:55-70`, `core/cache/store.py:290-315`

`FactorCacheManager.put()` 接受 `(date, category, data, meta)` 参数，但 `FactorStore.put()` 的签名为 `(date, data, meta)`（缺少 category）。结果是 `FactorCacheManager.put()` 自行实现了 parquet 写入逻辑，绕过了 `self.store.put()`，导致两套独立的写入路径。

```python
# manager.py — 自己实现
def put(self, date, category, data, meta=None):
    date_dir = self.store.get_date_dir(date)
    target_path = date_dir / f"{category}.parquet"
    data.to_parquet(target_path, ...)  # 直接写入，不通过 self.store

# store.py — 独立的实现
def put(self, date, data, meta=None):
    target = date_dir / "factors.parquet"  # 固定文件名
    data.to_parquet(tmp, ...)
```

**修复建议**: 将 `FactorStore.put()` 扩展为接受 `category` 参数，然后让 `FactorCacheManager.put()` 直接委托。

#### 5. FactorCacheManager 与 FactorStore 的 is_ready 默认值不一致

**严重程度**: P1
**涉及文件**: `core/cache/manager.py`, `core/cache/store.py`

`FactorStore.exists()` 和 `is_ready()` 有 `category: str = "factors"` 的默认值，但 `FactorCacheManager` 不暴露这个默认值，调用方必须显式传 category。这导致两套 API 对"默认类别"的隐含假设不一致。

#### 6. `FactorBase.data_source` 属性缺少返回类型注解

**严重程度**: P1
**涉及文件**: `factors/base.py:222-226`

```python
@property
def data_source(self):  # ← 无返回类型注解
    from ..data.abstract_data_source import DataSourceContext
    return DataSourceContext.get_data_source()
```

缺少 `-> AbstractDataSource` 返回类型注解，类型检查器无法推断后续调用的参数类型。

### P2 — 中优先级（改进建议）

#### 7. 公开 API 缺少参数校验

**严重程度**: P2
**涉及文件**: 全部数据源实现（akshare_adapter.py, jk2bt_data_adapter.py, mock_adapter.py）

所有数据源实现均不对输入参数进行基本校验：

- `symbol` 格式不校验（如 `"invalid"` 或空字符串）
- `count` 为负数时，`DataLoader` 中 `.tail(-n)` 返回全部数据而非空数据
- 日期格式不校验，错误格式会传播到 pandas 内部抛出难以理解的 ValueError

**修复建议**: 在 `AbstractDataSource` 基类中提供参数校验辅助方法。

#### 8. FetchMixin 数据获取路径不一致

**严重程度**: P2
**涉及文件**: `factors/base.py:23-62`

`FetchMixin` 中：
- `fetch_ohlcv()` / `fetch_ohlcv_batch()`：直接导入 `data.fetcher` 函数
- `fetch_valuation()` / `fetch_industry()`：通过 `self.data_source` 获取

这意味着 `fetch_ohlcv` 绕过了 `DataSourceContext`，不尊重运行时数据源切换。

#### 9. FactorRegistry 别名注册与 get() 的大小写处理

**严重程度**: P2
**涉及文件**: `factors/base.py:800-900`

`FactorRegistry._register_alias_locked()` 将别名存储为小写键，但 `_register_decorator` 中先比较 `name.lower() != name` 才注册自身别名。如果因子名全大写（如 "PE_RATIO"），它会注册 `pe_ratio → PE_RATIO` 别名映射。然而 `FactorRegistry.get()` 中先做 `name_lower = name.lower()` 再做 `name = cls._aliases.get(name_lower, name_lower)`，然后查 `cls._factors.get(name)`。

由于 `cls._factors` 的键是原始大小写名（如 "PE_RATIO"），而别名映射的值也是原始大小写名（如 "PE_RATIO"），此路径正常工作。但如果有人注册了别名 "PE_RATIO"（大写别名），而原始名是 "pe_ratio"（小写），则别名映射会指向小写名，`_factors.get()` 能查到。大小写处理逻辑正确但复杂，易在扩展时出错。

#### 10. DataLoader._load_valuation 仅使用 end_date

**严重程度**: P2
**涉及文件**: `daily_job/data_loader.py:469-485`

`DataLoader._load_valuation()` 接收 `date` 参数，调用 `get_valuation(symbol, end_date=date)` 只传入 `end_date`，没有 `start_date`。这意味着加载的是从历史起点到指定日期的全量估值数据。

---

## 三、FactorRegistry 线程安全审计

### 当前实现

`FactorRegistry` 使用 `threading.RLock()` 保护以下操作：

1. **`_register_decorator`**: 在锁内执行 `_factors[name] = factor` 和别名注册
2. **`_register_direct`**: 在锁内执行因子注册和别名注册
3. **`_register_alias_locked`**: 在调用方持有锁的情况下执行别名检查和更新

**线程安全评估**：

- **注册操作**: 安全。所有写入操作在 `cls._lock` 保护下进行。
- **get() 操作**: 不安全。`FactorRegistry.get()` 没有加锁，存在竞态条件风险——如果在读取 `_aliases` 和 `_factors` 之间有其他线程修改了注册表，可能导致查找失败或返回过期数据。
- **list_factors()**: 不安全。遍历 `_factors` 时可能被修改。
- **compute_factors_batch()**: 不安全。遍历因子列表并逐个计算时，注册表可能被修改。

**修复建议**: 为 `get()`、`list_factors()` 和 `compute_factors_batch()` 加读锁（`with cls._lock:`）。

---

## 四、类型注解问题列表

| # | 文件 | 问题 | 严重程度 |
|---|------|------|----------|
| 1 | `data/jk2bt_data_adapter.py` | 缺失 `get_valuation_batch` 实现（28个抽象方法仅实现27个） | P0 |
| 2 | `daily_job/data_loader.py:188-202` | `get_stock_daily` 接收 `adjust` 参数但未使用 | P0 |
| 3 | `factors/base.py:96` | `compute()` 声明 `-> pd.Series` 但多列因子返回 `pd.DataFrame` | P0 |
| 4 | `core/cache/manager.py:55-70` | `put()` 自行实现而非委托给 `FactorStore` | P1 |
| 5 | `core/cache/manager.py` vs `store.py` | `exists()`/`is_ready()` 默认值不一致 | P1 |
| 6 | `factors/base.py:222-226` | `data_source` property 缺少 `-> AbstractDataSource` 返回类型注解 | P1 |
| 7 | `factors/base.py` | `get()` 和 `list_factors()` 缺少读锁保护 | P2 |
| 8 | `factors/base.py:23-62` | `FetchMixin` 中数据获取路径不一致 | P2 |
| 9 | 全部数据源 | 缺少公开 API 参数校验 | P2 |
| 10 | `daily_job/data_loader.py` | `_load_valuation` 仅使用 end_date，加载全量数据 | P2 |

---

## 五、最近 10 次 commit 的 API 变更

| Commit | 描述 | API 影响 |
|--------|------|---------|
| d5483a1 | 添加综合测试套件和审计文档 | 仅文档/测试 |
| 55f1391 | sdf | 不明 |
| 1924cbf | 修复因子验证问题和 API 契约违规 | 可能包含修复 |
| b757b1e | 边缘测试：数据缺失 | 仅测试 |
| 64be4b2 | API 契约审计文档 | 仅文档 |
| 4828e13 | 数值稳定性审计文档 | 仅文档 |
| 9380695 | Merge | 合并 |
| 2a61b42 | df | 不明 |
| 858926a | 重构 API 错误分类，收紧 AdjustedProfit 回退 | 内部逻辑变更 |
| f591d68 | 修复质量因子权重，添加技术因子元数据 | 元数据变更 |

未发现明确的破坏性 API 变更。

---

## 六、修复优先级和建议

| 优先级 | 问题 | 建议修复 |
|--------|------|---------|
| **P0** | Jk2btDataAdapter 缺失 `get_valuation_batch` | 补全方法实现，循环调用 `get_valuation` 并返回 `Dict[str, pd.DataFrame]` |
| **P0** | DataLoader 忽略 `adjust` 参数 | 在方法开头检查非 qfc 请求，抛出 NotImplementedError 或 warning |
| **P0** | FactorBase.compute() 返回类型注解 | 改为 `-> Union[pd.Series, pd.DataFrame]` |
| **P1** | FactorCacheManager.put() 未委托 | 扩展 FactorStore.put() 接受 category 参数 |
| **P1** | FactorBase.data_source 缺少类型注解 | 添加 `-> "AbstractDataSource"` |
| **P1** | Manager/Store 默认值不一致 | 统一为都有默认值或都没有 |
| **P2** | FactorRegistry.get() 缺少读锁 | 添加 `with cls._lock:` 保护 |
| **P2** | 缺少参数校验 | 在 AbstractDataSource 基类中添加 `_validate_symbol`、`_validate_count` 等方法 |
