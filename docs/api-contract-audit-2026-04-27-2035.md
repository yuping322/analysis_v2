# API 契约与类型安全审计报告

**审计日期**: 2026-04-27 20:35  
**审计人**: Claude Code (Scheduled Task)  
**分支**: numerical-audit-2026-04-27-1100（因 git 锁文件存在，在现有分支上执行）

---

## 一、审计范围和方向

本次审计覆盖以下三个方向：

1. **数据源契约审计** — AbstractDataSource 的 22 个抽象方法是否在 MockDataSource、AKShareDataSource、Jk2btDataAdapter 中完整实现且签名一致
2. **返回类型一致性** — 因子计算返回类型（Series vs DataFrame）以及公开 API 返回类型是否符合文档声明
3. **错误类型一致性** — 异常处理和错误信息是否统一

---

## 二、发现的契约违背

### P0 — 破坏性 API 变更（阻塞）

#### 1. `get_ah_premium` 和 `get_limit_list` 未在 AbstractDataSource 中声明

**严重程度**: P0（破坏性变更）  
**涉及文件**: `data/fetcher.py`, `data/abstract_data_source.py`

**问题描述**: `fetcher.py` 中的 `get_ah_premium()` 和 `get_limit_list()` 函数调用了 `ds.get_ah_premium()` 和 `ds.get_limit_list()`，但这两个方法**未在 `AbstractDataSource` 中声明为抽象方法**。

- `Jk2btDataAdapter` 实现了这两个方法
- `MockDataSource` **未实现**这两个方法 → 调用时会抛 `AttributeError`
- `AKShareDataSource` **未实现**这两个方法 → 调用时会抛 `AttributeError`

这意味着任何通过 `fetcher.py` 使用这两个函数的代码，在使用 MockDataSource 或 AKShareDataSource 时会直接崩溃。

**修复建议**: 在 `AbstractDataSource` 中添加两个 `@abstractmethod` 声明，并在 `MockDataSource` 和 `AKShareDataSource` 中实现（或至少返回空 DataFrame + warning）。

#### 2. `Jk2btDataAdapter` 日期参数类型与 AbstractDataSource 不一致

**严重程度**: P0（类型不兼容）  
**涉及文件**: `data/abstract_data_source.py`, `data/jk2bt_data_adapter.py`

**问题描述**: `AbstractDataSource` 中所有日期参数使用 `Optional[str]` 类型，但 `Jk2btDataAdapter` 中所有日期参数使用 `Optional[datetime]` 类型。

具体差异：
- `AbstractDataSource.get_stock_daily`: `start_date: Optional[str]`
- `Jk2btDataAdapter.get_stock_daily`: `start_date: Optional[datetime]`

而 `fetcher.py` 通过 `normalize_date()` 将 `datetime` 转为 `str` 后传递。这意味着：
- `Jk2btDataAdapter` 的签名声明它期望 `datetime` 对象，但实际调用方传递的是 `str`
- 如果调用方直接调用 `Jk2btDataAdapter` 而不通过 `fetcher.py`，行为将不一致

**修复建议**: 统一为 `Optional[str]`，或在 `Jk2btDataAdapter` 内部接受两种类型。

### P1 — 高优先级（非破坏性但需要修复）

#### 3. `get_index_components` 的 `date` 参数签名不一致

**严重程度**: P1  
**涉及文件**: `data/abstract_data_source.py`, `data/fetcher.py`

| 实现 | date 参数 |
|------|----------|
| AbstractDataSource | `date: str`（必需） |
| fetcher.py | `date: Optional[str] = None`（可选） |
| AKShareDataSource | `date: str`（必需，但函数内部未使用） |
| Jk2btDataAdapter | `date: Optional[str] = None`（可选） |

**修复建议**: 如果 `date` 应为可选（取最新日期），应修改 `AbstractDataSource` 签名为 `date: Optional[str] = None`。

#### 4. `get_industry_classification` 的 `symbols` 参数签名不一致

**严重程度**: P1  
**涉及文件**: `data/abstract_data_source.py`, `data/fetcher.py`

- `AbstractDataSource`: `symbols: List[str]`（必需）
- `fetcher.py`: `symbols: Optional[List[str]] = None`（可选，文档说传 None 返回全部）

**修复建议**: 修改 `AbstractDataSource` 签名为 `symbols: Optional[List[str]] = None`。

#### 5. `get_dividend` 返回值列名契约不一致

**严重程度**: P1  
**涉及文件**: `data/abstract_data_source.py`, `data/fetcher.py`, `data/akshare_adapter.py`

- `AbstractDataSource` 文档声明返回列: `cash_dividend`, `stock_dividend`, `stock_split`, `ex_date`（ex_date 作为 index）
- `fetcher.py` 文档声明返回列多了: `record_date`, `dividend_yield`（但底层实现并未提供）
- `AKShareDataSource` 使用 `date` 作为 index（使用 `_set_datetime_index` 处理后设为 `date` 列的 index）

**修复建议**: 统一文档描述，或在 `AbstractDataSource` 中明确定义返回列名规范。

#### 6. `get_index_daily` 返回列不一致

**严重程度**: P1

- `AbstractDataSource` 文档声明: `open, high, low, close, volume, amount`
- `fetcher.py` 文档声明: 以上 + `change_pct`
- `MockDataSource`: 包含 `change_pct`
- `AKShareDataSource`: **不包含** `change_pct`

**修复建议**: 统一文档，确保所有实现返回相同的列集合。

#### 7. `get_financial` 返回列名语言不一致

**严重程度**: P1

- `MockDataSource.get_financial` 返回中文列名（如 `营业收入`, `营业成本`）
- `AKShareDataSource.get_financial` 返回原始中文列名，同时添加英文别名（如 `net_profit`, `operating_revenue`）
- `AbstractDataSource` 文档未明确定义返回列名语言

**修复建议**: 在 `AbstractDataSource` 文档中明确声明返回列名语言（推荐英文），并统一所有实现。

### P2 — 中优先级（改进建议）

#### 8. `fetcher.py` 中 `get_market_spot` 参数契约不一致

- `AbstractDataSource.get_market_spot(self, date: str)` — date 必需
- `fetcher.py.get_market_spot(date: Optional[str] = None)` — date 可选
- `AKShareDataSource` 实现了但完全忽略了 `date` 参数

**修复建议**: 统一 `date` 参数为 `Optional[str] = None`。

#### 9. `get_analyst_forecast` 在 AKShareDataSource 中的实现质量问题

AKShare 的 `get_analyst_forecast` 将所有行的 index 设为 `pd.Timestamp.today()`，这不符合 `AbstractDataSource` 文档中要求的 "DatetimeIndex，index 为预测发布日期" 的语义。

**修复建议**: 使用更有意义的 index（如预测更新时间或预测年度）。

#### 10. 错误处理策略不统一

- `AKShareDataSource`: 所有方法捕获 `Exception` 返回空 `DataFrame()`，日志记录错误分类
- `MockDataSource`: 无异常捕获，错误直接向上抛出
- `Jk2btDataAdapter`: 捕获 `Exception` 返回空 `DataFrame()` 并发 warning

**建议**: 为所有实现定义统一的错误处理契约（如：返回空 DataFrame + 日志记录）。

#### 11. 缺少公开 API 参数校验

所有数据源实现均**不对输入参数进行校验**（如 symbol 格式、日期格式、count 范围）。无效输入会导致各种难以理解的底层异常。

**修复建议**: 在 `AbstractDataSource` 基类中提供参数校验辅助方法，或在各实现的关键入口处添加校验。

---

## 三、类型注解问题列表

| # | 文件 | 行号 | 问题 | 严重程度 |
|---|------|------|------|----------|
| 1 | `data/abstract_data_source.py` | 多处 | `get_stock_daily` 等方法的 `start_date`/`end_date` 使用 `Optional[str]`，但 `Jk2btDataAdapter` 使用 `Optional[datetime]` | P0 |
| 2 | `data/abstract_data_source.py` | 缺少 | 缺少 `get_ah_premium` 和 `get_limit_list` 的抽象方法声明 | P0 |
| 3 | `data/fetcher.py` | 370 | `get_index_components` 的 `date: Optional[str] = None` 与基类 `date: str` 不一致 | P1 |
| 4 | `data/fetcher.py` | 445 | `get_industry_classification` 的 `symbols: Optional[List[str]]` 与基类 `symbols: List[str]` 不一致 | P1 |
| 5 | `data/fetcher.py` | 495 | `get_market_spot` 的 `date: Optional[str]` 与基类 `date: str` 不一致 | P2 |
| 6 | `factors/base.py` | 119 | `compute_batch` 返回类型标注为 `pd.DataFrame`，但某些情况下可能返回空 DataFrame | 低 |
| 7 | `factors/base.py` | 223 | `data_source` property 缺少返回类型注解 | 低 |
| 8 | `data/akshare_adapter.py` | 92-96 | `_require_available()` 方法声明抛出 RuntimeError 但类型注解未标注 `-> None` | 低 |

---

## 四、最近 Commit 中的 API 变更分析

通过审查最近 10 次 commit，发现以下 API 相关变更：

1. **`FactorCacheManager.put()` — 内部方法重命名**（commit 2a61b42）
   - `self.store._date_dir(date)` → `self.store.get_date_dir(date)`
   - 将私有方法 `_date_dir` 公开为 `get_date_dir`
   - **兼容性**: 向后兼容（新方法名公开化，旧方法名保留）

2. **`CachedFactorAPI` — 移除内部函数，改用公共模块**（commit 2a61b42）
   - 移除了 `_winsorize_series` 和 `_standardize_series` 内部函数
   - 改为从 `factors/preprocess` 导入 `winsorize_series` 和 `standardize_series`
   - **兼容性**: 内部变更，不影响外部 API

3. **`FetchMixin.fetch_ohlcv_batch` — 改用批量 API**（commit 2a61b42）
   - 从循环调用 `get_ohlcv` 改为调用 `get_stock_daily_batch`
   - **兼容性**: 向后兼容（返回类型相同）

4. **`ExpressionFactor` — 移除 `pd` 从表达式上下文**（commit 2a61b42）
   - 从 `_build_context` 中移除了 `pd`（pandas）的暴露
   - **兼容性**: 向后兼容，但依赖表达式中使用 `pd.xxx()` 的用户会受到影响

5. **`factors/financials.py` — `__all__` 移至文件末尾**（commit 2a61b42）
   - 移除了重复定义的 `_calc_ttm` 函数
   - **兼容性**: 向后兼容

6. **`style_quality.py` / `financials.py` — 移除 try-except 包装**（commit 2a61b42）
   - 多处将 `try: data_source.get_valuation(...) except: return` 改为直接检查 `df.empty`
   - **兼容性**: 行为一致，但错误传播路径变化（之前静默吞掉异常，现在异常会传播到调用方再被处理）

---

## 五、修复优先级和建议

| 优先级 | 问题 | 修复方案 | 工作量 |
|--------|------|----------|--------|
| **P0** | `get_ah_premium` / `get_limit_list` 未在 AbstractDataSource 中声明 | 在 `AbstractDataSource` 添加 `@abstractmethod`，在 `MockDataSource` 和 `AKShareDataSource` 中实现 | 1-2h |
| **P0** | `Jk2btDataAdapter` 日期参数类型为 `datetime` 而非 `str` | 统一为 `Optional[str]`，或在方法内同时接受两种类型 | 1h |
| **P1** | `get_index_components` date 参数不一致 | 修改 `AbstractDataSource` 为 `Optional[str] = None` | 30min |
| **P1** | `get_industry_classification` symbols 参数不一致 | 修改 `AbstractDataSource` 为 `Optional[List[str]] = None` | 30min |
| **P1** | `get_dividend` / `get_index_daily` 返回列不一致 | 统一文档描述或实现 | 2h |
| **P2** | `get_market_spot` date 参数不一致 | 修改 `AbstractDataSource` 为 `Optional[str] = None` | 15min |
| **P2** | 错误处理策略不统一 | 制定错误处理规范文档 | 4h |
| **P2** | 缺少参数校验 | 添加 `@validate_params` 装饰器 | 4h |

---

## 六、总结

本次审计发现了 **2 个 P0 级破坏性变更**、**5 个 P1 级高优先级问题**和 **4 个 P2 级改进建议**。核心风险在于：

1. `fetcher.py` 中引用了 `AbstractDataSource` 中不存在的方法（`get_ah_premium`、`get_limit_list`），导致 MockDataSource 和 AKShareDataSource 用户会遇到 `AttributeError`
2. 多个方法的参数签名在抽象层和实现层之间不一致，降低了类型安全性

建议优先修复 P0 问题，确保所有数据源实现完整遵循 `AbstractDataSource` 契约。
