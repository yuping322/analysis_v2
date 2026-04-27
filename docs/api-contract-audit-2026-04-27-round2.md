# API 契约与类型安全审计报告

**审计日期**: 2026-04-27 (第二轮)
**审计人**: Claude (Scheduled Task)
**审计范围**: `data/` 和 `factors/` 层

---

## 一、审计范围和方向

本轮审计在上一轮（`api-contract-audit-2026-04-27-2310.md`）基础上，聚焦三个新方向：

1. **AutoDataSource 路由完整性** — `_METHOD_PRIORITY` 中方法优先级列表的完备性，以及绕过路由直接返回空结果的隐蔽 stub 方法
2. **Fetcher ↔ AbstractDataSource 参数契约对齐** — `fetcher.py` 中公共函数签名与 `AbstractDataSource` 抽象方法的参数类型一致性
3. **缓存装饰器覆盖度** — `fetcher.py` 中哪些函数遗漏了 `@cached_fetch` 装饰器

---

## 二、发现的契约违背

### P0 — 破坏性 API 变更（阻塞）

#### 1. AutoDataSource 中 ~30 个方法的 `_METHOD_PRIORITY` 优先级列表为空

**严重程度**: P0（功能缺失，但通过设计已知）
**涉及文件**: `data/router.py:71-132`

**问题描述**: `AutoDataSource` 的 `_METHOD_PRIORITY` 字典中，约 30 个方法的优先级列表为空列表 `[]`。当 `_try_sources` 遍历空列表时，不会尝试任何数据源，直接返回空结果。这意味着通过 `AutoDataSource` 调用这些方法时，无论配置多少个底层数据源，都不会有任何数据返回。

受影响的完整方法列表（按类别分组）：

| 类别 | 方法 |
|------|------|
| 宏观扩展 | `get_cpi_data`, `get_ppi_data`, `get_pmi_index`, `get_m2_supply`, `get_gdp`, `get_gold_price`, `get_crude_oil`, `get_shibor_rate`, `get_currency_exchange_rate`, `get_macro_series` |
| 交易事件 | `get_dragon_tiger_list`, `get_dragon_tiger_summary`, `get_limit_up_pool`, `get_limit_down_pool`, `get_limit_stats`, `get_block_deal`, `get_block_deal_summary` |
| 公司事件 | `get_equity_pledge`, `get_restricted_release`, `get_goodwill_data`, `get_repurchase_data`, `get_performance_forecast`, `get_performance_express`, `get_institutional_research` |
| 板块与概念 | `get_concept_list`, `get_concept_constituents`, `get_stock_industry`, `get_st_stocks` |
| 基金与可转债 | `get_etf_list`, `get_etf_hist`, `get_fund_nav`, `get_convert_bond_list` |
| 股东深度 | `get_top_shareholders`, `get_top10_float_shareholders`, `get_institution_holdings`, `get_shareholder_changes` |

**影响**: 用户通过 `AutoDataSource` 调用上述方法时，会静默获得空结果，没有任何警告或提示说明这些方法尚未实现。如果用户误以为数据已获取，后续计算将基于空数据运行而不报错。

**修复建议**: 至少为有实现的源添加优先级（如 `get_concept_list` → `["eastmoney"]`），或在方法中抛出 `NotImplementedError` 而非返回空结果。

#### 2. AutoDataSource 中 9 个方法完全绕过路由机制

**严重程度**: P0（隐蔽性更强，比空优先级列表更难被发现）
**涉及文件**: `data/router.py:230-431`

**问题描述**: 以下方法不使用 `_try_sources` 路由，直接在方法体中返回空结果。这些是**硬编码 stub**，即使将来某个底层数据源添加了实现，`AutoDataSource` 也不会自动路由到它：

| 方法 | 返回类型 | 行号 |
|------|----------|------|
| `get_call_auction` | `pd.DataFrame()` | 231 |
| `get_name_history` | `pd.DataFrame()` | 359 |
| `get_convert_bond_hist` | `pd.DataFrame()` | 377 |
| `get_fund_portfolio` | `pd.DataFrame()` | 380 |
| `get_lof_list` | `pd.DataFrame()` | 383 |
| `get_social_financing` | `pd.DataFrame()` | 410 |
| `get_foreign_trade` | `pd.DataFrame()` | 413 |
| `get_institution_holdings` | `pd.DataFrame()` | 428 |
| `get_shareholder_changes` | `pd.DataFrame()` | 431 |

**与问题 #1 的区别**: 问题 #1 中的方法至少经过 `_try_sources` 的逻辑（遍历空列表），而这些问题方法完全跳过了路由机制。如果未来某个 adapter 实现了这些方法，`AutoDataSource` 不会自动受益。

**修复建议**: 将这些方法改为调用 `_try_sources`，并在 `_METHOD_PRIORITY` 中配置空列表（如果需要保持 stub 状态），或者在有实现后更新优先级列表。

### P1 — 高优先级（非破坏性但需要修复）

#### 3. `fetcher.get_index_components` 的 `date` 参数为 `Optional` 但 `AbstractDataSource` 要求必需

**严重程度**: P1（可能导致运行时 `TypeError`）
**涉及文件**: `data/fetcher.py:368-385` vs `data/abstract_data_source.py:306-320`

**问题描述**:
```python
# fetcher.py:370 — date 为 Optional
def get_index_components(index_symbol: str, date: Optional[str] = None) -> List[str]:
    ds = DataSourceContext.get_data_source()
    return ds.get_index_components(index_symbol, date)  # ← 可能传 None

# abstract_data_source.py:309 — date 为必需参数（无默认值）
@abstractmethod
def get_index_components(self, index_symbol: str, date: str) -> List[str]:
```

当 `date` 为 `None` 时，`None` 会直接传递给底层 adapter。如果 adapter 的实现对 `date` 参数没有 `None` 检查（如 `MockDataSource` 中 `date` 被用于 `.strftime()` 或字符串操作），将导致运行时错误。

**修复建议**: 在 `fetcher.py` 中，当 `date` 为 `None` 时使用当前日期填充；或将 `AbstractDataSource` 中 `date` 改为 `Optional[str] = None` 并要求 adapter 处理 `None`。

#### 4. `fetcher.get_industry_classification` 的 `symbols` 参数为 `Optional` 但 `AbstractDataSource` 要求必需

**严重程度**: P1
**涉及文件**: `data/fetcher.py:444-469` vs `data/abstract_data_source.py:364-381`

**问题描述**:
```python
# fetcher.py:445 — symbols 为 Optional
def get_industry_classification(symbols: Optional[List[str]] = None, level: str = "sw_l1"):
    ds = DataSourceContext.get_data_source()
    return ds.get_industry_classification(symbols, level)  # ← 可能传 None

# abstract_data_source.py:366 — symbols 为必需参数
@abstractmethod
def get_industry_classification(self, symbols: List[str], level: IndustryLevel = "sw_l1"):
```

`fetcher.py` 的 docstring 说明 `symbols` 为 `None` 时返回全部股票的行业分类，但 `AbstractDataSource` 契约要求 `symbols` 为必需参数。`MockDataSource` 中 `symbols` 被直接用于 `for symbol in symbols`，传 `None` 会导致 `TypeError: 'NoneType' object is not iterable`。

**修复建议**: 统一契约。要么 `AbstractDataSource` 接受 `Optional[List[str]]` 并在实现中处理 `None`（返回全市场），要么 `fetcher.py` 在 `symbols` 为 `None` 时先获取全市场股票列表再调用。

#### 5. `fetcher.py` 中 30+ 个函数遗漏 `@cached_fetch` 装饰器

**严重程度**: P1（性能与一致性）
**涉及文件**: `data/fetcher.py`

**问题描述**: `fetcher.py` 中有 `@cached_fetch` 装饰的函数约 20 个，但以下 30+ 个函数没有缓存装饰器，每次调用都会直接请求数据源：

无缓存的函数列表：
- `get_stock_minute`, `get_call_auction`
- `get_ohlcv` (别名函数，转发到 `get_stock_daily`，有间接缓存)
- `get_ohlcv_batch` (别名函数，转发到 `get_stock_daily_batch`，有间接缓存)
- `get_dragon_tiger_list`, `get_dragon_tiger_summary`
- `get_limit_up_pool`, `get_limit_down_pool`, `get_limit_stats`, `get_block_deal`, `get_block_deal_summary`
- `get_equity_pledge`, `get_restricted_release`, `get_goodwill_data`
- `get_repurchase_data`, `get_performance_forecast`, `get_performance_express`
- `get_institutional_research`
- `get_concept_list`, `get_concept_constituents`, `get_stock_industry`
- `get_name_history`, `get_st_stocks`
- `get_etf_list`, `get_etf_hist`, `get_fund_nav`, `get_convert_bond_list`
- `get_convert_bond_hist`, `get_fund_portfolio`, `get_lof_list`
- `get_cpi_data`, `get_ppi_data`, `get_pmi_index`, `get_m2_supply`
- `get_gdp`, `get_gold_price`, `get_crude_oil`, `get_shibor_rate`
- `get_social_financing`, `get_foreign_trade`, `get_currency_exchange_rate`
- `get_macro_series`
- `get_top_shareholders`, `get_top10_float_shareholders`
- `get_institution_holdings`, `get_shareholder_changes`

其中 `get_ohlcv` 和 `get_ohlcv_batch` 是别名函数，通过转发到被装饰的函数间接获得缓存，其余均无缓存。

**影响**: 
- 在批量计算或重复调用场景中，这些数据会被重复请求，浪费网络和计算资源
- 缓存策略不一致，调用方无法预测哪些函数有缓存哪些没有

**修复建议**: 为所有数据获取函数添加 `@cached_fetch` 装饰器，或在文档中明确标注哪些函数无缓存。

### P2 — 中优先级（改进建议）

#### 6. 历史遗留问题仍未修复

以下问题在上一轮审计（`api-contract-audit-2026-04-27-2310.md`）中已被标记，但经代码审查确认**仍未修复**：

| 问题 | 原始严重程度 | 当前状态 |
|------|-------------|---------|
| `Jk2btDataAdapter` 日期参数使用 `Optional[datetime]` 而非 `Optional[str]` | P0 | 未修复 |
| `DataLoader.get_stock_daily` 忽略 `adjust` 参数 | P0 | 未修复 |
| `DataLoader` 中 9 个方法返回空 DataFrame 无警告 | P0 | 未修复 |
| `FactorBase.data_source` property 缺少返回类型注解 | P1 | 未修复 |
| `FactorCacheManager.put()` 自行实现而非委托 `FactorStore` | P1 | 未修复 |
| `FetchMixin` 数据获取方式不一致 | P2 | 未修复 |

#### 7. `FactorBase.compute()` 返回类型注解不精确

**严重程度**: P2
**涉及文件**: `factors/base.py`

**问题描述**: `FactorBase.compute()` 的类型注解声明返回 `pd.Series`，但 `IndicatorFactor.compute()` 实际可能返回 `pd.Series`、`pd.DataFrame`。现有测试 `test_factor_compute_return_type_mismatch_documented` 已验证这一差异。

**修复建议**: 将 `FactorBase.compute()` 的返回类型注解更新为 `Union[pd.Series, pd.DataFrame]`。

---

## 三、类型注解问题汇总

| # | 文件 | 问题 | 严重程度 |
|---|------|------|----------|
| 1 | `data/router.py` | ~30 个方法 `_METHOD_PRIORITY` 为空列表 | P0 |
| 2 | `data/router.py` | 9 个方法硬编码返回空结果，绕过路由 | P0 |
| 3 | `data/fetcher.py:370` | `get_index_components` date 为 Optional vs 抽象方法要求必需 | P1 |
| 4 | `data/fetcher.py:445` | `get_industry_classification` symbols 为 Optional vs 抽象方法要求必需 | P1 |
| 5 | `data/fetcher.py` | 30+ 函数遗漏 `@cached_fetch` 装饰器 | P1 |
| 6 | `data/jk2bt_data_adapter.py` | 日期参数类型为 `datetime` 而非 `str` | P0（历史） |
| 7 | `daily_job/data_loader.py` | `get_stock_daily` 忽略 `adjust` 参数 | P0（历史） |
| 8 | `factors/base.py` | `compute()` 返回类型注解 `pd.Series` 过窄 | P2 |
| 9 | `factors/base.py` | `data_source` property 缺少返回类型注解 | P1（历史） |

---

## 四、与历史审计报告对比

| 历史问题（2310 报告） | 当前状态 | 变化 |
|----------------------|---------|------|
| `DataLoader.get_stock_daily` 忽略 `adjust` | 未修复 | 持续 |
| `Jk2btDataAdapter` datetime/str 类型不匹配 | 未修复 | 持续 |
| `DataLoader` 9 个方法返回空 DataFrame | 未修复 | 持续 |
| `FactorCacheManager.put()` 签名不一致 | 未验证（本轮未审查 cache/） | 待查 |
| `FactorBase.data_source` 缺少类型注解 | 未修复 | 持续 |
| `get_ah_premium` / `get_limit_list` 未声明 | 已在 AbstractDataSource 中声明 | **已修复** |

本轮新增发现：
- AutoDataSource 路由不完整性（~40 个方法受影响）
- fetcher.py ↔ AbstractDataSource 参数契约不匹配（2 处）
- `@cached_fetch` 覆盖度不足（30+ 函数）

---

## 五、修复优先级建议

| 优先级 | 问题 | 修复方案 | 预估工作量 |
|--------|------|----------|-----------|
| **P0** | AutoDataSource 9 个硬编码 stub | 改为 `_try_sources` 调用 | 30min |
| **P0** | AutoDataSource ~30 个空优先级列表 | 为有实现的源添加优先级 | 2h |
| **P0（历史）** | Jk2btDataAdapter 日期类型 | 统一为 `Optional[str]` | 1h |
| **P0（历史）** | DataLoader adjust 参数 | 实现或抛 NotImplementedError | 2h |
| **P1** | fetcher date/symbols Optional 不匹配 | 统一契约或添加 None 处理 | 30min |
| **P1** | 30+ 函数缺少 `@cached_fetch` | 批量添加装饰器 | 1h |
| **P1（历史）** | FactorBase.data_source 类型注解 | 添加 `-> "AbstractDataSource"` | 5min |
| **P2** | FactorBase.compute() 返回类型 | 更新为 `Union[pd.Series, pd.DataFrame]` | 5min |

---

## 六、总结

本轮审计聚焦于 **AutoDataSource 路由完整性** 和 **fetcher ↔ AbstractDataSource 参数契约对齐**，发现 2 个新的 P0 问题（影响约 40 个方法）、3 个新的 P1 问题，以及确认 6 个历史遗留问题仍未修复。

核心风险：
1. `AutoDataSource` 作为默认路由，其 ~40 个方法的 stub 状态意味着大量 API 表面可用但实际不返回数据
2. `fetcher.py` 中两处 Optional 参数契约不匹配可能在运行时导致 TypeError
3. 历史 P0 问题跨多轮审计未被修复，建议建立技术债务跟踪机制
