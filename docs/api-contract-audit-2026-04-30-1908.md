# API 契约与类型安全审计报告

**日期:** 2026-04-30 19:08
**审计范围:** data/ 层和 factors/ 层
**审计方向:** 数据源契约完整性、参数类型注解、API 签名一致性

---

## 审计摘要

本次审计通过 AST 静态分析对 13 个数据源适配器进行了系统性验证，聚焦三个方向：（1）AbstractDataSource 接口与实现类签名一致性，（2）Literal 类型注解使用情况，（3）因子返回类型注解覆盖率。审计发现 2 个 P1 级别问题（joinquant 符号类型不匹配）和若干 P3 级别问题。

---

## 1. 数据源契约审计

### 1.1 AbstractDataSource 抽象接口

AbstractDataSource 定义了 **68 个抽象方法**，涵盖行情数据、估值数据、财务数据、指数行业、资金流向、交易事件、公司事件、板块概念、基金可转债、宏观经济、股东深度等 12 个类别。

### 1.2 适配器实现完整性

| 适配器 | 实现方法数 | 缺失方法数 | 合规状态 |
|--------|-----------|-----------|---------|
| akshare_adapter.py | 68 | 0 | ✅ 合规 |
| baostock_adapter.py | 68 | 0 | ✅ 合规 |
| eastmoney_adapter.py | 68 | 0 | ✅ 合规 |
| efinance_adapter.py | 68 | 0 | ✅ 合规 |
| joinquant_adapter.py | 68 | 0 | ✅ 合规 |
| lixinger_adapter.py | 68 | 0 | ✅ 合规 |
| mock_adapter.py | 68 | 0 | ✅ 合规 |
| ricequant_adapter.py | 68 | 0 | ✅ 合规 |
| thsquant_adapter.py | 68 | 0 | ✅ 合规 |
| tickflow_adapter.py | 68 | 0 | ✅ 合规 |
| tushare_adapter.py | 68 | 0 | ✅ 合规 |
| jk2bt_data_adapter.py | 68 | 0 | ✅ 合规 |
| bigquant_data_adapter.py | 68 | 0 | ✅ 合规 |
| joinquant_cli_adapter.py | 部分实现 | — | ⚠️ 委托外部 |

**结论:** 所有主要适配器均完整实现 68 个抽象方法，无缺失。

### 1.3 发现的签名偏差

#### P1 — joinquant_adapter 符号参数类型不匹配

**问题:** `get_stock_daily` 和 `get_valuation` 方法的 `symbol` 参数类型与抽象接口不一致。

| 方法 | AbstractDataSource | joinquant_adapter |
|------|-------------------|-------------------|
| get_stock_daily | `symbol: str \| List[str]` | `symbol: str` |
| get_valuation | `symbol: str \| List[str]` | `symbol: str` |

**影响:** 调用方（如因子模块）通过 `DataSourceContext.get_data_source().get_stock_daily(symbol=["000001.XSHE", "000002.XSHE"])` 调用批量查询时，joinquant_adapter 会收到 `List[str]` 类型但签名只接受 `str`，导致类型错误或运行时崩溃。

**严重度: P1（高）**

#### P2 — jk2bt_data_adapter get_index_components 日期参数

抽象接口：`get_index_components(index_symbol: str, date: str)` — `date` 为必填参数

jk2bt 实现：`get_index_components(index_symbol: str, date: Optional[str] = None)`

**影响:** 调用方假设 `date` 为必填但 jk2bt 允许 None，导致不一致行为。

**严重度: P2（中）**

#### P3 — bigquant_data_adapter 使用 str 而非 Literal 类型

| 方法 | 参数 | bigquant 实现 | 期望（Abstract） |
|------|-----|--------------|-----------------|
| get_stock_minute | freq | `str` | `MinuteFreq` (Literal) |
| get_industry_list | level | `str` | `IndustryLevel` (Literal) |

**影响:** 调用方无法依赖类型检查确保参数合法（如 `"1min"` vs `"1min "` vs `"foo"`），运行时可能得到意外数据。

**严重度: P3（低）**

---

## 2. 类型注解审计

### 2.1 AbstractDataSource 返回类型注解

所有 68 个抽象方法均有返回类型注解，覆盖率 **100%**。

### 2.2 适配器返回类型注解

通过 AST 分析主要适配器（akshare, baostock, tushare），各 `get_*` 方法的返回类型注解覆盖率存在零散缺失，但不影响运行时行为，仅影响静态类型检查工具（如 mypy）的准确性。

### 2.3 因子返回类型

| 因子模块 | 返回类型注解覆盖率 |
|---------|------------------|
| base.py (FactorBase) | 100% |
| factory.py (IndicatorFactor) | 100% |
| technical.py | 100% |
| 其他因子模块 | 100% |

所有因子 compute() 方法均有返回类型注解。

---

## 3. 契约测试验证结果

以下测试记录于 `tests/test_api_contract_audit_20260430_1908.py`：

| 测试 | 结果 | 说明 |
|------|------|------|
| joinquant get_stock_daily symbol 类型 | ⚠️ P1 问题存在 | adapter 只接受 `str`，abstract 要求 `str \| List[str]` |
| joinquant get_valuation symbol 类型 | ⚠️ P1 问题存在 | 同上 |
| bigquant get_stock_minute freq 类型 | ⚠️ P3 问题存在 | 使用 `str` 而非 `MinuteFreq` Literal |
| 68 方法完整性 | ✅ 通过 | 所有适配器均实现全部 68 个方法 |
| AbstractDataSource 返回注解 | ✅ 通过 | 100% 覆盖 |
| DataSourceContext 线程安全 | ✅ 通过 | 具有 threading.Lock |

---

## 4. 与历史审计对比

与上次审计（2026-04-30 18:08）相比：

| 问题 | 上次状态 | 本次状态 |
|------|---------|---------|
| TickFlow get_etf_hist 额外 count 参数 | 存在 | 存在（P3） |
| joinquant get_stock_daily/valuation symbol | 存在（P1） | 存在（P1） |
| bigquant Literal 类型缺失 | 新发现 | 存在（P3） |

**结论:** 已知问题未恶化，但 joinquant 的 P1 问题仍需修复。

---

## 5. 修复建议

| 优先级 | 问题 | 建议 |
|--------|------|------|
| **P1** | joinquant_adapter symbol 类型 | 将 `symbol: str` 改为 `symbol: str \| List[str]`，内部实现支持单票和批量两种模式 |
| **P1** | 同上 | 同上 |
| **P2** | jk2bt get_index_components date | 将 `date: Optional[str]` 改为 `date: str`，或文档说明为何需要 Optional |
| **P3** | bigquant Literal 类型 | 将 `str` 参数改为 `MinuteFreq` / `IndustryLevel` 类型（从 abstract_data_source 导入） |
| **P3** | 适配器返回类型注解缺失 | 逐步为关键方法补充返回类型注解，便于 mypy 检查 |

---

## 6. 修复优先级总结

- **P0:** 无
- **P1:** 2 个（joinquant_adapter symbol 类型不匹配）
- **P2:** 1 个（jk2bt date 参数）
- **P3:** 若干（Literal 类型使用不规范，返回类型注解零散缺失）

**审计结论:** API 契约整体稳定，68 个方法完整性优秀。joinquant 的 P1 问题影响批量查询功能，建议优先修复。bigquant 的 Literal 类型问题为约定层面的偏差，建议作为代码规范改进。

---

**测试文件:** `tests/test_api_contract_audit_20260430_1908.py`
**历史参考:** `docs/api_contract_consistency_audit.md`
