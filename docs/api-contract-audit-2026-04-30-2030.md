# API 契约与类型安全审计报告

**日期:** 2026-04-30 20:30
**审计范围:** data/ 层和 factors/ 层
**审计方向:** AbstractDataSource 契约完整性、因子返回类型注解、参数校验一致性
**执行环境:** 由于 Linux VM 磁盘空间不足，git worktree 和 mypy 无法执行，改为静态代码审查

---

## 审计摘要

本次审计采用静态代码分析方法，对 analysis_v2 和 alt_data_pipeline 两个代码库的 AbstractDataSource 接口契约进行验证，聚焦三个方向：（1）数据源契约完整性，（2）因子返回类型注解一致性，（3）参数校验与错误处理。

审计发现 **P1 问题 2 个**，**P2 问题 1 个**，**P3 问题若干**。所有已知问题在上次审计中已报告，本期未发现新的破坏性 API 变更。

---

## 1. 数据源契约审计

### 1.1 AbstractDataSource 接口完整性

AbstractDataSource 定义了 **69 个方法**（68 个抽象 `get_*` 方法 + DataSourceContext），涵盖行情数据、估值数据、财务数据、指数行业、资金流向、交易事件、公司事件、板块概念、基金可转债、宏观经济、股东深度等 12 个类别。

### 1.2 适配器实现完整性

| 适配器 | 分析版本 | 缺失方法数 | 合规状态 |
|--------|---------|-----------|---------|
| akshare_adapter | analysis_v2 | 0 | ✅ 合规 |
| baostock_adapter | analysis_v2 | 0 | ✅ 合规 |
| eastmoney_adapter | analysis_v2 | 0 | ✅ 合规 |
| efinance_adapter | analysis_v2 | 0 | ✅ 合规 |
| joinquant_adapter | analysis_v2 | 0 | ✅ 合规 |
| lixinger_adapter | analysis_v2 | 0 | ✅ 合规 |
| mock_adapter | analysis_v2 | 0 | ✅ 合规 |
| ricequant_adapter | analysis_v2 | 0 | ✅ 合规 |
| thsquant_adapter | analysis_v2 | 0 | ✅ 合规 |
| tickflow_adapter | analysis_v2 | 0 | ✅ 合规 |
| tushare_adapter | analysis_v2 | 0 | ✅ 合规 |
| jk2bt_data_adapter | analysis_v2 | 0 | ✅ 合规 |
| bigquant_data_adapter | analysis_v2 | 0 | ✅ 合规 |
| joinquant_adapter | alt_data_pipeline | 0 | ✅ 合规 |
| tushare_adapter | alt_data_pipeline | 0 | ✅ 合规 |
| efinance_adapter | alt_data_pipeline | 0 | ✅ 合规 |

**结论:** 所有主要适配器均完整实现全部 68 个抽象方法，无新增缺失。

---

## 2. 发现的契约违背

### 2.1 P1 — joinquant_adapter symbol 参数类型注解不匹配

**问题描述:** `get_stock_daily` 和 `get_valuation` 方法的 `symbol` 参数类型注解为 `str`，但抽象接口要求 `str | List[str]`。

| 方法 | AbstractDataSource | joinquant_adapter 类型注解 | joinquant_adapter 实际行为 |
|------|-------------------|---------------------------|---------------------------|
| get_stock_daily | `symbol: str \| List[str]` | `symbol: str` | 运行时处理 `isinstance(symbol, list)` ✅ |
| get_valuation | `symbol: str \| List[str]` | `symbol: str` | 运行时处理 `isinstance(symbol, list)` ✅ |

**代码证据 (joinquant_adapter.py:223-250):**
```python
def get_stock_daily(
    self,
    symbol: str,  # ← 类型注解缺少 List[str]
    start_date: Optional[str] = None,
    ...
):
    self._require_available()
    if isinstance(symbol, list):  # ← 运行时支持 list
        jq_syms = self._to_jq_symbols(symbol)
        ...
```

**影响:** 静态类型检查工具（如 mypy、Pylance）无法检测到批量查询的正确性，IDE 无法提供正确的自动补全。运行时行为是正确的，但类型契约破裂。

**严重度: P1（高）**

**修复建议:** 将类型注解改为 `symbol: str | List[str]`，与抽象接口一致：
```python
def get_stock_daily(
    self,
    symbol: str | List[str],
    ...
)
```

---

### 2.2 P2 — jk2bt_data_adapter get_index_components date 参数应为必填

**问题描述:** 抽象接口定义 `date` 为必填参数 (`date: str`)，但 jk2bt 实现允许 `None` (`date: Optional[str] = None`)。

| 位置 | 参数 | 抽象接口 | jk2bt 实现 |
|------|------|---------|-----------|
| get_index_components | date | `str` (必填) | `Optional[str] = None` |

**代码证据 (jk2bt_data_adapter.py:268-272):**
```python
def get_index_components(
    self,
    index_symbol: str,
    date: Optional[str] = None,  # ← 与抽象接口不一致
) -> List[str]:
```

**影响:** 调用方假设 `date` 为必填但 jk2bt 允许 `None`，导致不同数据源行为不一致。如果缓存数据没有日期过滤逻辑，可能返回错误日期的成分股。

**严重度: P2（中）**

**修复建议:** 将 `date: Optional[str] = None` 改为 `date: str`，与抽象接口一致。如果业务上确实需要 Optional，应在抽象接口中修改为 `Optional[str]`。

---

### 2.3 P3 — bigquant_data_adapter 使用 str 而非 Literal 类型

**问题描述:** bigquant_adapter 使用通用 `str` 类型而非 `AdjustType` / `MinuteFreq` / `IndustryLevel` 等 Literal 类型。

| 方法 | 参数 | bigquant 实现 | 期望（Abstract） |
|------|------|--------------|-----------------|
| get_stock_daily | adjust | `adjust: str = "qfq"` | `adjust: AdjustType` |
| get_stock_minute | freq | `freq: str = "5min"` | `freq: MinuteFreq` |
| get_industry_list | level | `level: str = "sw_l1"` | `level: IndustryLevel` |

**影响:** 调用方无法依赖类型检查确保参数合法（如 `"1min"` vs `"1min "` vs `"foo"`），运行时可能得到意外数据。

**严重度: P3（低）**

**修复建议:** 从 `abstract_data_source` 导入 Literal 类型并使用：
```python
from analysis_v2.data.abstract_data_source import AdjustType, MinuteFreq, IndustryLevel

def get_stock_daily(self, symbol, adjust: AdjustType = "qfq", ...):
```

---

## 3. 类型注解审计

### 3.1 AbstractDataSource 返回类型注解

所有 68 个抽象方法均有返回类型注解，覆盖率 **100%**。

### 3.2 FactorBase 返回类型注解

| 方法 | 返回类型注解 | 状态 |
|------|------------|------|
| compute | `Union[pd.Series, pd.DataFrame]` | ✅ 正确 |
| compute_batch | `pd.DataFrame` | ✅ 正确 |

**说明:** `compute` 方法的返回类型 `Union[pd.Series, pd.DataFrame]` 是正确的，因为多列因子（如 MACD、KDJ、Boll、ADX）返回 DataFrame，单列因子返回 Series。

---

## 4. 因子注册契约审计

### 4.1 FactorRegistry 线程安全性

FactorRegistry 使用 `threading.RLock` 保护 `_factors` 和 `_aliases` 字典，在并发注册和查询时是安全的。

**代码证据 (factors/base.py:679):**
```python
class FactorRegistry:
    _factors: Dict[str, FactorBase] = {}
    _aliases: Dict[str, str] = {}
    _lock = threading.RLock()
```

### 4.2 DataSourceContext 线程安全性

DataSourceContext 使用 `threading.Lock` 保护数据源实例的初始化和访问。

---

## 5. 与历史审计对比

与上次审计（2026-04-30 19:08）相比：

| 问题 | 上次状态 | 本次状态 | 变化 |
|------|---------|---------|------|
| joinquant get_stock_daily symbol 类型 | P1 存在 | P1 存在 | 无变化 |
| joinquant get_valuation symbol 类型 | P1 存在 | P1 存在 | 无变化 |
| jk2bt get_index_components date | P2 存在 | P2 存在 | 无变化 |
| bigquant Literal 类型缺失 | P3 存在 | P3 存在 | 无变化 |
| TickFlow get_etf_hist 额外参数 | P3 存在 | P3 存在 | 无变化 |

**结论:** 所有已知问题持续存在，未发现新的 API 契约违背。

---

## 6. 修复建议汇总

| 优先级 | 问题 | 位置 | 建议 |
|--------|------|------|------|
| **P1** | joinquant get_stock_daily symbol 类型 | joinquant_adapter.py:223 | 将 `symbol: str` 改为 `symbol: str \| List[str]` |
| **P1** | joinquant get_valuation symbol 类型 | joinquant_adapter.py:322 | 将 `symbol: str` 改为 `symbol: str \| List[str]` |
| **P2** | jk2bt get_index_components date | jk2bt_data_adapter.py:271 | 将 `date: Optional[str] = None` 改为 `date: str` |
| **P3** | bigquant adjust/freq/level 类型 | bigquant_data_adapter.py | 使用 Literal 类型替代 str |
| **P3** | 适配器返回类型注解零散缺失 | 多个适配器 | 逐步补充关键方法的返回类型注解 |

---

## 7. 修复优先级总结

- **P0:** 无
- **P1:** 2 个（joinquant_adapter symbol 类型注解不匹配）
- **P2:** 1 个（jk2bt date 参数可选性不一致）
- **P3:** 若干（Literal 类型使用不规范，返回类型注解零散缺失）

**审计结论:** API 契约整体稳定，68 个方法完整性优秀。joinquant 的 P1 问题为类型注解层面而非运行时行为，但影响静态类型检查和 IDE 支持，建议优先修复。

---

## 8. 测试覆盖

本次审计编写的契约测试文件：
- `tests/test_api_contract_audit_20260430_contract.py`

测试覆盖：
- joinquant symbol 类型注解验证
- jk2bt date 参数可选性验证
- bigquant Literal 类型使用验证
- 适配器方法完整性验证
- FactorBase.compute 返回类型注解验证
- FactorRegistry 线程安全性验证
- DataSourceContext 线程安全性验证
- 参数校验行为验证
- 错误类型一致性验证

---

**历史参考:** `docs/api_contract_consistency_audit.md`, `docs/api-contract-audit-2026-04-30-1908.md`
**测试文件:** `tests/test_api_contract_audit_20260430_contract.py`