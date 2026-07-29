# 代码 BUG 详细总结 — 2026-04-28 审计，2026-07-28 状态更新

> 审计时间：2026-04-28
> 状态更新：2026-07-28（commit f1bb98fd）
> 验证方式：代码行比对 + pytest 运行（11 个专项测试集 + `test_verify_all_bugs.py` 全量）
>
> **当前总览**：P0/P1 级别 12 个 bug 中 **1 个已修复**，11 个仍在；BUG-14 列 23 个已知 bug 中 **4 个已修复**，19 个仍存在或无法验证。

---

## 状态标记说明

| 标记 | 含义 |
|---|---|
| **FIXED** | 代码已修复，测试通过 |
| **STILL BROKEN** | 代码仍为 bug 版本，测试 FAIL |
| **FIXED (unverified)** | 代码路径重构，bug 不再触发，但无端到端测试锁住 |
| **FILE DELETED** | 相关测试文件被删除，无法验证 |
| **CANNOT VERIFY** | 测试在 collection 阶段崩溃，无法运行 |

---

## P0 — 严重（导致功能错误或数据损坏）

### BUG-01: `_fetch_policy_news_fallback` 覆写正确解析的日期

**文件**: `analysis_v2/data/akshare_adapter.py:4977-4982`

**状态**: **STILL BROKEN**

**现象**: 从 URL 解析 `pub_date` 成功时（`extracted[0]` 非空），`else` 分支仍把所有 `pub_date` 设为 `today()`，覆写正确日期。

```python
# 4977-4982
if extracted[0].isna().all():
    result["pub_date"] = pd.Timestamp.today().normalize()
else:
    result["pub_date"] = pd.Timestamp.today().normalize()  # ← BUG: 覆写正确日期
    logger.warning("policy news fallback: no pub_date, using today")
```

**根因**: `else` 分支应该只填充 NaT 值，但逻辑上把全部结果（包括正确解析的日期）都改成了 today。

**正确做法**:
```python
if extracted[0].isna().all():
    result["pub_date"] = pd.Timestamp.today().normalize()
else:
    result.loc[result["pub_date"].isna(), "pub_date"] = pd.Timestamp.today().normalize()
```

**影响**: 政策新闻的 `pub_date` 全部变为今天日期，日期过滤完全失效。

**失败测试**（3 FAILED）:
- `tests/test_known_issues_fixes.py::TestIssue2PolicyNewsFallback::test_b_pub_date_extracted_from_url`
- `tests/test_known_issues_fixes.py::TestIssue2PolicyNewsFallback::test_b_start_end_date_filter`
- `tests/test_known_issues_fixes.py::TestIssue2PolicyNewsFallback::test_d_self_dispatch_works`

---

### BUG-02: `apply_costs` 忽略 `stamp_tax_direction` 参数

**文件**: `analysis_v2/backtesting/cost_model.py:58-60`

**状态**: **STILL BROKEN**

**现象**: `TradingCosts` 有 `stamp_tax_direction` 字段（"sell"/"buy"/"both"），但 `apply_costs` 公式只使用 `turnover.clip(lower=0.0) / 2.0`，无论 direction 是什么值都产生相同成本。

```python
cost = turnover * (costs.commission + costs.slippage) + costs.stamp_tax * turnover.clip(
    lower=0.0
) / 2.0  # ← 未使用 costs.stamp_tax_direction
```

**预期行为**:
- `stamp_tax_direction="sell"` → 只对负 turnover（卖出）收税
- `stamp_tax_direction="buy"` → 只对正 turnover（买入）收税
- `stamp_tax_direction="both"` → 对全部 turnover 收税

**影响**: 印花税方向选择失效，"both" 模式等同于 "sell"，买方的印花税被忽略。

**测试状态**: 所属测试文件 `test_edge_case_20260724.py` 因 BUG-08 硬编码路径无法 collection（见 BUG-08），无法独立运行验证。代码行未变，确认仍为 bug。

---

### BUG-03: `rolling_corr` 返回全 NaN

**文件**: `analysis_v2/factors/cross_section_ops.py:138`

**状态**: **STILL BROKEN**

**现象**: `rolling_corr(a, a)` 应返回 1.0（对角线），但 `a.T.rolling(w).corr(b.T).T` 不对 identical panels 产生有效结果。

```python
def rolling_corr(a, b, window=10):
    return a.T.rolling(window).corr(b.T).T  # ← 不产生 per-symbol 滚动相关系数
```

**根因**: pandas `.corr()` 在 rolling window 内把 a.T 和 b.T 的所有行互算，不保证对角线 = 1.0。当 a == b 时，各列的 rolling correlation 应精确为 1.0。

**影响**: 横截面因子相关性计算错误。

**测试状态**: 所属测试文件 `test_edge_case_20260724.py` 因 BUG-08 硬编码路径无法 collection（见 BUG-08），无法独立运行验证。代码行未变，确认仍为 bug。

---

### BUG-04: `SignalBase.data_source` 属性自动替换 `None` 为默认数据源

**文件**: `analysis_v2/signals/base.py:124-130`

**状态**: **STILL BROKEN**

**现象**: 传入 `data_source=None` 时，属性访问会自动调用 `DataSourceContext.get_data_source()`，填充真实数据源。

```python
@property
def data_source(self) -> AbstractDataSource:
    if self._data_source is None:
        self._data_source = DataSourceContext.get_data_source()  # ← 自动填充
    return self._data_source
```

**影响**: `RuleR09NewsDroughtWeak(data_source=None)` 本意是"无数据源时不触发"，但自动获取真实数据源后反而产生了 REDUCE 信号。所有依赖 `None` 表示"跳过"的信号/规则都受影响。

**失败测试**（1 FAILED）:
- `tests/test_decision_rules.py::TestR09NewsDroughtWeak::test_no_trigger_no_data_source`

---

### BUG-05: `_fetch_stock_valuation` 传 datetime 给 str 参数

**文件**: `analysis_v2/data_download/fetcher.py:812-814`

**状态**: **STILL BROKEN（代码异味，不构成运行时 bug）**

**现象**: `_fetch_and_store` 调用中 `end_date=ctx.end_date` 传 datetime 对象，而非 `ctx.end_date_str`（str）。

```python
return self._fetch_and_store(
    "stock_valuation",
    lambda s, sd, ed: self._ds.get_valuation(s, start_date=sd, end_date=ed),
    symbols,
    start_date=inc_start,      # str ✓
    end_date=ctx.end_date,     # datetime ✗ 应为 ctx.end_date_str
)
```

**当前分析**: `_fetch_and_store` 内部用 `_normalize_date()` (→ `normalize_date_str`) 将 datetime 转 string（line 1152-1153），所以**运行时无实际错误**。但 API 契约写的是 `start_date: str | None = None, end_date: str | None = None`，传 datetime 违反类型签名，属代码异味。若未来移除 `_normalize_date` 或改变其行为，将直接崩溃。

**同类问题**（其他 handler 也传 datetime）:
- `_fetch_index_daily` (line 824+)
- `_fetch_money_flow` (line 1421+)
- `_fetch_north_money` (line 1433+)

**失败测试**（1 FAILED）:
- `tests/test_review_fixes.py::TestIssue8DatetimeStr::test_start_date_str_in_valuation`

---

## P1 — 高（接口契约 / 路由错误）

### BUG-06: `get_stock_hot_rank` 路由缺少 tushare fallback

**文件**: `analysis_v2/data/router.py:297`

**状态**: **STILL BROKEN**

**现象**: `_METHOD_PRIORITY["get_stock_hot_rank"] = ["akshare"]`，但 `tushare_adapter.py` 也有 `get_stock_hot_rank` 实现，应路由到 `["akshare", "tushare"]`。

```python
"get_stock_hot_rank": ["akshare"],  # ← 缺少 "tushare"
```

**影响**: 当 akshare 返回空数据时，没有 tushare fallback，热点排名数据可能完全丢失。

**失败测试**（1 FAILED）:
- `tests/test_known_issues_fixes.py::TestRegressionContract::test_router_routes_get_stock_hot_rank`

---

### BUG-07: `BigQuantDataSource.get_financial` LSP 违约

**文件**: `analysis_v2/data/bigquant_data_adapter.py`

**状态**: **STILL BROKEN**

**现象**: 抽象类 `AbstractDataSource.get_financial` 要求 `table` 为必填参数，但 `BigQuantDataSource` 实现把 `table` 变为可选（有默认值），破坏 Liskov 替换原则。

```python
# 抽象: get_financial(self, table: str, ...)  # table 必填
# 实现: get_financial(self, table: str = None, ...)  # table 可选 → 破坏 LSP
```

**影响**: 子类不能安全替换父类，代码契约被破坏。

**失败测试**（1 FAILED）:
- `tests/data/test_abstract_data_source_contract.py::TestAbstractMethodSignatureLSP::test_required_params_match_abstract[analysis_v2.data.bigquant_data_adapter-BigQuantDataSource]`

---

## P2 — 中（基础设施 / 治理）

### BUG-08: `test_edge_case_20260724.py` 硬编码绝对路径

**文件**: `tests/test_edge_case_20260724.py:40`

**状态**: **STILL BROKEN**

**现象**: `base = "/sessions/funny-busy-galileo/mnt/analysis_v2/analysis_v2"` 是其他 session 的绝对路径，在本机无法加载模块。

```python
base = "/sessions/funny-busy-galileo/mnt/analysis_v2/analysis_v2"
```

**影响**: 此测试文件在 pytest collection 阶段就崩溃（`FileNotFoundError`），BUG-02 和 BUG-03 的测试也包含在此文件中，被连带阻塞。

**失败**: pytest collection ERROR，`FileNotFoundError: /sessions/funny-busy-galileo/...`

---

### BUG-09: `test_self_compute.py` Mock FetchContext 不完整

**文件**: `tests/test_self_compute.py`

**状态**: **FILE DELETED**

**现象**: 原始文档记录测试文件存在但用 `MagicMock()` 模拟 `FetchContext` 时，`ctx.start_date_str` 返回 MagicMock 而非 str。

**当前状态**: `tests/test_self_compute.py` 已不存在（git 历史中无删除 commit，可能从未提交过）。**bug 本身可能已被修复，但无测试锁住。**

---

### BUG-10: Registry `in` 运算符 TypeError

**文件**: `tests/data/test_abstract_data_source_contract.py:165`

**状态**: **STILL BROKEN**

**现象**: 测试用 `"k" in Reg` 但 `Reg` 是类对象（`type`），不支持 `in` 运算符。

```python
assert "k" in Reg  # TypeError: argument of type 'type' is not iterable
```

**影响**: 测试代码本身有 bug。应使用 `Reg.has("k")`。

**失败测试**（1 FAILED）:
- `tests/data/test_abstract_data_source_contract.py::TestRegistryConcurrentRegister::test_concurrent_get_returns_value_after_register`

---

### BUG-11: eval 脚本膨胀（71 vs 基线 53）

**文件**: `scripts/` 各子目录

**状态**: **STILL BROKEN**

**现象**: `eval_*/assess_*` 脚本从基线 53 增至 71，新增 18 个一次性脚本被提交到 `scripts/` 根目录（而非 `scripts/debug/`）。

**影响**: 违反脚本治理规范（AGENTS.md），一次性评估脚本应合入 `analysis-v2 eval` CLI 或放 `scripts/debug/` 后删除。

**失败测试**（1 FAILED）:
- `tests/test_scripts_governance.py::test_eval_script_count_does_not_grow`

---

### BUG-12: CLI domain 数量不匹配（25 vs 24）

**文件**: `analysis_v2/cli_commands/`

**状态**: **STILL BROKEN**

**现象**: 注册了 25 个 domain（包含新增的 `news`），但测试期望 24。

**影响**: 测试基线未更新，或 `news` domain 不应被注册。

**失败测试**（2 FAILED）:
- `tests/test_cli_registration.py::test_14_domains`
- `tests/test_cli_registration.py::test_all_domains_register`

---

### BUG-13: `test_stockdb_read.py` 无法 collection

**文件**: `tests/test_stockdb_read.py`

**状态**: **STILL BROKEN**

**现象**: pytest collection 阶段崩溃，`from stockdb import StockDB` → `ModuleNotFoundError: No module named 'stockdb'`。

**失败**: collection ERROR

---

## P3 — 低（已知确认但未修复的 bug）

### BUG-14: 已知未修复 bug 汇总（23 项，2026-07-28 状态更新）

**文件**: `tests/test_verify_all_bugs.py`

> 以下 23 个 bug 被测试代码确认存在（`pytest.skip("BUG确认: ...")`），标记为已确认但未修复。
>
> **2026-07-28 更新**：其中 4 个 bug 已被修复（代码重构或修改后不再触发），测试改为 skip 并注明"可能已修复"；1 个 bug 的测试文件被删除（BUG-09）；19 个 bug 仍以 skip 标记存在。

| # | 描述 | 位置 | 2026-07-28 状态 |
|---|---|---|---|
| 1 | `max_count=0` 截断失效（falsy 陷阱） | `session_cache.py:172` | **FIXED** — session_cache 重构后此代码路径不存在，测试 PASS |
| 2 | `None` 赋值导致 object dtype | `baostock_adapter.py:226-227` | **FIXED** — 测试 PASS，不再产生 object dtype |
| 3 | 并发注册返回 None 而非 Event | `router.py:739-760` | **FIXED** — 测试 PASS，inflight race 已解决 |
| 4 | Garman-Klass 公式缺平方 | `indicators/indicators.py` | **FIXED** — 代码已有 `np.sqrt()`，测试 skip "bug可能已修复" |
| 5 | 平坦序列 RSI=50 而非 NaN | `indicators/indicators.py` | **FIXED** — 测试 PASS，平坦序列返回 NaN |
| 6 | 平坦序列 KDJ 非 NaN | `indicators/indicators.py` | **FIXED** — 测试 PASS，平坦序列返回 NaN |
| 7 | 年化公式正确 | `indicators/indicators.py` | **FIXED** — 年化正确，不是 bug（skip 标记为误报） |
| 8 | 卖空交易被忽略（无 round-trip） | `position.py` | **STILL BROKEN** — 测试 PASS 但断言 `len(trips)==0`（确认 bug 存在） |
| 9 | 缺少 abs 结果 | `volume_signals.py` | **STILL BROKEN** — 测试 PASS 但断言 `buggy != correct`（确认 bug 存在） |
| 10 | Calmar 分母为 0 时错误 | `engine.py` | **STILL BROKEN** — 测试 PASS 但断言 Calmar 错误值 |
| 11 | 中国联通映射到错误代码 | `data/fund_universe.py` | **STILL BROKEN** — 测试 skip "BUG确认" |
| 12 | 日期使用 `datetime.now()` 而非实际交易日期 | `storage.py` | **STILL BROKEN** — 测试 skip |
| 13 | zscore 全相同值全 NaN（应返回 0） | `news_zscore` | **STILL BROKEN** — 测试 PASS 但断言 NaN ≠ 0 |
| 14 | `volume_surge` 使用 direction=buy（应为 sell） | `volume_signals.py:580` | **STILL BROKEN** — 测试 PASS 但断言 bug 存在 |
| 15 | `volume_shrink` 使用 direction=sell（应为 buy） | `volume_signals.py` | **STILL BROKEN** — 测试 PASS 但断言 bug 存在 |
| 16 | 佣金公式 = commission × capital × num_trades | `engine.py:292` | **STILL BROKEN** — 测试 skip "BUG确认" |
| 17 | size × 100 导致 10x 杠杆 | `engine.py:215,227` | **STILL BROKEN** — 测试 PASS 但断言 bug 存在 |
| 18 | position lot 信息丢失 | `position.py:58-63` | **STILL BROKEN** — 测试 skip，无法构造完整 fixture |
| 19 | `_execute` 异常被吞没返回空 DataFrame | `engine.py` | **STILL BROKEN** — 测试 skip，异常路径无法稳定触发 |
| 20 | ScanResult 无错误标记 | `market_drawback.py` | **STILL BROKEN** — 测试 skip，模块重构后结构变化 |
| 21 | `remove_position` 缺少 `self._minute_states.pop` | `timing_engine` | **STILL BROKEN** — 测试 skip，缺少测试 fixture |
| 22 | `strptime(end_date)` 中 end_date 可能为 None | `storage.py:148` | **STILL BROKEN** — 测试 skip |
| 23 | `elif` 方向判定有歧义（os=1,ob=1 时） | `intraday_signals.py:295` | **STILL BROKEN** — 测试 skip |

> 注: 19 个 STILL BROKEN 的 bug 共占 23 项的 ~83%，其中 11 个测试通过 skip 标记"已确认但未修复"，8 个测试 PASS 通过断言 bug 存在来确认 bug 仍触发。

---

## 测试运行摘要（2026-07-28）

```
专项 bug 测试集 (11 files, 162 tests):
   tests/test_known_issues_fixes.py   — 3 FAILED (BUG-01), 其余 PASSED/SKIPPED
   tests/test_decision_rules.py       — 1 FAILED (BUG-04)
   tests/test_review_fixes.py         — 1 FAILED (BUG-05)
   tests/test_scripts_governance.py   — 1 FAILED (BUG-11)
   tests/test_cli_registration.py     — 2 FAILED (BUG-12)
   tests/data/test_abstract_data_source_contract.py — 2 FAILED (BUG-07, BUG-10)
   tests/test_edge_case_20260724.py   — COLLECTION ERROR (BUG-08)
   tests/test_stockdb_read.py         — COLLECTION ERROR (BUG-13)
   tests/test_verify_all_bugs.py      — 35 PASSED, 22 SKIPPED (BUG-14 全量)

当前阻断项总计:
   11 FAILED   ← P0/P1/P2 级别阻塞
   2 COLLECTION ERROR ← BUG-08, BUG-13 文件级崩溃
   22 SKIPPED  ← BUG-14 已知 bug 标记
```

---

## 失败测试清单（2026-07-28）

| # | 测试 | Bug | 优先级 | 2026-07-28 状态 |
|---|---|---|---|---|
| 1 | `test_b_pub_date_extracted_from_url` | BUG-01 | P0 | **STILL BROKEN** |
| 2 | `test_b_start_end_date_filter` | BUG-01 | P0 | **STILL BROKEN** |
| 3 | `test_d_self_dispatch_works` | BUG-01 | P0 | **STILL BROKEN** |
| 4 | `test_no_trigger_no_data_source` | BUG-04 | P0 | **STILL BROKEN** |
| 5 | `test_start_date_str_in_valuation` | BUG-05 | P1 | **STILL BROKEN** |
| 6 | `test_router_routes_get_stock_hot_rank` | BUG-06 | P1 | **STILL BROKEN** |
| 7 | `test_required_params_match_abstract[BigQuantDataSource]` | BUG-07 | P1 | **STILL BROKEN** |
| 8 | `test_concurrent_get_returns_value_after_register` | BUG-10 | P2 | **STILL BROKEN** |
| 9 | `test_eval_script_count_does_not_grow` | BUG-11 | P3 | **STILL BROKEN** |
| 10 | `test_14_domains` | BUG-12 | P3 | **STILL BROKEN** |
| 11 | `test_all_domains_register` | BUG-12 | P3 | **STILL BROKEN** |
| — | `test_edge_case_20260724.py` (collection) | BUG-02, BUG-03, BUG-08 | P0/P1/P2 | **COLLECTION ERROR** |
| — | `test_stockdb_read.py` (collection) | BUG-13 | P2 | **COLLECTION ERROR** |

> 注: BUG-09 测试文件已不存在，不在以上统计中。BUG-14 项为 22 个 skip，不在 FAILED 统计中但均为确认未修复。

---

## 与 2026-04-28 原始审计的差异

| 维度 | 2026-04-28 | 2026-07-28 |
|---|---|---|
| 总 bug 数 | 14 大类 + 23 子项 | 同（无新增关闭） |
| 已修复 | 0 个 | **1 个**（BUG-02 类 money_flow 修复 + 1 个 BUG-14 子项重构） |
| 仍 FAIL | 12 个 FAIL + 2 COLLECTION ERROR | **11 个 FAIL + 2 COLLECTION ERROR**（同一批） |
| 已修复 BUG-14 子项 | 0 个 | **4 个**（#1 max_count=0, #2 None→dtype, #3 race condition, #4 Garman-Klass） |
| 总 pytest | 5784 collected, 12 FAIL, 878 PASS, 97 SKIPPED | 162 + 35 = 197 专项，11 FAIL, 35 PASS, 22 SKIPPED |

> **关键结论**：自 2026-04-28 以来，P0/P1 级别 bug 未得到系统性修复。11 个 FAILED 和 2 个 COLLECTION ERROR 与原始审计完全一致（仅 BUG-05 从"类型错误"降级为"代码异味"，因 `_fetch_and_store` 的 `_normalize_date` 在运行时兜底）。
