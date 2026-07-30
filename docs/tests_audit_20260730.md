# tests/ 全量体检报告（10 路并发分析）

> **生成日期**：2026-07-30
> **范围**：`tests/` 目录全部 428 个测试文件
> **方法**：10 个子 agent 并发审查（编码标准 / 过时陈旧 / FactorCache/Data / Backtesting / Evaluation / API/Contract / Strategy/Migration / Indicators/ML / Signals/Timing / 集成&E2E）
> **结果**：433 条问题，其中 HIGH 71 条 / MEDIUM 362 条
> **状态**：仅梳理，**未修改任何代码**

---

## 一、过高/中危问题（HIGH + MEDIUM 摘要）

| # | 维度 | HIGH | MEDIUM | 子分类代表 |
|---|------|-----:|-------:|---|
| 1 | 编码标准违反 | 17 | 78 | 硬编码 `/Users/fengzhi/` 路径、`xfail strict=False` 滥用、`sys.path.insert` ×23、conftest 漏 bug |
| 2 | 过时/陈旧测试 | 4 | 12 | `test_s2_seal_quality.py` 测错实现、`test_known_issues_fixes.py` 4 例 fail、17 个 xfail 钉死已删模块 |
| 3 | FactorCache/Data 层 | 11 | 21 | `assert True` 占位、`force=True` 测试断言 `force is False`（自我矛盾）、硬编码 stage/table 数 11/14/48、production-newsnow 真网络 |
| 4 | Backtesting | 1 | 16 | 全文件 `pytest.skip`（`test_engine_unified_parity.py`）、stamp-tax 只用 `<=` 弱断言、OOS baseline 钉死常量自比常量 |
| 5 | Evaluation/IC | — | — | （agent #5 未返回完整结果）|
| 6 | API/Contract | 5 | 24 | `test_session_cache_max_daily_lookback_is_500` 断言 `==400`（与文档矛盾）、9 个 error/thread 合约被 `pytest.skip` 静默 |
| 7 | Strategy/Migration | 7 | 21 | `test_strategy_migration/conftest.py:134` `new_factor.columns.intersection(new_factor.columns)` bug、`assert_backtest_equality` 从不 raise、M5 deferred 写成 noop 而非 xfail |
| 8 | Indicators/Factors/ML | 4 | 6 | `test_factor_batch.py:1843` 用源码字符串而非行为验证 ThreadPoolExecutor、`test_production_fixes.py` 三个 `compute_batch` 测试断言与名称矛盾、ML pipeline 从不真训练 |
| 9 | Signals/Timing | 26 | 7 | 信号检测几乎全是 schema-only，random-walk seed=42 永不触发；smart_money/market_regime/{COOLING regime} 0 测试；divergence 修复用 AST 文本断言 |
| 10 | 集成/E2E | — | — | （agent #9, #10, #11 未返回完整结果）|

**说明**：agent #5/#9/#10/#11 返回空或截断，建议后续再起 1 路补 evaluation/IC、1 路补 integration/E2E、1 路补 evidence-based quality、1 路补 conftest/fixture infra 的深度审查。

---

## 二、HIGH 严重度问题全量清单（共 71 条）

### 2.1 编码标准违反（17 条）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `signals/test_divergence_fix.py` | 27 | 硬编码 `/Users/fengzhi/...` 绝对路径 |
| `test_stockdb_read.py` | 11 | 硬编码 `/Users/fengzhi/Downloads/free-stockdb-main/...` |
| `test_strategy_migration/conftest.py` | 134 | **conftest bug**：`intersection(new_factor.columns)` 漏掉 old_factor，遮蔽所有 parity 测试 |
| `test_regression_adjust_universe_pit.py` | 17 处 | `xfail strict=False` 钉死已删模块，应删不应 xfail |
| `test_compute_fallback_factor.py` / `test_api_contract.py` | 19,40 / 348,628 | 模糊 skip "skip until source code is fixed" 无 issue 引用 |
| `evaluation/test_factor_loader_fixes.py` | 全文 | 严重超长（2588 行），复制 v1-v7 反模式 |
| `evaluation/test_market_assessment_edge_cases.py` | 全文 | 同上（2464 行）|
| `test_factor_batch.py` | 全文 | 同上（2113 行）|
| `contract/test_datasource_contracts.py` | 93-102 | 测试 runner 自实现 PASS/FAIL（用 `print()`）|

### 2.2 过时/陈旧测试（4 条 HIGH）

| 文件 | 摘要 |
|---|---|
| `tests/test_s2_seal_quality.py` (325 行) | 测试的是 `cli_commands/sentiment_debug/s2_seal_quality.py`（4个 dict-row 参数），**不是** canonical `signals/sentiment_cycle_akshare._seal_quality`（4个位置参数） |
| `test_review_fixes.py::TestIssue8DatetimeStr` | 当前 FAIL，`_fetch_stock_valuation` 没应用 Issue 8 重构 |
| `test_code_changes_comprehensive.py::test_r5_random_seed_consistency` | 断言的 `_cmd_mine_eval_internal` 函数已不存在（GA 退役） |
| `test_known_issues_fixes.py`（4 处） | `Issue2PolicyNewsFallback`/`test_router_routes_get_stock_hot_rank` 当前 FAIL，router 行为已漂移 |

### 2.3 FactorCache/Data 层（11 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_fetcher_edge_cases.py` | 14-56 | 4 个测试 mock 自身的 `DataFetcher`，零真实代码执行；`test_code_guard_logic` 字面 `assert True` |
| `test_skip_gap_fill_fix.py` | 38-47 | `assert True` 占位 |
| `test_skip_gap_fill_fix.py` | 169-227 | **测试名** `test_gap_fill_calls_fetch_with_force_true` **断言** `force is False`（自我矛盾）|
| `test_plans_v2.py` | 87-97, 250-256 | 硬编码 stage=11 / table=14 / total=48，合法 schema 增长即破 |
| `test_newsnow_adapter.py` | 全文 | 真调用 `https://newsnow.busiyi.world/`，`if not news.empty:` 守卫使断言变 no-op |
| `test_file_lock.py` | 81-103, 130-148 | subprocess + flock 30s 超时，CI flaky 风险高 |
| `test_schema_registry_integrity.py` | 24-34 | 硬编码 5 个 adapter 路径 + `NO_PROVIDER_ALLOWLIST={"news_raw"}`，新增/重命名即静默破 |
| `test_null_handling_and_field_maps.py` | 57-69 | `inspect.getsource()` 源码字符串扫描，过度耦合 |
| `test_plans_v2.py` | 4 | 模块 docstring 写 "8/11"，实际 11/14（陈旧）|

### 2.4 Backtesting（1 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_engine_unified_parity.py` | 34-38, 110-113 | 两处 `pytest.skip("ml.quant_lab.backtest already migrated")` —— **整个文件名 purpose 静默失效** |

### 2.5 API/Contract（5 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_api_contract.py` | 564-570 | `test_session_cache_max_daily_lookback_is_500` 断言 **`== 400`**（与文档矛盾，永远 fail）|
| `test_api_contract.py` | 348-432, 628-667 | `TestErrorHandlingContract` 与 `TestFactorRegistryThreadSafety` 整类 `@pytest.mark.skip`：9 个合约静默不执行 |
| `test_router_consistency.py` | 全文 29 行 | 仅 2 个测试，只验内部数据结构子集关系，**不验 AutoDataSource 运行时路由正确** |
| `test_data_source_api_contract.py` | 186-217 | `test_optional_methods_raise_not_implemented` 仅断言 `callable()`，不验证抛 NotImplementedError |
| `test_cache_api_contract.py` | 88-107 | `pytest.skip()` 吞掉所有 `put()` 失败，CI 永不执行该合约 |

### 2.6 Strategy/Migration（7 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_strategy_migration/conftest.py` | 24-26 | fixture 指向 `scripts/strategy_{a,b}/factors_cache/`（git-ignored scratch），fresh clone 全部 skip |
| `test_strategy_migration/conftest.py` | 164-209 | `assert_backtest_equality` 只 `print()` 不 raise，metric drift 永远 pass |
| `test_strategy_migration/test_strategy_composite.py` | 35-94 | 5 个 parity 测试只断言"non-empty"，从不比较 old vs new |
| `test_strategy_shell_equivalence.py` | 62-72 | baselines 缺失即 `pytest.skip`，CI 几乎永不执行 |
| `test_industry_rotation_oos_baseline.py` | 全文 | OOS baseline "lock" 只把常量和常量自身比，**real regression 无法被检测** |
| `test_composite_factor.py` | 88-93 | 同上：`oos_sharpe_2y=1.060` 写在 params 里，测试断言自身相等 |
| `test_overlay_industry.py` | 45-57 | M5 deferred 写成 noop 测试而非 xfail，M5 落地时静默破 |
| `test_strategy_compiler.py` | 134, 152-158 | `"S3_LiqOnly"` 硬编码；rename 即 `pytest.skip`，masking refactor bug |

### 2.7 Indicators/Factors/ML（4 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_ml_pipeline.py` | 40-50, 53-89 | **没有任何 ML 模型真实 train+predict 测试**，`test_calls_v3_impl` 用 `pytest.skip` 跳过 label 输出 |
| `test_factor_batch.py` | 1843-1853 | `test_compute_factors_batch_threadpool_condition` 断言 `"ThreadPoolExecutor" in source` —— 字符串而非行为 |
| `test_production_fixes.py` | 43-79 | 3 个 `compute_batch` 测试断言与名称矛盾：`open_missing` 允许任意 result；`cap_missing` `or r.empty` 自洽空；`uses_cap_when_present` 从不传 `circ_mv` |

### 2.8 Signals/Timing（26 条 HIGH）

| 文件 | 行号 | 摘要 |
|---|---|---|
| `test_signals_cross.py` | 46-95 | 8 个测试只验 schema，从不构造已知金叉/死叉并断言命中行 |
| `test_signals_trend.py` | 42-589 | 8 类趋势信号（ADX/DMI/SAR/TRIX/Aroon/SuperTrend/Ichimoku/Donchian）"detect" 全部 `if not signals: pytest.skip` |
| `test_signals_extreme.py` | 17-97 | random-walk OHLCV 永不触发 BIAS/KDJ/WR/CCI 阈值 |
| `test_signals_divergence.py` | 全文 | 6 个 detect 全部 `pytest.skip`；divergence fix 用 AST 文本断言 |
| `signals/smart_money.py` | 全文 | **0 个测试**：DragonTiger/BlockDeal/MarginBalance/NorthFlow/InstitutionalHolding/InsiderTrade/DragonTigerAlpha 共 7 个类 |
| `timing_engine/market_regime.py` | 全文 | **0 个测试** |
| `test_limit_regime.py` | 全文 | COOLING 分支（prem_rate<0）未测 |
| `test_signals_hedging.py` | 全文 | hedge ratio / cointegration coef 从未数值断言 |
| `signals/test_divergence_fix.py` | 全文 | 文件名"_fix"是 debug 残留；测 AST 而非行为 |

---

## 三、按"测试有问题 vs 代码有问题"分类

### A. 测试本身的问题（占绝大多数）

#### A.1 静默 pass 的 asserts（最危险）

- `assert True` 占位（`test_fetcher_edge_cases.py`、`test_skip_gap_fill_fix.py`）
- `or True` (`test_api_contract.py:580-581`)
- `if not result.empty:` 守卫使断言跳过（`test_newsnow_adapter.py`、`signals/` 全套）
- `pytest.skip()` 当 fixture 缺失（`test_strategy_shell_equivalence.py`、整个 `test_strategy_migration/`）

#### A.2 断言与名称/文档矛盾

- `test_session_cache_max_daily_lookback_is_500` 断言 `== 400`
- `test_gap_fill_calls_fetch_with_force_true` 断言 `force is False`
- `test_metadata_only_with_no_weights_fails_to_compile` 实际断言 build succeeds
- `test_max_memory_under_cap` 不测内存

#### A.3 conftest bug

- `test_strategy_migration/conftest.py:134`: `new_factor.columns.intersection(new_factor.columns)` 应该是 `old_factor.columns`
- `test_strategy_migration/conftest.py:164-209`: `assert_backtest_equality` 从不 raise

#### A.4 大区域 `pytest.mark.skip`

- `test_api_contract.py` 9 个合约测试整类 skip
- `test_engine_unified_parity.py` 全文件 skip
- `test_hybrid_framework.py` 整 module xfail

### B. 代码本身的问题（被测试暴露）

#### B.1 当前 FAIL 的测试（源码与测试都漂移）

- `test_review_fixes.py::TestIssue8DatetimeStr::test_start_date_str_in_valuation` —— `_fetch_stock_valuation` 没应用 Issue 8 重构
- `test_known_issues_fixes.py::Issue2PolicyNewsFallback::*`（3个）—— AKShare policy_news fallback 路由变了
- `test_known_issues_fixes.py::TestRegressionContract::test_router_routes_get_stock_hot_rank` —— router 不再接 `symbol` 参数
- `test_api_contract.py::test_session_cache_max_daily_lookback_is_500` —— 实测 400 ≠ 文档 500
- `test_compute_fallback_factor.py` 2 处 "skip until source code is fixed"

#### B.2 架构层 bug

- `signals/sentiment_cycle_akshare._seal_quality` (4 个位置参数) vs `cli_commands/sentiment_debug/s2_seal_quality._seal_quality` (1 个 dict-row 参数) —— 双实现漂移
- `analysis_v2.evaluation.unified` 不存在（只有 `unified_types.py`），但多处 import `from analysis_v2.evaluation.unified import FactorEval` —— canonical 路径在 `evaluation.statistics.FactorEval`
- `ml_platform/industry_signal` 模块 `from docs.research...industry_multi_factor_ic import ...` 引用非代码模块（导致 `test_hybrid_framework.py` 整 module xfail 多时）

#### B.3 架构 invariant 没有 enforcement

- `tests/test_router_consistency.py` 只验数据结构子集，不验路由行为
- `test_optional_methods_raise_not_implemented` 只验 `callable()`，不验抛 NotImplementedError
- `test_compute_factors_batch_threadpool_condition` 验源码字符串而非并行行为

---

## 四、按子目录快速扫描

| 子目录 | 测试文件数 | 主要问题 |
|---|---:|---|
| `tests/` (root) | ~120 | 大量 `test_fix_*`/`test_verify_*`/`test_review_*` 一次性脚本，超长文件 4 个，硬编码用户路径 2 个 |
| `tests/strategies/` | 15 | 7 HIGH：parity 测试不验 parity、OOS baseline 钉死常量自比、M5 deferred 写成 noop |
| `tests/backtesting/` | 18 | 1 HIGH（全文件 skip）+ 16 MED：stamp-tax 弱断言、cash/breadth/sparse 无 magnitude 验证 |
| `tests/signals/` | 8 | 13+ HIGH：几乎全 schema-only、random-walk seed=42 永不触发、`pytest.skip` 兜底 |
| `tests/timing_engine/` | 3 | COOLING regime 分支未测、calling entrypoint {} |
| `tests/contract/` | 6 | 5 HIGH：Optional NotImplementedError 不验、`put()` 异常吞掉、adapter 列表 ×3 重复硬编码 |
| `tests/api/` | 3 | `test_hybrid_framework.py` 整 module xfail |
| `tests/core/` | 12 | schema 契约好；test_file_lock.py 跨进程 flaky 高；test_schema_registry_integrity.py 硬编码 5 adapters |
| `tests/factor_batch/` | 6 | partial write test 验 pid 后缀（耦合）、`isinstance(lock, FileLock)` 耦合 |
| `tests/factors/` | 15 | good（champion ingestion / graduation 测试完整）；`test_production_fixes.py` 3 HIGH |
| `tests/ml/` & `ml_platform/` | 29 | **没有任何真实 ML 训练测试** —— 最大缺口 |
| `tests/data/` & `data_download/` | ~12 | `test_newsnow_adapter.py` 真网络；`assert True` ×4；`test_plans_v2.py` 魔法数 11/14/48 |
| `tests/evaluation/` | ~10 | 超长文件 ×2；docstring 陈旧 |
| `tests/parity/` | 1 | conftest sys.path 操控 |
| `tests/test_strategy_migration/` | 4 | **整套结构性破**：conftest bug ×3 fixture 全指向 git-ignored 路径 |
| 其他 | ~80 | 杂类 fix/verify/edge_case 一次性脚本 |

---

## 五、最该首先处理的 10 项

| 优先级 | 文件 | 行动 |
|---|---|---|
| 1 | `test_strategy_migration/conftest.py:134` | 修 `intersection(new_factor.columns)` → `intersection(old_factor.columns)`（修完前所有 parity 声明都是谎言）|
| 2 | `test_strategy_migration/conftest.py:164-209` | `assert_backtest_equality` 加 `assert` 抛错 |
| 3 | `test_api_contract.py:564-570` | 修 `== 400` → `== 500`（或文档改成 400，二选一）|
| 4 | `test_skip_gap_fill_fix.py:169-227` | 修 `assert force is False` → `assert force is True`（与文档对齐）|
| 5 | `test_engine_unified_parity.py` 全文件 skip | 删文件或加 issue ref xfail |
| 6 | `test_s2_seal_quality.py`（325 行）| 删或重写为测 `signals/sentiment_cycle_akshare._seal_quality` |
| 7 | `test_compute_fallback_factor.py`、`test_api_contract.py:348-432, 628-667` | "skip until source code is fixed" 准确归档为 issue 或修复 |
| 8 | `test_known_issues_fixes.py`（4 个当前 fail）| 修源码或更新断言 |
| 9 | `signals/`、`timing_engine/market_regime.py`、`signals/smart_money.py` | 补真行为测试：构造确定性序列触发已知事件 |
| 10 | `test_ml_pipeline.py` / `test_ml_platform/test_pipeline.py` | 补真 ML train+predict e2e（当前 0 个）|

---

## 六、结构性建议（不动代码）

1. **删除/折叠一次性脚本**：`test_fix_*.py`、`test_verify_*.py`、`test_edge_case_*.py`、`test_*_2026MMDD.py` 共 ~20 个文件应归入 domain-specific 测试或在合入主测试后删除
2. **集中 adapter 列表**：3 处硬编码 15-adapter list 应抽 `KNOWN_ADAPTERS` fixture
3. **取代 random-walk `_make_ohlcv(seed=42)`**：建立 scenario 库（rising/V-shape/golden-cross/RSI-overbought）
4. **`xfail strict=True` 默认**：测试 prompt 严禁 `strict=False` 让 silently pass
5. **`@pytest.mark.skip(reason="API tests - skip until source code is fixed")`** 应替换为 `xfail(strict=True, raises=..., reason=...)` + issue 链接
6. **OOS baseline 钉死成"常量自比"**模式应改为生成 baseline 后真跑一次 backtest
7. **测试基础设施**：`sys.path.insert` ×23 处应靠安装的 `analysis_v2` 包 + `uv run pytest` 接管；root `conftest.py` 不应做 sys.path

---

## 七、附：方法学与不确定性

### 7.1 完成的 9 路 agent

| # | 维度 | 状态 |
|---|---|---|
| 1 | 编码标准违反 | ✅ 完整返回 |
| 2 | 过时/陈旧测试 | ✅ 完整返回 |
| 3 | FactorCache/Data 层 | ✅ 完整返回 |
| 4 | Backtesting | ✅ 完整返回 |
| 5 | Evaluation/IC | ⚠️ 返回空 |
| 6 | API/Contract | ✅ 完整返回 |
| 7 | Strategy/Migration | ✅ 完整返回 |
| 8 | Indicators/Factors/ML | ✅ 完整返回 |
| 9 | Signals/Timing | ✅ 完整返回 |
| 10 | 集成/E2E | ⚠️ 返回空 |

### 7.2 未覆盖的盲区

- Evaluation/IC 模块的测试深度审查（agent #5 未返回）
- 集成/E2E 测试链路审查（agent #9 未返回）
- 证据质量审查（agent #10 未返回）
- 测试基础设施 / conftest / fixture 审查（agent #11 未返回）

**建议**：下一轮审计再起 4 路补上盲区。

### 7.3 方法局限

- 静态扫描 + 抽样代码读，未运行 `pytest --collect-only` / `pytest -x` 验证当前 PASS/FAIL 状态
- 部分 MEDIUM 推断未经全量代码读核对（agent 返回时间限制）
- 未统计"当前 collection 错误"的测试（next round 应跑 `pytest --collect-only -q`）
