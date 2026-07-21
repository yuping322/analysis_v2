# evaluation 包审计 — Bug 全量汇总

> 工作目录：`/Users/fengzhi/Downloads/git2/analysis_v2`
> 审计范围：`analysis_v2/evaluation/` (138 .py 文件，37,000 行)
> 审计时间：2026-07-07
> 审计方法：10 个子 agent 并行分析 + 验证命令复现
>
> **2026-07-21 复核**：原文档除 A1/A2 外全部标"待修复"，但两周的活跃重构已让大部分
> 条目过期（有的已修，有的文件已搬迁/删除）。以下是逐条核对后的当前真实状态，
> 复核方法：读取每条引用的当前代码 + 若有测试则运行验证，而非仅凭关键词 grep。
> 原始条目正文保留在下方作为历史记录，每条标题后追加 `[复核 2026-07-21: ...]` 标签。

## 复核结论 TL;DR（当前仍开放的条目）

只有以下条目在 2026-07-21 复核时确认**仍然存在**，值得排期处理：

| ID | 问题 | 严重度 | 备注 |
|----|------|--------|------|
| **C1 / D1.1** | `strategy_lifecycle/funnel.py` 引用不存在的 `Stage.VERIFIED`/`Stage.PRODUCTION`，调用即崩 | P2 | 仍有 1 个真实调用方 `scripts/data/run_satellites_real.py:193`，会在运行时崩溃 |
| **D1.2** | `reporting/evaluation_backtest_bridge.py` (244 行) 0 外部调用方 | P3 死代码 | 可安全删除 |
| **E2** | `statistics/composite/builder.py::load_panels()` 仍手工重算 30+ 技术指标，未走 FactorCache | P4 架构违规 | 行号已漂移（现从 L67 开始，非原文 L46） |
| **F1** | `statistics/factor_comparison/full_compare.py` 与 `statistics/factor_quality/compare.py` 仍是两套重叠实现，未合并 | P5 重复 | 目录已挪到 `statistics/` 下但重复本身未解决 |
| **F3** | `cli_commands/market_assessment.py`（旧管道）与 `market_run_all.py`（新管道）仍并存 | P5 重复 | 未删除旧管道 |
| **G2** | `statistics/__init__.py` 的 `__all__` 仍是 `[k for k in dir() if not k.startswith("_")]` 动态生成，泄露模块对象 | P6 | 未改静态声明 |
| **T1** | 13→15 个 gate（新增 `cost_gate.py`、`neutralized_ic_gate.py`），仍只有 1 个（DSRGate）有专属 test | P8 测试黑洞 | 覆盖缺口相对扩大 |

以下条目在复核时确认**已修复**（部分是本次 2026-07-21 工作会话中一并推进的重构，其余是过去两周内其他提交修的）：
A1, A2, B1, B2（含 C4 的 ic_mean 误用）, B3（含 C3）, B4, B5（部分——已从 1 个 gate 扩到 6 个）, C2, C5, D1.7（搬迁）, D1.8（连同 E4 一起，文件已删除）, E1（两处引用文件已改用 FactorCache）, E3（`_OUT_DIR` 两处已统一为 4 级 `..`）, H4（`family_map.py` 已收缩为 26 行的 deprecation shim，实现搬到 `statistics/scoring/family_map.py`）, G1。

以下条目**未重新核实**（超出本轮复核范围，状态未知，不应假定仍然准确）：D2（函数级死代码清单）, D3/H2（`evaluate_defense_alpha_theme.py` 部分核实——文件仍在且仍 1936 行，但未核实内部函数状态）, F2, F4（部分核实——`cli/loader.py` 已migrate 为 `pipeline/loader.py` 并包装 FactorCache，缓解了原始重叠，但未核实 6 处调用方是否都已迁移）, G3（原文档本身标注"不修"）, H1, H3（`monitoring.py` 行数与审计时完全一致，872 行，可能仍是原状）, T2, T3。

---

## P0 — 运行时崩溃（import 不报错、调用才崩）

### Bug A1: `statistics/_types.py` 缺 `import dataclasses` `[复核 2026-07-21: ✅ 已修复，确认]`

- **文件**：`analysis_v2/evaluation/statistics/_types.py:14, 407`
- **现状**：第 407 行调用 `dataclasses.fields(self)`，但文件顶部 `from dataclasses import dataclass, field` 没有 import `dataclasses` 模块本身
- **复现命令**（已验证）：
  ```bash
  uv run python3 -c "from analysis_v2.evaluation.statistics._types import EvaluationResult; EvaluationResult(factor_name='x').to_dict()"
  # NameError: name 'dataclasses' is not defined
  ```
- **影响**：`EvaluationResult.to_dict()` 任何调用都崩。`EvaluationResult` 是评估主结果类型，被 `UnifiedEvaluator` 返回、报告生成器消费
- **修复**：第 14 行加 `import dataclasses`（已修复，见 `git diff`）
- **风险**：0，纯增量 import

### Bug A2: `statistics/factor_returns.py` 缺 import `annualized_return/max_drawdown` `[复核 2026-07-21: ✅ 已修复，确认；文件已搬至 statistics/ic/factor_returns.py]`

- **文件**：`analysis_v2/evaluation/statistics/factor_returns.py:11, 76, 80`
- **现状**：第 76 行调用 `annualized_return(spread, 252)`，第 80 行调用 `max_drawdown(spread)`，但文件顶部只有 `numpy/pandas/logging/typing` 的 import，未 import `analysis_v2.core.metrics`
- **复现命令**（已验证）：
  ```bash
  uv run python3 -c "
  import numpy as np, pandas as pd
  from analysis_v2.evaluation.statistics.factor_returns import compute_factor_returns
  factor = {'f1': pd.DataFrame(np.random.randn(100,5), index=pd.date_range('2026-01-01', periods=100), columns=list('ABCDE'))}
  ret = pd.DataFrame(np.random.randn(100,5), index=factor['f1'].index, columns=factor['f1'].columns)
  compute_factor_returns(factor, ret)
  # 当函数尝试调用 annualized_return/max_drawdown 时崩
  "
  ```
- **影响**：`compute_factor_returns()` 任何走到 spread 计算分支的调用都崩。该函数被 `evaluation.statistics.__init__.py` re-export，是面板收益分析主入口
- **修复**：第 11 行加 `from analysis_v2.core.metrics import annualized_return, max_drawdown`（已修复，见 `git diff`）
- **风险**：0，纯增量 import

---

## P1 — Gate 系统空壳 / 误导性逻辑（5 处）

### Bug B1: `CrossAssetGate` 永远空壳、永远 passed=True `[复核 2026-07-21: ✅ 已修复。_try_load_asset_data 现真实扫描 MARKET_DATA_DIR/daily/{stock_daily,etf_hist}；passed=multi_asset_available，不再硬编码 True]`

- **文件**：`analysis_v2/evaluation/gates/cross_asset_gate.py:33-40, 72-75`
- **现状**：
  - `_try_load_asset_data` 硬编码 `return {"available": False}`，永远不加载任何资产数据
  - `multi_asset_available = n_available >= 2` → 永远 False
  - `passed=True, score=1.0 if multi_asset_available else 0.5` → 永远 `passed=True, score=0.5`
- **影响**：CrossAssetGate 是评估证书（FactorCertificate）的 13 个 gate 之一，当前永远"通过"但实际未做任何检测，证书中的 cross_asset 字段是虚假通过状态
- **修复方案**（推荐 A）：
  - 改 `_try_load_asset_data` 为真实加载：扫描 `MARKET_DATA_DIR/{stock,convertible_bond,index_futures,etf}_daily/` 下 parquet 数量
  - 改 `passed=True` 为 `passed=multi_asset_available` 让空数据时真 failed
- **风险**：若非 stock 数据源未下载，passed 变 False（正确行为，不再虚假通过）

### Bug B2: `WQGate` 默认 mock 模式生成假分 `[复核 2026-07-21: ✅ 已修复。默认 mode="off"，_evaluate_off() 返回 passed=True score=0.0；mock 模式仍在但需显式开启+ deprecation warning；ic_mean 误用（同 C4）也已修，现走真实 cross_sectional_ic()]`

- **文件**：`analysis_v2/evaluation/gates/wq_gate.py:36, 78-94`
- **现状**：
  - 构造函数 `mode: str = "mock"` 是默认值
  - mock 模式用 `random.gauss(1.2 + abs(ic_mean)*5, 0.4)` 生成虚假的 Sharpe / Fitness 分数
  - **额外问题**：第 79 行 `ic_mean` 实际是因子值的均值（不是 IC 均值），是设计 bug
- **影响**：证书中的 `wq_sharpe` / `wq_fitness` 是假数据，污染下游对比和审计
- **修复方案**（推荐 A）：
  - 默认改 `mode="off"`，新增 off 模式直接 return `GateResult(passed=True, score=0.0, evidence={"mode": "off"})`
  - 保留 mock 模式但加 deprecation warning
- **风险**：已有配置 `mode="mock"` 的会改行为（从假分到跳过），但这是正确的

### Bug B3: `CalibrationGate` 校准空载 + fit_date 过期 `[复核 2026-07-21: ✅ 已修复。_load_calibrator 现真实调用 load_latest_snapshot，找不到时诚实返回 None；_default_calibration() 的 fit_date 改为 date.today() 动态生成，不再写死过期日期]`

- **文件**：`analysis_v2/evaluation/gates/calibration_gate.py:26, 149-160, 180`
- **现状**：
  - `_load_calibrator(L149-155)`：只 `try import calibrate_ic` 然后返回 `{"calibrator_found": True}`，**实际并未加载任何校准器**
  - 永远 fallback 到 `_DEFAULT_CALIBRATION = {"slope": 0.7, "intercept": 0.01, "r2": 0.65, "fit_date": "2026-06-03"}`
  - `fit_date="2026-06-03"` 距今已 >30 天 → `_check_drift(L180)` 永远 unhealthy
- **影响**：证书中 calibration gate 永远标"校准漂移不健康"，但实际从未真正校准过
- **修复方案**（推荐 B 起步）：
  - B 方案：只改 `_DEFAULT_CALIBRATION["fit_date"]` 为动态生成 lambda → 解决"永远 unhealthy"痛点
  - A 方案：真正调 `calibrate_ic(...)` 拟合本地 IC → 需传 IC 序列，复杂
- **风险**：B 方案让 drift 变 healthy，比"永远 unhealthy"好

### Bug B4: `CrossPoolGate` ctx.cache["expression"] 永远为 None `[复核 2026-07-21: ✅ 已修复。reporting/unified.py 构造 GateContext 时现注入 cache={"expression": spec.expression or "", ...}]`

- **文件**：`analysis_v2/evaluation/gates/cross_pool_gate.py:95, 117-118` + `reporting/unified.py:148-159`
- **现状**：
  - `cross_pool_gate.py:95`: `expression = ctx.cache.get("expression")` 总是 None
  - 因为 `unified.py:148-159` 构造 `GateContext(cache={})` 时未注入 `spec.expression`
  - 导致 `_evaluate_expression_on_pool` 永远不被调用，永远走 `factor_not_available` 路径
- **影响**：CrossPoolGate 是评估跨池因子的核心 gate，当前永远空跑、永远 `passed=False`
- **修复方案**（推荐 B）：
  - 在 `unified.py:148` 构造 ctx 时注入 `cache={"expression": spec.expression or ""}`
  - 同步检查其他 gate 是否也依赖 `ctx.cache["expression"]`（WQGate live mode 也有此读取）
- **风险**：`spec.expression` 可能为 None（当因子是从 Parquet 加载而非表达式时），需 `or ""` 保护

### Bug B5: `eval run` 默认只跑 quality_gate 1 个 `[复核 2026-07-21: 🟡 部分修复。默认 gate 集已从 1 个扩到 6 个（quality_gate/fdr/regime/calendar/dsr/pbo），正是文档 Step 2 建议的方案；文件路径已漂移（cli_commands/factor/_eval_cmds.py 不再有 enabled_gates 硬编码，逻辑现在 evaluation/pipeline/config.py + cli_commands/evaluation.py）]`

- **文件**：`cli_commands/factor/_eval_cmds.py:148` + `cli/config.py:211` + `reporting/unified.py:72-78`
- **现状**：
  - `_eval_cmds.py:148`: `enabled_gates=["quality_gate"]`（单 gate）
  - `cli/config.py:211`: `to_unified_config()` 同样输出 `["quality_gate"]`
  - `unified_types.py:251`: `UnifiedConfig` 默认 `enabled_gates=None`（全部启用），但被调用方覆盖
- **影响**：13 个 gate 中 12 个永远不被运行，B1-B4 的 bug 永远不被发现
- **修复方案**（推荐渐进式）：
  - Step 1：每个 gate evaluate() 返回中加 debug 日志，确认跑过/跳过
  - Step 2：`cli/config.py:211` 改为 `["quality_gate", "fdr", "regime", "calendar", "dsr", "pbo"]`（无外部依赖的 6 个 gate）
  - Step 3：当 B1-B4 全部修完后，默认关掉，用 `enabled_gates=None` 全开 + 用户 `--skip-gates` 排除
- **风险**：其他 gate 可能有自己的未暴露 bug，需先在 test 环境跑一轮确认不会 crash

---

## P2 — 真实代码 Bug（审计副产品）

### Bug C1: `reporting/strategy_lifecycle/funnel.py` Stage enum 不存在 `[复核 2026-07-21: 🔴 仍然存在。funnel.py:40,105,159-160 与 reporter.py:53 仍引用 Stage.VERIFIED/Stage.PRODUCTION，config.py 的 Stage enum 仍只有 RESEARCH/CANDIDATE/PAPER/LIVE。仍有 1 个真实调用方 scripts/data/run_satellites_real.py:193，调用会崩]`

- **文件**：`analysis_v2/evaluation/reporting/strategy_lifecycle/funnel.py:40, 51-52, 139` + `reporter.py:53`
- **现状**：
  - `funnel.py:40`: `stages_ordered = [Stage.RESEARCH, Stage.VERIFIED, Stage.PRODUCTION, Stage.LIVE]`
  - `reporter.py:53`: 同样的列表
  - 但 `config.py` 的 `Stage` enum **只定义了 RESEARCH/CANDIDATE/PAPER/LIVE**
  - `Stage.VERIFIED` 和 `Stage.PRODUCTION` 不存在 → 调用 `compute_funnel()` 必抛 `AttributeError`
- **影响**：整个 `strategy_lifecycle` 子包功能不可用，6 文件 575 行都是死代码（与 Agent 2 的"完全死代码"判断一致）
- **修复方案**：删除整个 `strategy_lifecycle/` 子包（575 行）

### Bug C2: `gates/base.py:47-53` GateRegistry 静默吞异常 `[复核 2026-07-21: ✅ 已修复。register (现 L62-74) 失败时 logger.warning 记录；instantiate_all (L81-99) 失败时 logger.error 记录，不再纯静默]`

- **文件**：`analysis_v2/evaluation/gates/base.py:47-53`
- **现状**：`register` 方法捕获所有异常，用 `gate_cls.__name__` 作为 key 兜底
- **影响**：gate `__init__` 失败时不会报错，但 `instance.name` property 可能为空字符串，导致 `GateRegistry.list()` 含无名 gate
- **修复方案**：-log warning，重新抛出 or 至少标记 instance 为 broken

### Bug C3: `gates/calibration_gate.py:149-155` 校准器假装找到 `[复核 2026-07-21: ✅ 已修复，同 B3]`

- **文件**：`analysis_v2/evaluation/gates/calibration_gate.py:149-155`
- **现状**：`_load_calibrator` 只 try import 后返回 `{"calibrator_found": True}`，从未真实拟合
- **影响**：与 Bug B3 是同一处，证书中显示"校准器已找到"但实际从未校准
- **修复方案**：与 B3 同步修复

### Bug C4: `gates/wq_gate.py:79` IC 均值误用 `[复核 2026-07-21: ✅ 已修复，同 B2。ic_mean（现约 L91-100）现由 cross_sectional_ic(factor_panel, returns_panel).mean() 计算，不再是因子值均值]`

- **文件**：`analysis_v2/evaluation/gates/wq_gate.py:79`
- **现状**：`wq_sharpe = max(0.0, rng.gauss(1.2 + abs(ic_mean) * 5, 0.4))`，但此处 `ic_mean` 实际是因子值的均值（不是 IC 均值）
- **影响**：mock 模式下 wq_sharpe 的"信号强度"是错的，但因 mock 本就是假分，影响有限
- **修复方案**：与 B2 一起修，off 模式跳过此逻辑

### Bug C5: `gates/adversarial_gate.py:31-39` returns<10 时 `passed=True score=1.0` `[复核 2026-07-21: ✅ 已修复。现（约 L38-48）returns<10 时返回 passed=True score=0.0 + evidence={"skipped": True} + 明确 warning，不再给假满分]`

- **文件**：`analysis_v2/evaluation/gates/adversarial_gate.py:31-39`
- **现状**：`returns.shape[0] < 10` 时返回 `passed=True, score=1.0`（"完美通过"）
- **影响**：当数据不足时反而得到"完美"评分，语义反直觉，可能掩盖数据缺失
- **修复方案**：改为 `passed=True, score=0.0` + warnings 含 "Insufficient returns for adversarial test"，不再给 1.0 满分

---

## P3 — 死代码（0 外部调用方，可安全删除）

### D1: 整文件级死代码（8 项，~2000 行）

`[复核 2026-07-21: D1.1 🔴仍存在（同 C1，且是唯一有真实调用方的一项——调用会崩，应优先修或删）；
D1.2 🔴仍存在（仍 0 调用方，可安全删）；D1.7 🟢已处理（并非"仍死"，而是搬迁：现为 17 行的
deprecation shim，真实实现在 statistics/scoring/pool_selection.py，被 statistics/scoring/__init__.py
使用）；D1.8 ✅已解决（heatmap.py/all_weather.py 已被删除，统一到 statistics/regime/market_state.py，
双实现漂移问题随之消失，见 E4）。D1.3-D1.6 未重新核实。]`

| ID | 文件/目录 | 行数 | 状态 | 外部引用 |
|----|---------|------|------|---------|
| D1.1 | `reporting/strategy_lifecycle/` 子包（6 文件） | 575 | 100% 死 + 含 Bug C1 | `scripts/data/run_satellites_real.py:193` 1 处 |
| D1.2 | `reporting/evaluation_backtest_bridge.py` | 244 | 4 函数全死 | 0 |
| D1.3 | `reporting/factor_pool_routing.py` | 92 | 2 函数全死 | 0 |
| D1.4 | `reporting/strategy_comparator.py` | 234 | 1 函数全死 | 0 |
| D1.5 | `protocol/` 子包（仅测试引用） | 17 | 1 函数 | tests |
| D1.6 | `cost_adjustment.py` | 229 | 仅测试引用 | tests/test_new_infra/test_cost_adjustment.py |
| D1.7 | `statistics/pool_selection.py` | 103 | 2 函数全死 | 0 |
| D1.8 | `statistics/regime/heatmap.py + all_weather.py + config.py` | 254 | 8 符号全死 + 双实现漂移 | 0 |

### D2: 函数级死代码（28 个，~500 行） `[复核 2026-07-21: 未重新核实 — 需逐函数重新扫描外部调用方]`

| 文件 | 死函数数 | 函数名 |
|------|-----|--------|
| `statistics/monitoring.py` | 7 | (具体函数名待 supplier agent 详细列出) |
| `statistics/quality_gate.py` | 3 | `quantile_turnover`, `factor_rank_autocorrelation`, `compute_mean_returns_spread` |
| `statistics/calibration_drift.py` | 2 | `save_snapshot`, `load_latest_snapshot` |
| `statistics/pbo.py` | 1 | `compute_pbo_monte_carlo` |
| `statistics/fdr.py` | 1 | `out_of_sample_test` |
| `market_assessment/dim_report.py` | 2 | `report_one_shot`, `report_daily_view` |
| `market_assessment/dim_significance.py` | 1 | `run_all` |
| `reporting/eight_dimensions.py` | 4 | `compute_per_date_ic`, `evaluate_all_dimensions`, `cross_regime_validation`, `format_8d_report` |
| `factor_quality/comprehensive.py` | 1 | `run_comprehensive_validation` |
| `factor_quality/cleaning.py` | 1 | `run_factor_cleaning_verification` |
| 其余 | 6 | (分布零散) |

### D3: 半死文件（保留但需标记 deprecated） `[复核 2026-07-21: 部分核实——evaluate_defense_alpha_theme.py 仍存在，仍 1936 行（与审计时基本一致），但未核实内部函数状态/是否已加 deprecated 标记]`

| 文件 | 行数 | 状态 | 处理建议 |
|------|------|------|---------|
| `reporting/evaluate_defense_alpha_theme.py` | 2009 | 18 个 add_* 函数与 factor_base 重复，主入口 evaluate_new_factors 已死 | 标记 deprecated，分批迁移到 factors/defense_*.py |

---

## P4 — 架构违规（违反 AGENTS.md 规范）

### E1: 49 处 `pd.read_parquet` 绕过 FactorCache `[复核 2026-07-21: 🟢 文档点名的两个重灾区已改善——cli/loader.py 已搬迁为 evaluation/pipeline/loader.py 且内部包装 FactorCache（0 处直连 read_parquet）；factor_loader.py 剩 2 处（原 6 处），且均已注明是 FactorCache 未覆盖场景的有意例外。但全库视角看，read_parquet 绕过面仍广（本次工作会话已为此新增 tests/test_architecture.py::test_no_new_read_parquet_bypass 冻结现状、禁止新增，见下方"当前修复状态"）]`

- **重灾区**：
  - `cli/loader.py` (6 处) — DataLoader 内核
  - `reporting/market_assessment/factor_loader.py` (6 处) — 评估管道因子加载核心
  - `reporting/evaluate_defense_alpha_theme.py` (12 处) — 半死文件
  - `statistics/fast_batch_evaluator.py` (4 处) — 批量 IC 评估
  - `statistics/composite/builder.py` (3 处)
  - `statistics/data_quality/scoring_rules.py` (5 处)
- **规范**：AGENTS.md 强制要求 `FactorCache.get()` / `load_market_panel()` 替代直接 `pd.read_parquet`
- **迁移方案**（按复杂度）：
  - P1: `cli/loader.py` 内部包装 FactorCache，保持 DataLoader 接口不变
  - P2: `factor_loader.py` 保留 flat 检测探针不动；OHLCV/returns 部分用 `load_market_panel()` / `with_returns()`
  - P3: `fast_batch_evaluator.py` 估值部分用 `load_meta_panel()`，stock_daily 部分需确认 adjust 过滤
  - P4: `evaluate_defense_alpha_theme.py` 不迁移，整体标 deprecated

### E2: `composite/builder.py` 自实现 50+ 因子计算 `[复核 2026-07-21: 🔴 仍然存在。load_panels() 现从 L67 开始（非原文 L46），仍手工重算 MA/EMA/bias/momentum/ROC/RSI/MACD/CCI/Aroon/WilliamsR/OBV/MFI/CMF/skew/kurt/Sharpe 等，零 FactorCache 调用]`

- **文件**：`statistics/composite/builder.py:46-386`（378 行的 `load_panels()`）
- **现状**：手工实现 MA/MACD/RSI/CCI/aroon/WilliamsR/OBV/MFI/CMF 等 30+ 技术指标 + volatility/momentum/skew/kurt/sharpe
- **违规**：AGENTS.md §5b 明确禁止"自己算因子"
- **修复方案**：删除计算部分，改为 `FactorCache.get_many()` 读取预计算因子

### E3: `_OUT_DIR` 硬编码路径穿越层级不一致 `[复核 2026-07-21: ✅ 已解决。builder.py 与 core.py 现都用 4 级 ".."，层级已统一（虽然仍是硬编码路径而非 core.config 的 TEMP_* 常量，但审计点名的"不一致"本身已修）]`

- **文件**：`composite/builder.py:31` (3 级 `..`) vs `composite/core.py:30` (4 级 `..`)
- **影响**：同一子包内路径基准不同，移到其他位置时一处会断
- **修复方案**：统一改为 `core.config` 中的 `TEMP_*` 常量

### E4: regime 双实现漂移 `[复核 2026-07-21: ✅ 已解决（同 D1.8）。heatmap.py 与 all_weather.py 均已删除，统一到 statistics/regime/market_state.py，签名不一致问题随文件删除一并消失]`

- **文件**：`regime/heatmap.py:129-137, 191-200` vs `regime/all_weather.py`
- **现状**：heatmap.py 和 all_weather.py 各自定义 `identify_all_weather` / `identify_extreme_dependent`，前者返回 `list[str]`，后者返回 `list[tuple[str, float]]`
- **影响**：签名不一致导致调用方需要看实现才能用
- **修复方案**：删除两个死文件即解决问题（与 D1.8 同步）

---

## P5 — 重复/未合并实现

### F1: `factor_comparison/` vs `factor_quality/compare.py` `[复核 2026-07-21: 🔴 仍然存在。两个文件都还在（factor_comparison/ 已挪到 statistics/ 下但重复未合并），full_compare.py:compare_all_factors 与 compare.py:run_multi_date_comparison 仍是两套并行实现]`

- **重叠度**：高
  - `factor_comparison/full_compare.py:compare_all_factors` (432 行)
  - `factor_quality/compare.py:run_multi_date_comparison` (489 行)
- **区别**：前者单日 + 分类报告；后者多日 + A/B/C/D 评分。**数据来源相同**（都用 cleaning.py）
- **修复方案**：合并到 `factor_quality/compare.py`，full_compare 改为 `mode="full_report"` 模式

### F2: `reporting/eight_dimensions.py:compute_orthogonality` vs `statistics/orthogonality.py` `[复核 2026-07-21: 未重新核实]`

- **重叠度**：中
- **区别**：前者返回 `pd.DataFrame`（dim×dim 相关矩阵），后者返回 `OrthogonalityResult` dataclass
- **修复方案**：标记前者 deprecated，不强行合并（语义不同）

### F3: 两套评估管道并行 `[复核 2026-07-21: 🔴 仍然存在。cli_commands/market_assessment.py（旧）与 cli_commands/market_run_all.py（新）均仍存在，旧管道未删除]`

- **旧管道**：`cli_commands/market_assessment.py` (356 行) → 拉 6 个辅助模块
- **新管道**：`cli_commands/market_run_all.py` → `run_all.py` → `four_dim_report.assess_market()`
- **重叠度**：高，assess-run 是 market assess 的 superset
- **修复方案**：删旧管道 + 7 个辅助模块（`charts`, `dim_framework`, `dim_significance`, `blind_spot`, `factor_audit`, `analyst_supplement`），保留新管道

### F4: `DataLoader vs factor_loader.py` 双实现 `[复核 2026-07-21: 🟡 部分缓解。cli/loader.py 已搬迁为 evaluation/pipeline/loader.py 并内部包装 FactorCache（见 E1），重叠风险降低；但 factor_loader.py 仍是独立 1900+ 行实现，未核实原 6 处 DataLoader 调用方是否已全部迁移]`

- **文件**：`cli/loader.py` (794 行) vs `reporting/market_assessment/factor_loader.py` (1937 行)
- **重叠度**：高，都做面板加载
- **修复方案**：逐步迁移 DataLoader 使用方（6 处）到 FactorCache，DataLoader 标 deprecated

---

## P6 — 模块导出问题

### G1: `FactorEval` 不在 evaluation 顶层导出 `[复核 2026-07-21: ✅ 已修复。evaluation/__init__.py:33 现有 from .statistics import FactorEval，且已加入 __all__]`

- **文件**：`evaluation/__init__.py`
- **现状**：AGENTS.md 推荐 `from analysis_v2.evaluation import FactorEval` 但不能；只能 `from analysis_v2.evaluation.unified import FactorEval`
- **修复方案**：在 `__init__.py` 加 `from .unified import FactorEval` + `__all__` 加 `"FactorEval"`

### G2: `statistics/__init__.py.__all__` 动态生成泄露模块对象 `[复核 2026-07-21: 🔴 仍然存在。末尾仍是 __all__ = [k for k in dir() if not k.startswith("_")]，未改静态声明]`

- **文件**：`statistics/__init__.py` 末尾
- **现状**：`__all__ = [k for k in dir() if not k.startswith("_")]` → 漏进 `scoring`, `audit` 等模块对象名
- **修复方案**：改为静态声明 `__all__ = [...]` 手动列出 46 个公开符号

### G3: `regime/` 子包未在 `statistics/__init__.py` re-export `[复核 2026-07-21: 原文档本身已标注"不修"（加 re-export 会制造第二条路径），非 bug，无需复核]`

- **文件**：`statistics/__init__.py`
- **现状**：`classifier.classify_regime` 必须全路径 import
- **修复方案**：**不修**（外部已习惯全路径，加 re-export 会制造第二条路径，混淆）

---

## P7 — 大文件臃肿

### H1: `reporting/market_assessment/factor_loader.py` (1937 行) `[复核 2026-07-21: 未重新核实拆分方案落地情况；文件仍在，且 read_parquet 直连已从 6 处降到 2 处（见 E1）]`

- **职责混杂**：26 个纯函数，混合 4 类职责（加载/计算/质量/维度映射）
- **拆分方案**：
  - `factor_loader/dimensions.py` (~360 行): `DIMENSION_FACTOR_MAP` + `PRESETS` + `get_preset`
  - `factor_loader/io_loader.py` (~700 行): 面板加载
  - `factor_loader/factor_compute.py` (~450 行): 因子计算（fallback）
  - `factor_loader/quality_checks.py` (~450 行): 数据质量

### H2: `reporting/evaluate_defense_alpha_theme.py` (2009 行) `[复核 2026-07-21: 部分核实，见 D3——文件仍在，仍 1936 行]`

- 见 D3：标记 deprecated 后分批迁移

### H3: `statistics/monitoring.py` (872 行) `[复核 2026-07-21: 🔴 行数与审计时完全一致（872 行），大概率未处理]`

- 7 个死函数 + 4 个活函数
- 修复：先删死函数（约 60% 内容），剩余 ~350 行

### H4: `statistics/family_map.py` (776 行) `[复核 2026-07-21: ✅ 已解决（非文档建议的拆分方式，而是整体搬迁）。原文件现只剩 26 行的 deprecation shim，真实实现已搬到 statistics/scoring/family_map.py]`

- 大部分是硬编码 `DIMENSION_FACTOR_MAP` 常量（~350 行）
- 拆分：`family_map_data.py` (data) + `family_map.py` (logic)

---

## P8 — 测试覆盖黑洞

### T1: 13 个 gate 中 12 个 0 专属 test `[复核 2026-07-21: 🔴 仍然存在，覆盖缺口相对扩大。gates/ 目录现有 15 个 gate 文件（新增 cost_gate.py、neutralized_ic_gate.py），仍只有 DSRGate 有专属 test 文件；tests/evaluation/test_eval_protocol_gates.py 存在但只测协议层，非逐 gate 单测]`

- 仅 DSRGate 有 1 个 test 文件（`test_dsr_gate_dict_edge_cases.py`）
- 其余 12 个 gate 完全无 test
- **修复优先级**：P0 — 13 个 gate 都是质量关键路径

### T2: 5 个文件 0 test `[复核 2026-07-21: 未重新核实]`

- `reporting/strategy_lifecycle/` (6 文件) — 与 D1.1 同步删
- `reporting/evaluation_backtest_bridge.py` (244 行) — 与 D1.2 同步删
- `statistics/pbo.py` (280 行) — 需补 8 个 test（normal/boundary/insufficient/deterministic）

### T3: 4 个文件极薄覆盖 `[复核 2026-07-21: 未重新核实]`

- `gates/dsr_gate.py`: 仅 1 个 test 引用
- `gates/quality_gate.py`: 仅 `test_eval_backward_compat.py` 引用
- `statistics/regime/classifier.py`: 无直接 test
- `statistics/composite/clustering.py`: 仅 1 个间接 test

---

## 修复优先级矩阵

> ⚠️ 本表是 2026-07-07 审计时的原始规划，大部分已完成（见上方逐条 `[复核 2026-07-21: ...]`
> 标签与 TL;DR 表）。保留在此仅作历史参考，**排期请以文首「复核结论 TL;DR」表为准**。

| Bug ID | 严重度 | 修复难度 | 影响面 | 推荐先做 | 2026-07-21 状态 |
|--------|-------|---------|-------|---------|----------------|
| A1, A2 | P0 致命 | 简单（已修） | 评估主流程 | ✅ 已修 | ✅ 确认已修 |
| B1 (CrossAsset) | P1 | 简单 | 证书可信度 | ⭐ | ✅ 已修 |
| B2 (WQ mock) | P1 | 简单 | 证书可信度 | ⭐ | ✅ 已修 |
| B3 (Calibration) | P1 | 中等 | 证书可信度 | ⭐ | ✅ 已修 |
| B4 (CrossPool) | P1 | 中等 | 证书可信度 | ⭐ | ✅ 已修 |
| B5 (gate 不全开) | P1 | 简单 | 用户体验 | ⭐⭐ | 🟡 部分（1→6 个） |
| C1 (Stage enum) | P2 | 静默崩溃 | 死代码 | 删 | 🔴 仍存在，仍有真实调用方 |
| C2 (Registry 吞异常) | P2 | 简单 | 静默 bug | ⭐ | ✅ 已修 |
| C5 (Adversarial 满分) | P3 | 简单 | 语义反直觉 | 可选 | ✅ 已修 |
| D1-D3 (死代码) | P3 | 中等 | 维护成本 | ⭐⭐ | 🟡 混合（D1.1/D1.2 仍在，D1.7/D1.8 已处理） |
| E1 (49 处 read_parquet) | P3 | 复杂 | 架构污染 | 分批 | 🟡 点名文件已改善 + 已加冻结守卫 |
| F1-F4 (重复实现) | P3 | 复杂 | 维护成本 | 分批 | 🔴 F1/F3 仍在，F4 部分缓解 |
| G1-G3 (导出问题) | P3 | 简单 | 用户体验 | ⭐ | 🟡 G1 已修，G2 仍在，G3 非 bug |

---

## 当前修复状态（2026-07-21 复核后）

- ✅ 已修复/已解决：A1, A2, B1, B2, B3, B4, C2, C3, C4, C5, D1.7（搬迁）, D1.8, E3, E4, G1, H4
- 🟡 部分修复：B5（1→6 个默认 gate）, E1（两处点名文件已改善，全库范围仍广——已加冻结守卫测试防新增）, F4（loader.py 已迁移，factor_loader.py 未核实）
- 🔴 仍开放（值得排期）：**C1/D1.1**（strategy_lifecycle Stage enum 崩溃 bug，有真实调用方）, D1.2（死代码可删）, E2（builder.py 自算指标）, F1（factor_comparison 重复未合并）, F3（双评估管道并存）, G2（动态 __all__ 泄露）, T1（gate 测试覆盖黑洞，15 个 gate 仅 1 个有专属 test）, H3（monitoring.py 872 行未处理）
- ⚪ 未重新核实：D2, D3/H2（部分）, F2, H1, T2, T3
- 本次同步新增的架构守卫：`tests/test_architecture.py::test_no_new_read_parquet_bypass`——冻结现有 read_parquet 直连点为基线，禁止新增（见项目根 CLAUDE.md 数据存储规范）

---

## 验证命令清单

```bash
# A1 验证
uv run python3 -c "from analysis_v2.evaluation.statistics._types import EvaluationResult; print(EvaluationResult(factor_name='x').to_dict())"

# A2 验证
uv run python3 -c "
import numpy as np, pandas as pd
from analysis_v2.evaluation.statistics.factor_returns import compute_factor_returns
factor = {'f1': pd.DataFrame(np.random.randn(100,5), index=pd.date_range('2026-01-01', periods=100), columns=list('ABCDE'))}
ret = pd.DataFrame(np.random.randn(100,5), index=factor['f1'].index, columns=factor['f1'].columns)
print(compute_factor_returns(factor, ret).columns.tolist())
"

# 死代码扫描
grep -rn "compute_pbo_monte_carlo\|out_of_sample_test\|run_comprehensive_validation" analysis_v2/ tests/ scripts/ --include="*.py" | grep -v "evaluation/statistics/" | wc -l

# 跑全量 evaluation test
pytest tests/evaluation/ -v -m "not slow and not network"

# ruff 验证
ruff check analysis_v2/evaluation/
mypy analysis_v2/evaluation/
``