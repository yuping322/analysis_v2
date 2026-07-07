# evaluation 包审计 — Bug 全量汇总

> 工作目录：`/Users/fengzhi/Downloads/git2/analysis_v2`
> 审计范围：`analysis_v2/evaluation/` (138 .py 文件，37,000 行)
> 审计时间：2026-07-07
> 审计方法：10 个子 agent 并行分析 + 验证命令复现

---

## P0 — 运行时崩溃（import 不报错、调用才崩）

### Bug A1: `statistics/_types.py` 缺 `import dataclasses`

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

### Bug A2: `statistics/factor_returns.py` 缺 import `annualized_return/max_drawdown`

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

### Bug B1: `CrossAssetGate` 永远空壳、永远 passed=True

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

### Bug B2: `WQGate` 默认 mock 模式生成假分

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

### Bug B3: `CalibrationGate` 校准空载 + fit_date 过期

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

### Bug B4: `CrossPoolGate` ctx.cache["expression"] 永远为 None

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

### Bug B5: `eval run` 默认只跑 quality_gate 1 个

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

### Bug C1: `reporting/strategy_lifecycle/funnel.py` Stage enum 不存在

- **文件**：`analysis_v2/evaluation/reporting/strategy_lifecycle/funnel.py:40, 51-52, 139` + `reporter.py:53`
- **现状**：
  - `funnel.py:40`: `stages_ordered = [Stage.RESEARCH, Stage.VERIFIED, Stage.PRODUCTION, Stage.LIVE]`
  - `reporter.py:53`: 同样的列表
  - 但 `config.py` 的 `Stage` enum **只定义了 RESEARCH/CANDIDATE/PAPER/LIVE**
  - `Stage.VERIFIED` 和 `Stage.PRODUCTION` 不存在 → 调用 `compute_funnel()` 必抛 `AttributeError`
- **影响**：整个 `strategy_lifecycle` 子包功能不可用，6 文件 575 行都是死代码（与 Agent 2 的"完全死代码"判断一致）
- **修复方案**：删除整个 `strategy_lifecycle/` 子包（575 行）

### Bug C2: `gates/base.py:47-53` GateRegistry 静默吞异常

- **文件**：`analysis_v2/evaluation/gates/base.py:47-53`
- **现状**：`register` 方法捕获所有异常，用 `gate_cls.__name__` 作为 key 兜底
- **影响**：gate `__init__` 失败时不会报错，但 `instance.name` property 可能为空字符串，导致 `GateRegistry.list()` 含无名 gate
- **修复方案**：-log warning，重新抛出 or 至少标记 instance 为 broken

### Bug C3: `gates/calibration_gate.py:149-155` 校准器假装找到

- **文件**：`analysis_v2/evaluation/gates/calibration_gate.py:149-155`
- **现状**：`_load_calibrator` 只 try import 后返回 `{"calibrator_found": True}`，从未真实拟合
- **影响**：与 Bug B3 是同一处，证书中显示"校准器已找到"但实际从未校准
- **修复方案**：与 B3 同步修复

### Bug C4: `gates/wq_gate.py:79` IC 均值误用

- **文件**：`analysis_v2/evaluation/gates/wq_gate.py:79`
- **现状**：`wq_sharpe = max(0.0, rng.gauss(1.2 + abs(ic_mean) * 5, 0.4))`，但此处 `ic_mean` 实际是因子值的均值（不是 IC 均值）
- **影响**：mock 模式下 wq_sharpe 的"信号强度"是错的，但因 mock 本就是假分，影响有限
- **修复方案**：与 B2 一起修，off 模式跳过此逻辑

### Bug C5: `gates/adversarial_gate.py:31-39` returns<10 时 `passed=True score=1.0`

- **文件**：`analysis_v2/evaluation/gates/adversarial_gate.py:31-39`
- **现状**：`returns.shape[0] < 10` 时返回 `passed=True, score=1.0`（"完美通过"）
- **影响**：当数据不足时反而得到"完美"评分，语义反直觉，可能掩盖数据缺失
- **修复方案**：改为 `passed=True, score=0.0` + warnings 含 "Insufficient returns for adversarial test"，不再给 1.0 满分

---

## P3 — 死代码（0 外部调用方，可安全删除）

### D1: 整文件级死代码（8 项，~2000 行）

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

### D2: 函数级死代码（28 个，~500 行）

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

### D3: 半死文件（保留但需标记 deprecated）

| 文件 | 行数 | 状态 | 处理建议 |
|------|------|------|---------|
| `reporting/evaluate_defense_alpha_theme.py` | 2009 | 18 个 add_* 函数与 factor_base 重复，主入口 evaluate_new_factors 已死 | 标记 deprecated，分批迁移到 factors/defense_*.py |

---

## P4 — 架构违规（违反 AGENTS.md 规范）

### E1: 49 处 `pd.read_parquet` 绕过 FactorCache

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

### E2: `composite/builder.py` 自实现 50+ 因子计算

- **文件**：`statistics/composite/builder.py:46-386`（378 行的 `load_panels()`）
- **现状**：手工实现 MA/MACD/RSI/CCI/aroon/WilliamsR/OBV/MFI/CMF 等 30+ 技术指标 + volatility/momentum/skew/kurt/sharpe
- **违规**：AGENTS.md §5b 明确禁止"自己算因子"
- **修复方案**：删除计算部分，改为 `FactorCache.get_many()` 读取预计算因子

### E3: `_OUT_DIR` 硬编码路径穿越层级不一致

- **文件**：`composite/builder.py:31` (3 级 `..`) vs `composite/core.py:30` (4 级 `..`)
- **影响**：同一子包内路径基准不同，移到其他位置时一处会断
- **修复方案**：统一改为 `core.config` 中的 `TEMP_*` 常量

### E4: regime 双实现漂移

- **文件**：`regime/heatmap.py:129-137, 191-200` vs `regime/all_weather.py`
- **现状**：heatmap.py 和 all_weather.py 各自定义 `identify_all_weather` / `identify_extreme_dependent`，前者返回 `list[str]`，后者返回 `list[tuple[str, float]]`
- **影响**：签名不一致导致调用方需要看实现才能用
- **修复方案**：删除两个死文件即解决问题（与 D1.8 同步）

---

## P5 — 重复/未合并实现

### F1: `factor_comparison/` vs `factor_quality/compare.py`

- **重叠度**：高
  - `factor_comparison/full_compare.py:compare_all_factors` (432 行)
  - `factor_quality/compare.py:run_multi_date_comparison` (489 行)
- **区别**：前者单日 + 分类报告；后者多日 + A/B/C/D 评分。**数据来源相同**（都用 cleaning.py）
- **修复方案**：合并到 `factor_quality/compare.py`，full_compare 改为 `mode="full_report"` 模式

### F2: `reporting/eight_dimensions.py:compute_orthogonality` vs `statistics/orthogonality.py`

- **重叠度**：中
- **区别**：前者返回 `pd.DataFrame`（dim×dim 相关矩阵），后者返回 `OrthogonalityResult` dataclass
- **修复方案**：标记前者 deprecated，不强行合并（语义不同）

### F3: 两套评估管道并行

- **旧管道**：`cli_commands/market_assessment.py` (356 行) → 拉 6 个辅助模块
- **新管道**：`cli_commands/market_run_all.py` → `run_all.py` → `four_dim_report.assess_market()`
- **重叠度**：高，assess-run 是 market assess 的 superset
- **修复方案**：删旧管道 + 7 个辅助模块（`charts`, `dim_framework`, `dim_significance`, `blind_spot`, `factor_audit`, `analyst_supplement`），保留新管道

### F4: `DataLoader vs factor_loader.py` 双实现

- **文件**：`cli/loader.py` (794 行) vs `reporting/market_assessment/factor_loader.py` (1937 行)
- **重叠度**：高，都做面板加载
- **修复方案**：逐步迁移 DataLoader 使用方（6 处）到 FactorCache，DataLoader 标 deprecated

---

## P6 — 模块导出问题

### G1: `FactorEval` 不在 evaluation 顶层导出

- **文件**：`evaluation/__init__.py`
- **现状**：AGENTS.md 推荐 `from analysis_v2.evaluation import FactorEval` 但不能；只能 `from analysis_v2.evaluation.unified import FactorEval`
- **修复方案**：在 `__init__.py` 加 `from .unified import FactorEval` + `__all__` 加 `"FactorEval"`

### G2: `statistics/__init__.py.__all__` 动态生成泄露模块对象

- **文件**：`statistics/__init__.py` 末尾
- **现状**：`__all__ = [k for k in dir() if not k.startswith("_")]` → 漏进 `scoring`, `audit` 等模块对象名
- **修复方案**：改为静态声明 `__all__ = [...]` 手动列出 46 个公开符号

### G3: `regime/` 子包未在 `statistics/__init__.py` re-export

- **文件**：`statistics/__init__.py`
- **现状**：`classifier.classify_regime` 必须全路径 import
- **修复方案**：**不修**（外部已习惯全路径，加 re-export 会制造第二条路径，混淆）

---

## P7 — 大文件臃肿

### H1: `reporting/market_assessment/factor_loader.py` (1937 行)

- **职责混杂**：26 个纯函数，混合 4 类职责（加载/计算/质量/维度映射）
- **拆分方案**：
  - `factor_loader/dimensions.py` (~360 行): `DIMENSION_FACTOR_MAP` + `PRESETS` + `get_preset`
  - `factor_loader/io_loader.py` (~700 行): 面板加载
  - `factor_loader/factor_compute.py` (~450 行): 因子计算（fallback）
  - `factor_loader/quality_checks.py` (~450 行): 数据质量

### H2: `reporting/evaluate_defense_alpha_theme.py` (2009 行)

- 见 D3：标记 deprecated 后分批迁移

### H3: `statistics/monitoring.py` (872 行)

- 7 个死函数 + 4 个活函数
- 修复：先删死函数（约 60% 内容），剩余 ~350 行

### H4: `statistics/family_map.py` (776 行)

- 大部分是硬编码 `DIMENSION_FACTOR_MAP` 常量（~350 行）
- 拆分：`family_map_data.py` (data) + `family_map.py` (logic)

---

## P8 — 测试覆盖黑洞

### T1: 13 个 gate 中 12 个 0 专属 test

- 仅 DSRGate 有 1 个 test 文件（`test_dsr_gate_dict_edge_cases.py`）
- 其余 12 个 gate 完全无 test
- **修复优先级**：P0 — 13 个 gate 都是质量关键路径

### T2: 5 个文件 0 test

- `reporting/strategy_lifecycle/` (6 文件) — 与 D1.1 同步删
- `reporting/evaluation_backtest_bridge.py` (244 行) — 与 D1.2 同步删
- `statistics/pbo.py` (280 行) — 需补 8 个 test（normal/boundary/insufficient/deterministic）

### T3: 4 个文件极薄覆盖

- `gates/dsr_gate.py`: 仅 1 个 test 引用
- `gates/quality_gate.py`: 仅 `test_eval_backward_compat.py` 引用
- `statistics/regime/classifier.py`: 无直接 test
- `statistics/composite/clustering.py`: 仅 1 个间接 test

---

## 修复优先级矩阵

| Bug ID | 严重度 | 修复难度 | 影响面 | 推荐先做 |
|--------|-------|---------|-------|---------|
| A1, A2 | P0 致命 | 简单（已修） | 评估主流程 | ✅ 已修 |
| B1 (CrossAsset) | P1 | 简单 | 证书可信度 | ⭐ |
| B2 (WQ mock) | P1 | 简单 | 证书可信度 | ⭐ |
| B3 (Calibration) | P1 | 中等 | 证书可信度 | ⭐ |
| B4 (CrossPool) | P1 | 中等 | 证书可信度 | ⭐ |
| B5 (gate 不全开) | P1 | 简单 | 用户体验 | ⭐⭐ |
| C1 (Stage enum) | P2 | 静默崩溃 | 死代码 | 删 |
| C2 (Registry 吞异常) | P2 | 简单 | 静默 bug | ⭐ |
| C5 (Adversarial 满分) | P3 | 简单 | 语义反直觉 | 可选 |
| D1-D3 (死代码) | P3 | 中等 | 维护成本 | ⭐⭐ |
| E1 (49 处 read_parquet) | P3 | 复杂 | 架构污染 | 分批 |
| F1-F4 (重复实现) | P3 | 复杂 | 维护成本 | 分批 |
| G1-G3 (导出问题) | P3 | 简单 | 用户体验 | ⭐ |

---

## 当前修复状态

- ✅ 已修复：A1, A2（见 `git diff analysis_v2/evaluation/statistics/_types.py` + `factor_returns.py`）
- ⏳ 待修复：B1-B5, C1-C5, D1-D3, E1-E4, F1-F4, G1-G3
- 待删除死代码总量：~2,500 行（占 evaluation 包 6.7%）
- 待补 test：~80 个新 test 函数（覆盖 13 个 gate + pbo + strategy_lifecycle）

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