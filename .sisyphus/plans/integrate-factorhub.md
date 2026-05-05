# Integrate FactorHub Core Capabilities into analysis_v2

## TL;DR

> **Quick Summary**: Port 6 FactorHub core modules (backtesting, GA mining, factor generator, formula compiler, portfolio optimization, strategy system) into analysis_v2 as pure pandas/numpy library code, following TDD with optional dependency groups.
> 
> **Deliverables**:
> - `analysis_v2/backtesting/` — VectorBT-based single/multi-factor backtesting
> - `analysis_v2/mining/` — DEAP-based genetic algorithm factor discovery
> - `analysis_v2/generation/` — Combinatorial factor generator
> - `analysis_v2/formula/` — 通达信 MyLanguage formula compiler
> - `analysis_v2/portfolio/` — Factor exposure, industry exposure, weight optimization
> - `analysis_v2/strategies/` — Pre-built strategy templates (equal-weight, market-cap, momentum, mean-reversion)
> 
> **Estimated Effort**: Large (16+ tasks across 6 waves)
> **Parallel Execution**: YES — 5 waves + Final Verification
> **Critical Path**: Wave 1 (foundation) → Wave 2 (backtesting+portfolio) → Wave 3 (mining) → Wave 4 (generation+strategies) → Wave 5 (formula) → Final

---

## Context

### Original Request
用户要求将 FactorHub 的核心能力整合到当前 analysis_v2 项目中，反之前讨论的"将 evaluation 模块整合到 FactorHub"方向。经过全面对比分析，确定 FactorHub 有 6 个模块可以显著增强 analysis_v2 的能力。

### Interview Summary
**Key Discussions**:
- **集成范围**: 全部 6 个模块（回测、遗传算法挖掘、因子生成器、公式编译器、组合优化、策略系统）
- **集成方式**: 重构为纯 pandas/numpy 库，剥离 FastAPI/SQLAlchemy 依赖
- **回测引擎**: 移植 FactorHub 的 VectorBT 封装（已有 833 行成熟代码）
- **测试策略**: TDD，先写测试定义接口
- **模块放置**: 独立子目录 `analysis_v2/{backtesting,mining,generation,formula,portfolio,strategies}/`
- **依赖管理**: 可选依赖组 `[backtesting]`, `[mining]`

**Research Findings**:
- analysis_v2 已具备：48 个因子文件、complete evaluation pipeline、27 个信号类型、ML 模块、实时引擎
- FactorHub 回测代码（833 行）引用自身的 factor_service、data_service — 需要全部摘除
- FactorHub 遗传算法挖掘（717 行）依赖 factor_generator 和 factor_validation — 需要解耦
- analysis_v2 已有 `jk2bt` 在 pyproject.toml 的 prod 依赖中，但未实际使用
- FactorHub 大量服务间相互引用（如 analysis_service → factor_service → data_service），重构时需建立清晰接口

### Self-Review Gap Analysis (替代 Metis)
**Identified Gaps** (已处理):
- 数据格式适配: FactorHub 用专有服务层，analysis_v2 用 DataSource 接口 → 所有新模块需通过 DataSource 抽象层获取数据
- 循环依赖: FactorHub 各 service 间相互引用 → 新模块间通过 types.py 定义接口契约，避免直接依赖
- 测试数据: 回测需要历史行情 fixtures → Wave 1 包含测试数据生成
- 公式编译器依赖: TA-Lib 已在 analysis_v2 依赖中
- 策略系统命名冲突: FactorHub 用 "strategy"，analysis_v2 已有 signals/（信号） → 策略系统放 `strategies/`，与 signals 区分

---

## Work Objectives

### Core Objective
将 FactorHub 的 6 个核心模块重构为纯 Python 库代码，无缝集成到 analysis_v2 生态中，填补回测和因子挖掘的关键空白。

### Concrete Deliverables
- `analysis_v2/backtesting/` — 单因子分层回测 + 多因子组合回测
- `analysis_v2/mining/` — DEAP 遗传算法自动因子发现
- `analysis_v2/generation/` — 二元组合 + 统计变换因子生成
- `analysis_v2/formula/` — 通达信 MyLanguage 语法解析 + 编译
- `analysis_v2/portfolio/` — 因子暴露分析 + 行业暴露 + 权重优化
- `analysis_v2/strategies/` — 4 种预置策略模板
- `pyproject.toml` — 新增 `[backtesting]`, `[mining]` 可选依赖组
- `analysis_v2/__init__.py` — 暴露新模块公共 API
- `tests/` — 每个模块的 TDD 测试

### Definition of Done
- [ ] `pytest tests/backtesting/ tests/mining/ tests/generation/ tests/formula/ tests/portfolio/ tests/strategies/` 全部通过
- [ ] `python -c "from analysis_v2 import BacktestEngine, GeneticMiner, FactorGenerator, FormulaCompiler, PortfolioAnalyzer"` 无报错
- [ ] 所有新模块可通过 DataSource 接口获取数据（不直接依赖具体数据源）
- [ ] `uv sync --group backtesting && uv sync --group mining` 正确安装可选依赖

### Must Have
- VectorBT 回测引擎（单因子分层 + 多因子组合）
- DEAP 遗传算法因子挖掘
- 因子生成器（二元组合 + 统计变换）
- 通达信公式编译器
- 所有模块 TDD 测试覆盖

### Must NOT Have (Guardrails)
- ❌ FastAPI/SQLAlchemy/数据库依赖 — 纯库模式，不引入 Web 框架
- ❌ 重复 FactorHub 的 Web UI — analysis_v2 是库不是应用
- ❌ 服务层相互引用 — 模块间通过 types.py 接口通信
- ❌ 硬编码数据源 — 全部通过 DataSource 接口
- ❌ 引入 akshare 依赖 — 使用 analysis_v2 已有 data 层
- ❌ 直接复制粘贴 FactorHub 代码 — 必须适配 analysis_v2 的接口规范

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed. No exceptions.

### Test Decision
- **Infrastructure exists**: YES (pytest + pytest-cov, analysis_v2 tests/ directory)
- **Automated tests**: TDD — each task follows RED (failing test) → GREEN (minimal impl) → REFACTOR
- **Framework**: pytest

### QA Policy
Every task MUST include agent-executed QA scenarios. Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **API/Library**: Use Bash (python REPL) — Import module, call functions, compare output
- **CLI**: Use interactive_bash (tmux) — Run pytest, validate test output

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — types + data interface + test fixtures):
├── Task 1: Module type definitions + interface contracts [quick]
├── Task 2: Test data fixtures (market data, factor data generators) [quick]
├── Task 3: pyproject.toml optional dependency groups [quick]
└── Task 4: DataSource adapter for new modules [quick]

Wave 2 (After Wave 1 — backtesting + portfolio, MAX PARALLEL):
├── Task 5: Backtesting engine core (single factor) [deep]
├── Task 6: Backtesting engine extended (multi-factor, strategy comparison) [deep]
├── Task 7: Portfolio analysis module [unspecified-high]
└── Task 8: Strategy base class + 4 strategy templates [quick]

Wave 3 (After Wave 2 — GA mining, depends on backtesting + generator):
├── Task 9: Factor generator module [unspecified-high]
├── Task 10: Genetic algorithm mining core [deep]
└── Task 11: GA mining integration with evaluation pipeline [deep]

Wave 4 (After Wave 3 — formula compiler):
├── Task 12: Formula compiler — MyLanguage lexer/parser [unspecified-high]
├── Task 13: Formula compiler — integration with factor compute [unspecified-high]

Wave 5 (After Wave 3-4 — integration + export):
├── Task 14: __init__.py public API exposure [quick]
├── Task 15: Cross-module integration tests [unspecified-high]
└── Task 16: Documentation + usage examples [quick]

Wave FINAL (After ALL tasks — 4 parallel reviews):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)

Critical Path: Task 1 → Task 5 → Task 9 → Task 10 → Task 14 → Task 15 → F1-F4
Max Concurrent: 4 (Waves 1-2)
```

### Agent Dispatch Summary
- **Wave 1**: 4 × `quick`
- **Wave 2**: 2 × `deep`, 1 × `unspecified-high`, 1 × `quick`
- **Wave 3**: 2 × `deep`, 1 × `unspecified-high`
- **Wave 4**: 2 × `unspecified-high`
- **Wave 5**: 1 × `quick`, 1 × `unspecified-high`, 1 × `quick`
- **FINAL**: 1 × `oracle`, 2 × `unspecified-high`, 1 × `deep`

---

## TODOs

- [ ] 1. Module type definitions + interface contracts

  **What to do**:
  - Create shared type definitions for all 6 new modules in a single types file
  - Define interface contracts (ABC) for key abstractions:
    - `BacktestEngine` interface (run, get_metrics, get_equity_curve)
    - `FactorMiner` interface (mine, get_population, get_pareto_front)
    - `FactorGenerator` interface (generate, get_expressions)
    - `FormulaCompiler` interface (compile, validate)
  - Define shared result dataclasses used across modules:
    - `BacktestResult` (equity_curve, metrics, trades)
    - `MiningResult` (best_factors, fitness_history, generation_stats)
    - `GenerationResult` (expressions, metadata)
    - `CompilationResult` (ast, warnings, errors)
  - Coordinate with existing `evaluation/types.py` to avoid duplication
  - File: `analysis_v2/types_integration.py` or extend existing types modules

  **Must NOT do**:
  - Don't create separate types files per module — keep shared types centralized
  - Don't duplicate types already defined in `evaluation/types.py`

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Type definitions are low-complexity, well-scoped dataclass creation
  - **Skills**: []
  - **Skills Evaluated but Omitted**: None needed — pure typing work

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2, 3, 4)
  - **Blocks**: Tasks 5-16 (all downstream modules)
  - **Blocked By**: None (can start immediately)

  **References**:
  - `analysis_v2/evaluation/types.py:1-296` — Existing type patterns (dataclass + Enum style, `from __future__ import annotations`, TYPE_CHECKING guard)
  - `analysis_v2/evaluation/__init__.py:20-48` — Public type exports pattern to follow
  - `analysis_v2/core/types.py` — Core module type conventions
  - FactorHub `backend/services/vectorbt_backtest_service.py:36-55` — BacktestEngine parameters (initial_capital, commission, slippage)
  - FactorHub `backend/services/genetic_factor_mining_service.py:27-61` — Mining params (population_size, n_generations, cx_prob, mut_prob)

  **Acceptance Criteria**:
  - [ ] `analysis_v2/types_integration.py` exists with 4+ ABC interfaces and 4+ result dataclasses
  - [ ] All types importable: `python -c "from analysis_v2.types_integration import BacktestEngine, FactorMiner, FactorGenerator, FormulaCompiler"`
  - [ ] No type duplication with `evaluation/types.py`

  **QA Scenarios**:
  ```
  Scenario: Happy path — import and instantiate type classes
    Tool: Bash (python REPL)
    Preconditions: types_integration.py created
    Steps:
      1. Run: python -c "from analysis_v2.types_integration import BacktestResult; r = BacktestResult(total_return=0.15, sharpe_ratio=1.2, max_drawdown=-0.08, equity_curve=[1.0, 1.05, 1.15], annual_return=0.20, win_rate=0.55)"
      2. Assert: r.sharpe_ratio == 1.2
      3. Assert: len(r.equity_curve) == 3
    Expected Result: No import errors, dataclass instantiation works
    Evidence: .sisyphus/evidence/task-1-types-import.txt

  Scenario: Failure — ABC cannot be instantiated
    Tool: Bash (python REPL)
    Preconditions: ABC interfaces defined
    Steps:
      1. Run: python -c "from analysis_v2.types_integration import BacktestEngine; e = BacktestEngine()"
      2. Assert: TypeError raised (cannot instantiate abstract class)
    Expected Result: TypeError with message about abstract methods
    Evidence: .sisyphus/evidence/task-1-abc-error.txt
  ```

  **Commit**: YES
  - Message: `feat(types): add integration type definitions and interfaces`
  - Files: `analysis_v2/types_integration.py`

- [ ] 3. pyproject.toml optional dependency groups

  **What to do**:
  - Add `[backtesting]` optional dependency group: `vectorbt>=0.25.0`
  - Add `[mining]` optional dependency group: `DEAP>=1.3.0`
  - Add `[integration]` meta-group combining: `backtesting`, `mining`
  - Verify `TA-Lib`, `statsmodels` already in existing dependency groups
  - Add `vectorbt` and `DEAP` with version constraints matching FactorHub's
  - Ensure `pip install analysis_v2[backtesting]` and `pip install analysis_v2[mining]` work
  - File: `pyproject.toml`

  **Must NOT do**:
  - Don't add to core `dependencies` — must remain optional
  - Don't change existing dependency version constraints

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single-file config change with known versions
  - **Skills**: []
  - **Skills Evaluated but Omitted**: None

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 4)
  - **Blocks**: Tasks 5-16 (modules need correct dependency declarations)
  - **Blocked By**: None

  **References**:
  - `pyproject.toml:16-66` — Existing optional dependency groups pattern
  - FactorHub `pyproject.toml:19-20` — DEAP version constraint
  - FactorHub `pyproject.toml:20` — VectorBT version constraint

  **Acceptance Criteria**:
  - [ ] `pyproject.toml` contains `[backtesting]` and `[mining]` groups
  - [ ] `pip install -e ".[backtesting]"` installs vectorbt without errors
  - [ ] `pip install -e ".[mining]"` installs DEAP without errors

  **QA Scenarios**:
  ```
  Scenario: Happy path — install optional deps
    Tool: Bash (pip)
    Preconditions: pyproject.toml updated
    Steps:
      1. Run: pip install -e ".[backtesting]" 2>&1 | tail -5
      2. Run: python -c "import vectorbt as vbt; print(vbt.__version__)"
      3. Assert: vectorbt version printed, no ImportError
    Expected Result: Successful import
    Evidence: .sisyphus/evidence/task-3-deps-install.txt

  Scenario: Negative — import without optional deps should give clear error
    Tool: Bash (python REPL)
    Preconditions: DEAP not installed
    Steps:
      1. Run: python -c "from analysis_v2.mining import GeneticMiner"
      2. Assert: ImportError with message mentioning "pip install analysis_v2[mining]"
    Expected Result: Clear actionable error message
    Evidence: .sisyphus/evidence/task-3-missing-dep.txt
  ```

  **Commit**: YES
  - Message: `build(deps): add backtesting and mining optional dependency groups`
  - Files: `pyproject.toml`

- [ ] 4. DataSource adapter layer for new modules

  **What to do**:
  - Create adapter that bridges analysis_v2's DataSource interface to new modules
  - Convert analysis_v2 data format (MultiIndex DataFrame / panel) to format expected by backtesting and mining modules
  - Key adapter functions:
    - `prepare_ohlcv_for_backtest(symbols, start, end)` → OHLCV DataFrame
    - `prepare_factor_for_backtest(factor_name, symbols, start, end)` → factor panel
    - `prepare_universe_for_mining(universe, start, end)` → combined factor + returns data
  - Ensure adapter works with both `DataCache` and `DataSource` backends
  - File: `analysis_v2/core/interfaces/data_adapter.py`

  **Must NOT do**:
  - Don't create new data fetching logic — route everything through existing DataSource
  - Don't assume specific data backend (DuckDB, Parquet, etc.)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Adapter pattern with clear input/output contracts
  - **Skills**: []
  - **Skills Evaluated but Omitted**: None

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 3)
  - **Blocks**: Tasks 5, 7, 9, 10 (all modules need data access)
  - **Blocked By**: None (uses existing DataSource)

  **References**:
  - `analysis_v2/core/interfaces/` — Existing interface patterns
  - `analysis_v2/data/` — DataSource API surface
  - `analysis_v2/evaluation/data.py` — Existing panel building (align_panels, build_factor_panel)

  **Acceptance Criteria**:
  - [ ] `analysis_v2/core/interfaces/data_adapter.py` with 3+ adapter functions
  - [ ] Each function returns pandas DataFrame in correct format
  - [ ] Integration test: adapter works with fixtures from Task 2

  **QA Scenarios**:
  ```
  Scenario: Happy path — adapter returns correct data format
    Tool: Bash (python REPL)
    Preconditions: Task 2 fixtures available
    Steps:
      1. Run: python -c "
        from tests.fixtures_integration import sample_ohlcv_data
        from analysis_v2.core.interfaces.data_adapter import validate_backtest_data
        df = sample_ohlcv_data()
        result = validate_backtest_data(df)
        print(result)
        "
      2. Assert: result == {"valid": True, "issues": []}
    Expected Result: Data validation passes
    Evidence: .sisyphus/evidence/task-4-adapter.txt
  ```

  **Commit**: YES
  - Message: `feat(core): add DataSource adapter for integration modules`
  - Files: `analysis_v2/core/interfaces/data_adapter.py`

---

- [ ] 5. Backtesting engine — single factor backtesting (TDD)

  **What to do**:
  - **RED phase**: Write test `tests/backtesting/test_single_factor.py`:
    - Test: single factor quantile backtest returns valid equity curve
    - Test: long-only vs long-short direction produce correct signals
    - Test: commission and slippage correctly reduce returns
    - Test: edge case — empty data returns empty result gracefully
    - Test: edge case — single stock universe
  - **GREEN phase**: Port FactorHub `vectorbt_backtest_service.py` core logic:
    - `single_factor_backtest()` — factor quantile-based stock selection
    - `calculate_metrics()` — total return, annual return, sharpe, max drawdown, win rate, calmar
    - Strip FastAPI/DB dependencies, use DataSource adapter from Task 4
    - Use VectorBT's `Portfolio.from_signals()` for core computation
  - **REFACTOR phase**: Extract `BacktestMetrics` dataclass, ensure pure functions
  - File: `analysis_v2/backtesting/engine.py`, `analysis_v2/backtesting/metrics.py`

  **Must NOT do**:
  - Don't copy FactorHub's `__init__` with initial_capital as instance variable — accept as function param
  - Don't call external APIs for data — use DataSource adapter

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Involves porting 833-line service with careful dependency removal, requires understanding VectorBT API and FactorHub's backtest logic
  - **Skills**: []
  - **Skills Evaluated but Omitted**: None

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 6, 7, 8)
  - **Blocks**: Task 6, Task 10 (GA mining uses backtest for fitness evaluation)
  - **Blocked By**: Tasks 1, 4

  **References** (CRITICAL):
  - **Pattern References**: FactorHub `/Users/fengzhi/Downloads/git/FactorHub/backend/services/vectorbt_backtest_service.py:36-200` — Single factor backtest logic (quantile ranking, signal generation, Portfolio.from_signals, metrics calculation)
  - **Pattern References**: FactorHub `/Users/fengzhi/Downloads/git/FactorHub/backend/services/vectorbt_backtest_service.py:200-400` — Metrics computation (sharpe, drawdown, win_rate, calmar)
  - **Type References**: `analysis_v2/types_integration.py` (from Task 1) — BacktestEngine ABC, BacktestResult dataclass
  - **Data References**: `analysis_v2/core/interfaces/data_adapter.py` (from Task 4) — Data preparation functions
  - **External References**: VectorBT docs `https://vectorbt.dev/api/portfolio/base/#vectorbt.portfolio.base.Portfolio.from_signals` — Portfolio construction API
  - **Test References**: `tests/fixtures_integration.py` (from Task 2) — sample_ohlcv_data, sample_factor_panel

  **Acceptance Criteria**:
  - [ ] Test file: `tests/backtesting/test_single_factor.py` with 5+ test cases
  - [ ] `pytest tests/backtesting/test_single_factor.py -v` → 5 passed
  - [ ] `python -c "from analysis_v2.backtesting import single_factor_backtest; help(single_factor_backtest)"` shows docstring

  **QA Scenarios**:
  ```
  Scenario: Happy path — basic single factor backtest
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-4 complete, test fixtures available
    Steps:
      1. Run:
         python -c "
         from tests.fixtures_integration import sample_ohlcv_data, sample_factor_panel
         from analysis_v2.backtesting.engine import single_factor_backtest
         ohlcv = sample_ohlcv_data()
         factor = sample_factor_panel()['test_factor']
         result = single_factor_backtest(ohlcv, factor, factor_name='test',
                                          initial_capital=1000000, n_quantiles=5)
         print(f'total_return={result.total_return:.4f}')
         print(f'sharpe_ratio={result.sharpe_ratio:.4f}')
         print(f'max_drawdown={result.max_drawdown:.4f}')
         print(f'equity_curve_len={len(result.equity_curve)}')
         assert len(result.equity_curve) > 0, 'Empty equity curve'
         "
      2. Assert: Equity curve has entries, metrics are reasonable floats
    Expected Result: BacktestResult with non-empty equity curve, valid metrics
    Evidence: .sisyphus/evidence/task-5-single-factor.txt

  Scenario: Edge case — empty/invalid data
    Tool: Bash (python REPL)
    Preconditions: Same as above
    Steps:
      1. Run:
         python -c "
         import pandas as pd
         from analysis_v2.backtesting.engine import single_factor_backtest
         result = single_factor_backtest(pd.DataFrame(), pd.Series(),
                                          factor_name='empty')
         print(f'total_return={result.total_return}')
         assert result.total_return == 0.0
         "
      2. Assert: Graceful handling, returns zero-filled result
    Expected Result: No exception, returns BacktestResult with zeros
    Evidence: .sisyphus/evidence/task-5-edge-empty.txt
  ```

  **Commit**: YES (squash with Task 6 after GREEN phase)
  - Message: `feat(backtesting): add single factor vectorbt backtesting engine`
  - Files: `analysis_v2/backtesting/__init__.py`, `analysis_v2/backtesting/engine.py`, `analysis_v2/backtesting/metrics.py`, `tests/backtesting/test_single_factor.py`

- [ ] 6. Backtesting engine — multi-factor + strategy comparison (TDD)

  **What to do**:
  - **RED phase**: Write tests `tests/backtesting/test_multi_factor.py`:
    - Test: multi-factor composite signal generation
    - Test: strategy comparison (compare 2+ strategies side-by-side)
    - Test: factor weight schemes (equal, IC_IR weighted, custom)
  - **GREEN phase**: Port FactorHub multi-factor and comparison logic:
    - `multi_factor_backtest()` — combine multiple factors into composite signal
    - `compare_strategies()` — run multiple backtests and compare metrics
    - `weight_schemes` — equal weight, IC_IR weighted, Sharpe optimized
  - File: `analysis_v2/backtesting/multi_factor.py`, `analysis_v2/backtesting/comparison.py`

  **Must NOT do**:
  - Don't reinvent VectorBT's built-in portfolio comparison

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Multi-factor logic requires understanding factor interaction, weight schemes
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Task 5)
  - **Parallel Group**: Wave 2 (with Tasks 5, 7, 8)
  - **Blocks**: Task 15 (cross-module integration)
  - **Blocked By**: Task 5

  **References**:
  - FactorHub `vectorbt_backtest_service.py:400-600` — Multi-factor and comparison logic
  - FactorHub `portfolio_analysis_service.py:200-350` — Weight optimization schemes
  - `analysis_v2/backtesting/engine.py` (Task 5) — Single factor engine to compose with
  - `analysis_v2/evaluation/scoring.py:206-230` — IC weight computation (compute_ic_weight)

  **Acceptance Criteria**:
  - [ ] `tests/backtesting/test_multi_factor.py` with 3+ test cases
  - [ ] `pytest tests/backtesting/test_multi_factor.py -v` → 3 passed
  - [ ] `compare_strategies()` returns ranked DataFrame of strategy metrics

  **QA Scenarios**:
  ```
  Scenario: Happy path — multi-factor backtest with IC_IR weighting
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-5 complete
    Steps:
      1. Run multi_factor_backtest with 3 factors and IC_IR weight scheme
      2. Assert: result.equity_curve is longer than single-factor result
      3. Assert: result.metrics includes composite-specific fields
    Expected Result: Combined signal outperforms individual factors
    Evidence: .sisyphus/evidence/task-6-multi-factor.txt
  ```

  **Commit**: YES (squash with Task 5)
  - Message: `feat(backtesting): add multi-factor backtesting and strategy comparison`
  - Files: `analysis_v2/backtesting/multi_factor.py`, `analysis_v2/backtesting/comparison.py`, `tests/backtesting/test_multi_factor.py`

- [ ] 7. Portfolio analysis module (TDD)

  **What to do**:
  - **RED phase**: Write tests `tests/portfolio/test_analyzer.py`:
    - Test: industry exposure calculation from position weights
    - Test: factor exposure calculation from factor values + weights
    - Test: weight optimization produces valid weights summing to 1.0
    - Test: edge case — empty positions returns zero exposures
  - **GREEN phase**: Port FactorHub `portfolio_analysis_service.py`:
    - `calculate_industry_exposure()` — aggregate position weights by industry
    - `calculate_factor_exposure()` — weighted average factor values by position
    - `optimize_weights()` — maximize IC_IR / minimize risk / equal risk contribution
    - `calculate_concentration()` — top-N concentration, HHI index
  - File: `analysis_v2/portfolio/analyzer.py`

  **Must NOT do**:
  - Don't include web-specific visualization code — return DataFrames
  - Don't hardcode industry classification — accept mapping as parameter

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Medium complexity, statistical computation (exposure, concentration, optimization)
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5, 6, 8)
  - **Blocks**: Task 15
  - **Blocked By**: Task 1 (types), Task 4 (data adapter)

  **References**:
  - FactorHub `portfolio_analysis_service.py:1-200` — Industry and factor exposure
  - FactorHub `portfolio_analysis_service.py:200-400` — Weight optimization
  - `analysis_v2/evaluation/neutralization.py` — Existing exposure validation patterns

  **Acceptance Criteria**:
  - [ ] `tests/portfolio/test_analyzer.py` with 4+ test cases
  - [ ] `pytest tests/portfolio/ -v` → all pass
  - [ ] `optimize_weights()` returns weights with np.isclose(sum, 1.0)

  **QA Scenarios**:
  ```
  Scenario: Happy path — full portfolio exposure analysis
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-4 complete
    Steps:
      1. Run: python -c "
        import pandas as pd
        from analysis_v2.portfolio.analyzer import calculate_industry_exposure
        positions = pd.DataFrame({'stock': ['A','B','C'], 'weight': [0.4,0.35,0.25],
                                   'industry': ['Tech','Finance','Tech']})
        exp = calculate_industry_exposure(positions)
        assert abs(exp.get('Tech', 0) - 0.65) < 0.01
        print('PASS: Tech exposure =', exp.get('Tech'))
        "
    Expected Result: Tech exposure ≈ 0.65
    Evidence: .sisyphus/evidence/task-7-portfolio.txt
  ```

  **Commit**: YES
  - Message: `feat(portfolio): add portfolio exposure analysis and weight optimization`
  - Files: `analysis_v2/portfolio/__init__.py`, `analysis_v2/portfolio/analyzer.py`, `tests/portfolio/test_analyzer.py`

- [ ] 8. Strategy system — base class + 4 templates

  **What to do**:
  - Create strategy base class `BaseStrategy` with `generate_signals()` and `get_weights()`
  - Port 4 strategy templates from FactorHub `strategies/`:
    - `EqualWeightStrategy` — equal allocation to all selected stocks
    - `MarketCapWeightStrategy` — weight by market cap
    - `MomentumStrategy` — select top-N by momentum factor
    - `MeanReversionStrategy` — select bottom-N by deviation factor
  - File: `analysis_v2/strategies/base.py`, `analysis_v2/strategies/templates.py`

  **Must NOT do**:
  - Don't couple strategies to specific factor implementations

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Clear templates with simple math, well-defined interface
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5, 6, 7)
  - **Blocks**: Task 15
  - **Blocked By**: Task 1 (types)

  **References**:
  - FactorHub `backend/strategies/` — Strategy implementations

  **Acceptance Criteria**:
  - [ ] 4 strategy classes in `analysis_v2/strategies/templates.py`
  - [ ] Each has `generate_signals()` and `get_weights()` methods

  **QA Scenarios**:
  ```
  Scenario: Happy path — MomentumStrategy generates correct signals
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-4 complete
    Steps:
      1. Run: python -c "
        from analysis_v2.strategies.templates import MomentumStrategy
        import pandas as pd
        factor = pd.Series({'A': 0.1, 'B': -0.05, 'C': 0.03, 'D': -0.02})
        s = MomentumStrategy(top_n=2)
        signals = s.generate_signals(factor)
        assert signals['A'] == 1 and signals['C'] == 1
        print('PASS: Selected A and C')
        "
    Expected Result: Top 2 positive stocks selected (A, C)
    Evidence: .sisyphus/evidence/task-8-strategies.txt
  ```

  **Commit**: YES
  - Message: `feat(strategies): add strategy base class and 4 trading templates`
  - Files: `analysis_v2/strategies/__init__.py`, `analysis_v2/strategies/base.py`, `analysis_v2/strategies/templates.py`

- [ ] 9. Factor generator module (TDD)

  **What to do**:
  - **RED phase**: Write tests `tests/generation/test_generator.py`:
    - Test: binary combination generates valid expressions
    - Test: statistical transform generator produces zscore, rank, diff outputs
    - Test: indicator-based generator with talib functions
    - Test: max_combinations limit respected
  - **GREEN phase**: Port FactorHub `factor_generator_service.py`:
    - `generate_binary_combinations()` — pair-wise operator combinations
    - `generate_statistical_transforms()` — rank, zscore, diff, pct_change, log
    - `generate_indicator_combinations()` — talib function wrappers
    - `generate_all()` — run all generators with config
  - Strip dependency on FactorHub's factor_service
  - File: `analysis_v2/generation/generator.py`

  **Must NOT do**:
  - Don't execute generated factors — only produce expressions
  - Don't depend on FactorHub's factor_calculator

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Medium complexity combinatorial logic, needs to understand FactorHub's expression generation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Task 1 types)
  - **Parallel Group**: Wave 3 (with Tasks 10, 11)
  - **Blocks**: Task 10 (GA mining uses generator for expression creation)
  - **Blocked By**: Task 1

  **References**:
  - FactorHub `factor_generator_service.py:1-200` — Operator/statistic/indicator definitions
  - FactorHub `factor_generator_service.py:200-400` — Binary combination and transform generation
  - `analysis_v2/indicators/` — TA-Lib indicator functions already available

  **Acceptance Criteria**:
  - [ ] `tests/generation/test_generator.py` with 4+ test cases
  - [ ] `generate_all()` returns list of expression strings
  - [ ] Generated expressions are valid Python expressions

  **QA Scenarios**:
  ```
  Scenario: Happy path — binary combination generation
    Tool: Bash (python REPL)
    Preconditions: Task 1 complete
    Steps:
      1. Run: python -c "
        from analysis_v2.generation.generator import FactorGenerator
        gen = FactorGenerator()
        exprs = gen.generate_binary_combinations(['close', 'volume', 'high'],
                                                   max_depth=2, max_combinations=20)
        print(f'Generated {len(exprs)} expressions')
        assert len(exprs) > 0 and len(exprs) <= 20
        "
    Expected Result: 1-20 valid expression strings
    Evidence: .sisyphus/evidence/task-9-generator.txt
  ```

  **Commit**: YES
  - Message: `feat(generation): add combinatorial factor generator`
  - Files: `analysis_v2/generation/__init__.py`, `analysis_v2/generation/generator.py`, `tests/generation/test_generator.py`

- [ ] 10. Genetic algorithm factor mining — core engine (TDD)

  **What to do**:
  - **RED phase**: Write tests `tests/mining/test_genetic_miner.py`:
    - Test: miner initializes with DEAP toolbox correctly
    - Test: single generation produces fitness improvement
    - Test: pareto front extraction from final population
    - Test: edge case — empty base factors returns empty result
  - **GREEN phase**: Port FactorHub `genetic_factor_mining_service.py`:
    - `GeneticMiner.__init__()` — setup DEAP toolbox (creator, base, tools)
    - `_setup_genetic_algorithm()` — individual/gene encoding (tree-based GP)
    - `_evaluate_fitness()` — IC + IR + monotonicity multi-objective
    - `_precompute_base_factors()` — cache factor values
    - `run()` — execute evolution, return MiningResult
  - Strip all FactorHub service dependencies (factor_service, data_service)
  - Use evaluation module's scoring for fitness computation
  - File: `analysis_v2/mining/genetic.py`

  **Must NOT do**:
  - Don't import FactorHub services — use analysis_v2 evaluation module
  - Don't hardcode factor computation — evaluate via FactorAPI or provided calculator

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: DEAP genetic programming setup is complex, requires understanding evolutionary algorithms, tree-based GP encoding, multi-objective optimization
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Task 9 generator + Task 5 backtesting)
  - **Parallel Group**: Wave 3 (with Tasks 9, 11)
  - **Blocks**: Task 11, Task 15
  - **Blocked By**: Tasks 1, 5, 9

  **References**:
  - FactorHub `genetic_factor_mining_service.py:1-200` — DEAP setup, individual encoding
  - FactorHub `genetic_factor_mining_service.py:200-500` — Fitness evaluation, evolution loop
  - FactorHub `genetic_factor_mining_service.py:500-717` — Parallel evaluation, result extraction
  - `analysis_v2/evaluation/scoring.py` — FactorScorer for fitness computation
  - `analysis_v2/generation/generator.py` (Task 9) — Expression generation for population init
  - DEAP docs: `https://deap.readthedocs.io/en/master/tutorials/basic/part1.html`

  **Acceptance Criteria**:
  - [ ] `tests/mining/test_genetic_miner.py` with 4+ test cases
  - [ ] `pytest tests/mining/test_genetic_miner.py -v` → 4 passed
  - [ ] `run()` completes within 60 seconds for small test case (pop=10, gen=5)

  **QA Scenarios**:
  ```
  Scenario: Happy path — small GA mining run
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-9 complete
    Steps:
      1. Run: python -c "
        from analysis_v2.mining.genetic import GeneticMiner
        import pandas as pd
        import numpy as np
        # Small synthetic dataset
        dates = pd.date_range('2024-01-01', periods=100, freq='B')
        symbols = [f'S{i}' for i in range(10)]
        data = pd.DataFrame(
            np.random.randn(100, 10) * 0.01 + 1.0,
            index=dates, columns=symbols
        )
        data['returns'] = data.mean(axis=1).diff()
        miner = GeneticMiner(
            base_factors=['close', 'volume'],
            data=data,
            population_size=10,
            n_generations=5
        )
        result = miner.run()
        print(f'Best factors: {len(result.best_factors)}')
        print(f'Generations: {result.generation_stats}')
        assert len(result.best_factors) > 0
        "
    Expected Result: MiningResult with best_factors populated
    Evidence: .sisyphus/evidence/task-10-mining.txt
  ```

  **Commit**: YES (squash with Task 11)
  - Message: `feat(mining): add DEAP-based genetic algorithm factor mining engine`
  - Files: `analysis_v2/mining/__init__.py`, `analysis_v2/mining/genetic.py`, `tests/mining/test_genetic_miner.py`

- [ ] 11. GA mining — evaluation pipeline integration

  **What to do**:
  - Connect mining output to `analysis_v2/evaluation/` pipeline:
    - After mining, auto-run QualityGate on discovered factors
    - Apply FDR correction on mining results to filter false discoveries
    - Generate tear sheet for best discovered factors
  - Add `mine_and_evaluate()` convenience function
  - File: `analysis_v2/mining/pipeline.py`

  **Must NOT do**:
  - Don't modify evaluation module code — only use its public API

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Cross-module integration requiring understanding of both mining and evaluation APIs
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3 (with Tasks 9, 10)
  - **Blocks**: Task 15
  - **Blocked By**: Tasks 10, evaluation module (pre-existing)

  **References**:
  - `analysis_v2/evaluation/core.py` — Evaluator.evaluate() / evaluate_batch() API
  - `analysis_v2/evaluation/fdr.py` — FDRController for post-mining correction
  - `analysis_v2/evaluation/quality_gate.py` — QualityGate.validate_factor()

  **Acceptance Criteria**:
  - [ ] `mine_and_evaluate()` returns list of EvaluationResult
  - [ ] Mining results filtered through FDR correction
  - [ ] Integration test: mine → evaluate → report

  **QA Scenarios**:
  ```
  Scenario: Happy path — end-to-end mine and evaluate
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-10 complete
    Steps:
      1. Run mine_and_evaluate with small dataset
      2. Assert: Returns EvaluationResult list with quality_gate populated
      3. Assert: FDR correction applied
    Expected Result: Evaluated factors with FDR-controlled significance
    Evidence: .sisyphus/evidence/task-11-pipeline.txt
  ```

  **Commit**: YES (squash with Task 10)
  - Message: `feat(mining): integrate GA mining with evaluation pipeline`
  - Files: `analysis_v2/mining/pipeline.py`

- [ ] 12. Formula compiler — MyLanguage lexer/parser (TDD)

  **What to do**:
  - **RED phase**: Write tests `tests/formula/test_compiler.py`:
    - Test: parse simple formula `(CLOSE - REF(CLOSE, 5)) / REF(CLOSE, 5)`
    - Test: parse SMA, EMA, RSI, MACD functions
    - Test: validate — reject invalid syntax gracefully
    - Test: validate — reject unknown function names
    - Test: edge case — deeply nested expressions
  - **GREEN phase**: Port FactorHub `formula_compiler_service.py`:
    - `compile_formula(expression)` → AST / executable code
    - `validate_formula(expression)` → (is_valid, errors, warnings)
    - `get_available_functions()` → list of supported functions
    - `tokenize(expression)` → token list
  - Implement MyLanguage (通达信) syntax subset:
    - Supported: REF, SMA, EMA, HHV, LLV, SUM, AVE, STD, RSI, MACD, BBANDS, ADX, ATR
    - Supported operators: +, -, *, /, >, <, >=, <=, ==, &, |
  - File: `analysis_v2/formula/compiler.py`, `analysis_v2/formula/lexer.py`, `analysis_v2/formula/parser.py`

  **Must NOT do**:
  - Don't execute compiled formulas against real data (that's factor_compute's job)
  - Don't implement full MyLanguage spec — subset is sufficient

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Parser/compiler implementation requires regex/grammar work, medium complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Task 13)
  - **Blocks**: Task 13
  - **Blocked By**: Task 1 (types)

  **References**:
  - FactorHub `formula_compiler_service.py:1-150` — Token definitions, function registry
  - FactorHub `formula_compiler_service.py:150-291` — Compilation and validation logic
  - FactorHub `README_ZH.md:593-628` — MyLanguage function reference table

  **Acceptance Criteria**:
  - [ ] `tests/formula/test_compiler.py` with 5+ test cases
  - [ ] `pytest tests/formula/test_compiler.py -v` → 5 passed
  - [ ] `compile_formula("CLOSE - REF(CLOSE, 1)")` returns valid AST
  - [ ] `validate_formula("INVALID_FUNC(X)")` returns is_valid=False

  **QA Scenarios**:
  ```
  Scenario: Happy path — parse momentum formula
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-4 complete
    Steps:
      1. Run: python -c "
        from analysis_v2.formula.compiler import compile_formula, validate_formula
        expr = '(CLOSE - REF(CLOSE, 5)) / REF(CLOSE, 5)'
        valid, errors, warnings = validate_formula(expr)
        assert valid, f'Failed: {errors}'
        ast = compile_formula(expr)
        print(f'AST type: {type(ast).__name__}')
        "
    Expected Result: Valid AST, no errors
    Evidence: .sisyphus/evidence/task-12-compiler-happy.txt

  Scenario: Negative — invalid formula rejection
    Tool: Bash (python REPL)
    Preconditions: Same
    Steps:
      1. Run: validate_formula('UNKNOWN_FUNC(X, 5)')
      2. Assert: is_valid == False, errors list non-empty
    Expected Result: Graceful error with message mentioning UNKNOWN_FUNC
    Evidence: .sisyphus/evidence/task-12-compiler-error.txt
  ```

  **Commit**: YES (squash with Task 13)
  - Message: `feat(formula): add MyLanguage formula lexer and parser`
  - Files: `analysis_v2/formula/__init__.py`, `analysis_v2/formula/compiler.py`, `analysis_v2/formula/lexer.py`, `analysis_v2/formula/parser.py`, `tests/formula/test_compiler.py`

- [ ] 13. Formula compiler — integration with factor computation

  **What to do**:
  - Bridge compiled formulas to `analysis_v2/factor_compute/`:
    - Convert compiled AST to factor_compute-compatible format
    - Execute compiled formulas against OHLCV data
    - Cache compiled formula results
  - Add `compute_formula(formula_str, ohlcv_data)` → factor Series/DataFrame
  - File: `analysis_v2/formula/compute.py`

  **Must NOT do**:
  - Don't reimplement factor computation — delegate to factor_compute

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Integration work across formula compiler and factor_compute
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Task 12)
  - **Parallel Group**: Wave 4 (with Task 12)
  - **Blocks**: Task 15
  - **Blocked By**: Task 12

  **References**:
  - `analysis_v2/factor_compute/computer.py` — Factor computation interface
  - FactorHub `factor_service.py` — Factor calculation patterns

  **Acceptance Criteria**:
  - [ ] `compute_formula("SMA(CLOSE, 5)", ohlcv_data)` returns 5-day SMA values
  - [ ] Results match expected talib.SMA output

  **QA Scenarios**:
  ```
  Scenario: Happy path — compute formula against data
    Tool: Bash (python REPL)
    Preconditions: Tasks 1-13 complete
    Steps:
      1. Run: python -c "
        from tests.fixtures_integration import sample_ohlcv_data
        from analysis_v2.formula.compute import compute_formula
        import talib
        ohlcv = sample_ohlcv_data()
        result = compute_formula('SMA(CLOSE, 5)', ohlcv)
        expected = talib.SMA(ohlcv['close'].iloc[:, 0].values, 5)
        # Compare last few values
        print(f'Computed: {result.iloc[-5:].values}')
        print(f'TALib: {expected[-5:]}')
        "
    Expected Result: Computed values match TALib within tolerance
    Evidence: .sisyphus/evidence/task-13-compute.txt
  ```

  **Commit**: YES (squash with Task 12)
  - Message: `feat(formula): integrate formula compiler with factor computation`
  - Files: `analysis_v2/formula/compute.py`

- [ ] 14. Public API exposure in __init__.py

  **What to do**:
  - Update `analysis_v2/__init__.py` to export new modules:
    - `from analysis_v2.backtesting import BacktestEngine, single_factor_backtest, multi_factor_backtest`
    - `from analysis_v2.mining import GeneticMiner, mine_and_evaluate`
    - `from analysis_v2.generation import FactorGenerator`
    - `from analysis_v2.formula import FormulaCompiler, compile_formula, validate_formula`
    - `from analysis_v2.portfolio import PortfolioAnalyzer`
    - `from analysis_v2.strategies import BaseStrategy, EqualWeightStrategy, MarketCapWeightStrategy, MomentumStrategy, MeanReversionStrategy`
  - Add graceful import errors when optional deps missing (try/except ImportError)
  - Update `__all__` list

  **Must NOT do**:
  - Don't break existing imports

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple import wiring with try/except guards
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Tasks 5-13)
  - **Parallel Group**: Wave 5 (with Tasks 15, 16)
  - **Blocks**: Task 15
  - **Blocked By**: Tasks 5-13

  **References**:
  - `analysis_v2/__init__.py:1-162` — Current import patterns

  **Acceptance Criteria**:
  - [ ] `python -c "from analysis_v2 import BacktestEngine, GeneticMiner, FactorGenerator, FormulaCompiler, PortfolioAnalyzer"` works
  - [ ] Without vectorbt: `from analysis_v2 import BacktestEngine` gives clear install hint
  - [ ] `python -c "from analysis_v2 import ma, rsi"` still works (no regression)

  **QA Scenarios**:
  ```
  Scenario: Happy path — top-level imports work
    Tool: Bash (python REPL)
    Preconditions: Tasks 5-13 complete
    Steps:
      1. Run: python -c "
        from analysis_v2 import BacktestEngine, GeneticMiner, FactorGenerator
        print('All imports successful')
        "
    Expected Result: No import errors
    Evidence: .sisyphus/evidence/task-14-imports.txt
  ```

  **Commit**: YES
  - Message: `feat(api): expose new integration modules via top-level imports`
  - Files: `analysis_v2/__init__.py`

- [ ] 15. Cross-module integration tests

  **What to do**:
  - Write integration test `tests/test_integration_e2e.py`:
    - Test: generate factors → evaluate → backtest best factor
    - Test: GA mining → FDR correction → register best factors
    - Test: compile custom formula → compute → evaluate → backtest
    - Test: strategy + portfolio + backtest pipeline
  - Verify data flows correctly between modules
  - File: `tests/test_integration_e2e.py`

  **Must NOT do**:
  - Don't write unit tests here — focus on cross-module data flow

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: End-to-end testing requires understanding all 6 modules
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on all Wave 1-4 tasks)
  - **Parallel Group**: Wave 5 (with Tasks 14, 16)
  - **Blocks**: Final verification
  - **Blocked By**: Tasks 5-14

  **References**:
  - All module test files for integration patterns
  - `analysis_v2/evaluation/core.py` — Evaluator API for pipeline

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_integration_e2e.py -v` → 4+ passed
  - [ ] Full pipeline test: generate → evaluate → backtest completes without error

  **QA Scenarios**:
  ```
  Scenario: E2E — generate, evaluate, backtest pipeline
    Tool: Bash (pytest)
    Preconditions: All tasks complete
    Steps:
      1. Run: pytest tests/test_integration_e2e.py -v -s
      2. Assert: All 4 integration scenarios pass
    Expected Result: 4 tests passed, no errors
    Evidence: .sisyphus/evidence/task-15-integration.txt
  ```

  **Commit**: YES
  - Message: `test(integration): add end-to-end cross-module integration tests`
  - Files: `tests/test_integration_e2e.py`

- [ ] 16. Documentation and usage examples

  **What to do**:
  - Create `analysis_v2/backtesting/README.md` with usage examples
  - Create `analysis_v2/mining/README.md` with GA mining tutorial
  - Add docstrings to all public functions across new modules
  - Add a top-level example script `examples/integration_demo.py` showing all 6 modules

  **Must NOT do**:
  - Don't create documentation files outside of analysis_v2/ and examples/

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Documentation and examples are straightforward
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 5 (with Tasks 14, 15)
  - **Blocks**: None
  - **Blocked By**: Tasks 5-14

  **References**:
  - `analysis_v2/evaluation/` module docstrings as pattern reference
  - FactorHub `README_ZH.md:593-628` — Formula usage examples

  **Acceptance Criteria**:
  - [ ] Each new module has README.md with working code examples
  - [ ] `examples/integration_demo.py` runs without errors
  - [ ] All public functions have docstrings

  **QA Scenarios**:
  ```
  Scenario: Happy path — demo script runs
    Tool: Bash (python)
    Preconditions: All tasks complete
    Steps:
      1. Run: python examples/integration_demo.py 2>&1
      2. Assert: Exit code 0, output includes demo results
    Expected Result: Script runs without error, prints demo output
    Evidence: .sisyphus/evidence/task-16-demo.txt
  ```

  **Commit**: YES
  - Message: `docs(integration): add module documentation and usage examples`
  - Files: `analysis_v2/backtesting/README.md`, `analysis_v2/mining/README.md`, `analysis_v2/generation/README.md`, `analysis_v2/formula/README.md`, `analysis_v2/portfolio/README.md`, `analysis_v2/strategies/README.md`, `examples/integration_demo.py`

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.

- [ ] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. Verify each "Must Have" exists:
  - ✅ `analysis_v2/backtesting/engine.py` — single factor backtest
  - ✅ `analysis_v2/backtesting/multi_factor.py` — multi-factor backtest
  - ✅ `analysis_v2/mining/genetic.py` — GA mining engine
  - ✅ `analysis_v2/mining/pipeline.py` — mining + evaluation pipeline
  - ✅ `analysis_v2/generation/generator.py` — factor generator
  - ✅ `analysis_v2/formula/compiler.py` — formula compiler
  - ✅ `analysis_v2/portfolio/analyzer.py` — portfolio analysis
  - ✅ `analysis_v2/strategies/templates.py` — 4 strategy templates
  Verify each "Must NOT Have" is absent:
  - ❌ No FastAPI/SQLAlchemy imports in new modules
  - ❌ No akshare/custom data source imports
  - ❌ No FactorHub service cross-references
  Check all evidence files exist in `.sisyphus/evidence/`.
  Output: `Must Have [8/8] | Must NOT Have [3/3] | Tasks [16/16] | VERDICT: APPROVE/REJECT`

- [ ] F2. **Code Quality Review** — `unspecified-high`
  Run `ruff check analysis_v2/backtesting/ analysis_v2/mining/ analysis_v2/generation/ analysis_v2/formula/ analysis_v2/portfolio/ analysis_v2/strategies/` + `mypy` + `pytest tests/backtesting/ tests/mining/ tests/generation/ tests/formula/ tests/portfolio/ tests/strategies/`. Review for: excessive comments, over-abstraction, unused imports, empty catch blocks, `as any` patterns.
  Output: `Lint [PASS/FAIL] | Type Check [PASS/FAIL] | Tests [N pass/N fail] | VERDICT`

- [ ] F3. **Real Manual QA** — `unspecified-high`
  Start from clean environment. Install with `pip install -e ".[backtesting,mining]"`. Execute EVERY QA scenario from EVERY task — follow exact steps, capture evidence. Test cross-module integration (generate → evaluate → backtest pipeline). Test edge cases: missing optional deps, empty data, invalid formulas.
  Save to `.sisyphus/evidence/final-qa/`.
  Output: `Scenarios [16/16 pass] | Integration [4/4] | Edge Cases [N tested] | VERDICT`

- [ ] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual git diff. Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance per task. Detect cross-task contamination. Flag unaccounted changes.
  Output: `Tasks [16/16 compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

| Wave | Tasks | Commit Message |
|------|-------|---------------|
| 1 | 1-4 | `feat(integration): add type definitions, fixtures, deps, and data adapter` |
| 2 | 5-6 | `feat(backtesting): add single/multi-factor vectorbt backtesting engine` |
| 2 | 7 | `feat(portfolio): add portfolio exposure analysis and weight optimization` |
| 2 | 8 | `feat(strategies): add strategy base class and 4 trading templates` |
| 3 | 9 | `feat(generation): add combinatorial factor generator` |
| 3 | 10-11 | `feat(mining): add DEAP-based GA mining with evaluation pipeline integration` |
| 4 | 12-13 | `feat(formula): add MyLanguage compiler with factor compute integration` |
| 5 | 14 | `feat(api): expose new integration modules via top-level imports` |
| 5 | 15 | `test(integration): add end-to-end cross-module integration tests` |
| 5 | 16 | `docs(integration): add module documentation and usage examples` |

---

## Success Criteria

### Verification Commands
```bash
# All unit tests pass
pytest tests/backtesting/ tests/mining/ tests/generation/ tests/formula/ tests/portfolio/ tests/strategies/ -v

# Integration tests pass
pytest tests/test_integration_e2e.py -v

# All modules importable
python -c "
from analysis_v2 import BacktestEngine, GeneticMiner, FactorGenerator
from analysis_v2 import FormulaCompiler, PortfolioAnalyzer
from analysis_v2.strategies import MomentumStrategy, EqualWeightStrategy
print('ALL IMPORTS OK')
"

# Demo script runs
python examples/integration_demo.py

# Optional deps install correctly
pip install -e ".[backtesting]" && python -c "import vectorbt; print(vectorbt.__version__)"
pip install -e ".[mining]" && python -c "import deap; print(deap.__version__)"
```

### Final Checklist
- [ ] All 16 tasks implemented with TDD (test → impl → refactor)
- [ ] All "Must Have" present (6 modules, 8 files)
- [ ] All "Must NOT Have" absent (no FastAPI/SQLAlchemy/akshare deps in new code)
- [ ] Optional dependency groups `[backtesting]` and `[mining]` work
- [ ] Cross-module integration: generate → evaluate → backtest pipeline functional
- [ ] Existing analysis_v2 functionality unaffected (no regression)
- [ ] F1-F4 reviews all APPROVE
- [ ] User gives explicit "okay" after final verification

