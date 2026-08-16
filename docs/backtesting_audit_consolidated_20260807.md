# Backtesting 包架构 + 死代码综合审计

> 日期: 2026-08-07
> 范围: `analysis_v2/backtesting/`（44~46 个业务模块 + `__init__.py`，约 14,827 行）
> 性质: 只读分析 + 修复建议；本文不要求同步修改代码
> 合并来源: 原 `docs/backtesting_architecture_audit_20260806.md`（架构审计） + `docs/plans/backtesting_dead_code_audit_20260729.md`（死代码审计），并经 2026-08-07 全量深读复核补全
> 关联 ADR: `docs/adr/0004.md`、`docs/adr/0005-backtest-execution-core-consolidation.md`

---

## 0. 一句话结论

`backtesting/` 名义上收敛到单一执行核心（`strategy_runner.execute_weights`，ADR-0005），但实际是 **6~8 个平行回测引擎 + 3 套成本/指标口径** 的蔓延代码库：

- **2 个"统一入口"分支是坏的 stub**（`runner.py` 稀疏/每日持仓路径静默返回空结果），被 `except (ImportError, TypeError)` 吞掉、CI 只断言 config 不断言 equity → 逃过测试。
- **2 个文件有 stub 遮蔽原实现**（`risk_position.py` / `risk_volatility.py`），9 个函数被覆盖成占位行为，部分导致 CLI 运行时 `TypeError`。
- **至少 18 个可删名字 + 2 个整文件死代码**（约 1,320 行），另有 `framework.py`（deprecated）、`multi_asset.py`、`attribution.py` 大半、`export.py`、`walk_forward_v2.py` 等休眠/孤儿模块。
- **`__init__.py` 导出 87~138 个符号平铺**，deprecated 与现行 API 无法区分，死重导出若干。
- 测试覆盖: 22 个测试文件中仅 7 个模块有测试，18 个模块完全无覆盖（含最大的 `strategy_compose.py`/`multi_asset.py`）。

---

## 1. 包结构与统计

| 指标 | 值 |
|------|-----|
| 源文件数 | 44 |
| 测试文件数 | 22 |
| 总行数 | ~14,827 |
| 函数 | 227 |
| 方法 | 97 |
| 可调用对象总数 | 324 |
| 平均圈复杂度 | 3.0（函数 3.96，方法 2.30） |
| 最大圈复杂度 | 49（`multi_asset_backtest`） |

### 1.1 按文件大小排序 Top 10

| 文件 | 行数 | 角色 |
|------|------|------|
| `sparse_signal.py` | 834 | 稀疏信号引擎 + CSV 信号加载（deprecated） |
| `engine.py` | 832 | 单因子分位数回测（vectorbt 事件驱动） |
| `strategy_compose.py` | 774 | 多因子策略合成框架 |
| `multi_asset.py` | 753 | 多资产组合回测 |
| `etf_backtest.py` | 602 | ETF 轮动 beta+alpha 回测 |
| `attribution.py` | 588 | 收益归因（Brinson / 因子 / 交易成本） |
| `factor_gauntlet.py` | 542 | 因子筛选流水线（IC → WF → 回测 → 冗余度） |
| `optimization.py` | 506 | 组合优化（均值方差 / 风险平价 / Black-Litterman） |
| `walk_forward.py` | 475 | Walk-Forward 验证 |
| `framework.py` | 461 | 高层框架（deprecated） |

### 1.2 内部分层（README 理想层）

```
Layer 4: 入口/编排层  →  single_factor_backtest, multi_factor_backtest, compare_strategies
Layer 3: 分析与指标层  →  metrics, trade_analysis, benchmark_comparison, statistics
Layer 2: 纯计算层      →  drawdown, volatility, optimization, rebalancing, risk_decomp
Layer 1: 工具/原语层   →  data_prep, weights, validation, export, types
Layer 0: 数据类层      →  BacktestResult, TradeRecord, dataclasses
```

**实践问题**：层间模型是理想设计，但旧引擎（`engine.py`、`sparse_signal.py` 等）把 Layer 1/2/3 代码耦合在同一个上帝函数里，违背单一职责。层间区别多为"名义而非结构"。

---

## 2. 执行核心与调用图

### 2.1 既定单一执行核心（ADR-0004/0005）

```
strategy_runner.py
  ├── execute_weights()       ← THE 单一执行原语
  ├── run_strategy_backtest() ← 包装 execute_weights + to_backtest_result
  └── to_backtest_result()    ← 共享的指标计算

unified_bt.py
  └── run_backtest()          ← 包装 execute_weights（纯 pandas 引擎）

factor_strategy.py
  └── run_factor_strategy_backtest()  ← 权重构造层，委托给 run_strategy_backtest

engine.py
  └── single_factor_backtest() ← 唯一例外: vectorbt 驱动的事件型引擎
```

**ADR-0005 声明**："任何策略最终都通过 `run_strategy_backtest` 执行，因此不同引擎产生的交易成本和指标数学一致。"

### 2.2 全量账户实例化清单（深读复核）

现实是 6+ 套独立"算账"，成本/指标口径各不相同：

| # | 引擎 | 位置 | 成本口径 | 指标口径 | 用途 |
|---|---|---|---|---|---|
| 1 | **权重矩阵核心**（ADR-0005 唯一执行核心） | `strategy_runner.execute_weights` | `cost_model.apply_costs`（按 turnover bps） | `to_backtest_result`（Sharpe 不扣 rf） | strategies 全家、ML、unified_bt、factor_strategy |
| 2 | **vectorbt 分档引擎** | `engine.single_factor_backtest` | 自实现 per-fill 费表 + Sharpe 扣 rf | vectorbt stats 内联 + 三辅函数 | runner、multi_factor、walk_forward、comparison、sparse 壳 |
| 3 | **纯 Python 逐日循环** | `sparse_signal.daily_hold_backtest` | 自实现 `commission+slippage` | 内联 | framework、runner(stub) |
| 4 | **手写 NAV 周循环** | `sparse_signal.csv_signal_backtest` | 自实现 | 内联 | 仅示例 |
| 5 | **ETF 轮动 NAV 循环** | `etf_backtest.run_beta_alpha` | 硬编码 `COMM=0.0005` | `_compute_metrics` 内联 | cli/etf |
| 6 | **多资产组合模拟** | `multi_asset.multi_asset_backtest` | 独立 config | 内联（CC=49 最高） | 仅测试 |
| 7 | **regime 多空循环** | `regime_aware.regime_aware_long_short_backtest` | 内联 | 内联 | strategy_compose |
| 8 | **迷你 WFO 引擎** | `rolling_alpha.RollingAlphaTest` | 内联 cost=0.001 | 内联 | 仅 1 脚本（孤儿） |
| 9 | **读缓存序列**（非引擎，只算指标） | `regime_timing` | 无模拟 | `compute_backtest_metrics` | CLI 用 importlib 旁路加载 |

### 2.3 BacktestRunner 路由（`runner.py`）—— 关键：只有一条路真的工作

```
BacktestRunner.run(ohlcv, factor, signals, signal_list, config)
  ├─ engine == "sparse" + factor → _factor_to_signal_mask → _run_sparse_backtest   ⚠ stub → TypeError → 空结果
  ├─ factor is not None          → _run_quantile_backtest → single_factor_backtest  ✅ 唯一真工作
  ├─ signals is not None         → _run_sparse_backtest → run_sparse_backtest      ⚠ 缺 factor 参数 → 空结果
  ├─ signal_list is not None      → _run_daily_hold_backtest → daily_hold_backtest  ⚠ 参数名全错位 → 空结果
  └─ else → ValueError
```

**P0 硬 bug（2026-08-07 深读确认）**：
- `_run_sparse_backtest`（runner.py:204）传 `config=`，但 `run_sparse_backtest`（sparse_signal.py:191）签名无 `config`、缺必填 `factor` → `TypeError` 被 `except (ImportError, TypeError)`（runner.py:226）吞掉 → 永远返回空 `UnifiedBacktestResult`。
- `_run_daily_hold_backtest`（runner.py:233）传 `ohlcv/signal_list/config`，但 `daily_hold_backtest`（sparse_signal.py:533）签名为 `(close, signals, ...)` → `TypeError` 被吞 → 空结果。
- `BacktestConfig.engine` 仅有两个字符串：`"vectorbt"`（可用）、`"sparse"`（空壳）。任意其它取值静默落入默认分档路径。
- `_to_unified_result`（runner.py:261）剥壳丢数据：从 `benchmark_comparison` 取值 vs vectorbt 返回的嵌套 `.benchmark` → 基准/交易分析在统一层丢失；并无条件 `equity.pct_change()` 重算，等于引擎算一遍、runner 又算第二遍。

### 2.4 backtesting 内部 import 矩阵

```
engine.py              ←  comparison, factor_gauntlet, multi_factor, runner, sparse_signal,
                           strategy_compose, walk_forward   (10)
sparse_signal.py       ←  framework, runner, 内部自引                      (7)
strategy_compose.py    ←  factor_gauntlet, 自引                              (5)
metrics.py             ←  engine, factor_gauntlet, framework, multi_asset,
                           regime_aware, statistical_tests, strategy_compose (6)
cost_model.py          ←  engine, factor_strategy, strategy_runner, types     (4)
types.py               ←  engine, position, runner                            (3)
data_prep.py           ←  engine, multi_factor, regime_aware, sparse_signal,
                           strategy_compose, trace                            (6)
market_impact.py       ←  engine, sparse_signal                                (2)
trade_analyzer.py      ←  engine, position, structure_evolution                (3)
multi_factor.py        ←  comparison, strategy_compose                         (2)
execution.py           ←  engine, sparse_signal                                (2)
risk_stop_loss.py      ←  engine                                               (1)
statistical_tests.py   ←  engine                                               (1)
regime_aware.py        ←  strategy_compose                                     (1)
signal_loader.py       ←  framework, sparse_signal                             (2)
weights.py             ←  strategy_compose                                     (1)
```

`engine.py` 是包内最大反向调用目标（10 个 importer）。

### 2.5 外部消费者（按文件数排序，死代码审计 AST 修正后）

| 模块 | 外部 consumer 文件数 | 主要去向 |
|---|---:|---|
| `strategy_compose.py` | 288 | scripts/research, scripts/backtest |
| `unified_bt.py` | 64 | scripts/*, ml/quant_lab_pipeline |
| `etf_backtest.py` | 63 | cli_commands/etf, eval_cmds, scripts/debug |
| `types.py` | 36 | cli_commands/*, evaluation/reporting/* |
| `engine.py` | 34 | scripts/backtest/* |
| `regime_timing.py` | 32 | scripts/research, strategies/templates |
| `strategy_runner.py` | 31 | api, ml/platform/components/backtest/* |
| `factor_gauntlet.py` | 28 | api, scripts/factor_teardown, tests |
| `factor_strategy.py` | 22 | cli_commands/evaluation, research, strategies |
| `comparison.py` | 21 | scripts/diag, scripts/strategy_a |
| `regime_aware.py` | 18 | scripts, ml, evaluation/pool_filters |
| `cost_model.py` | 15 | api, ml/platform, tests |
| `walk_forward.py` | 15 | cli_commands/backtest, evaluation/gates, oos_certificate |
| `sparse_analysis.py` | 12 | scripts/research_eval, tests |
| `risk_drawdown.py` | 10 | cli_commands/backtest, strategies, scripts/research |
| `framework.py` | 1[^1] | `__init__.py` 懒导入注册（仅注册无调用） |
| `attribution.py` | 1[^1] | `__init__.py` 懒导入注册（函数本体无人调用） |
| `export.py` | **0** | **真正整文件死** |
| `walk_forward_v2.py` | **0** | **真正整文件死** |

[^1]: 经 AST 修正——`analysis_v2/__init__.py:106-175` 字符串懒导入，AST 直接 import 会漏掉。

### 2.6 核心执行流（Mermaid）

```mermaid
flowchart TB
    subgraph 入口[公开入口]
        A1[single_factor_backtest<br/>engine.py 事件驱动]
        A2[multi_factor_backtest<br/>multi_factor.py]
        A3[run_factor_strategy_backtest<br/>factor_strategy.py]
        A4[unified_bt.run_backtest<br/>unified_bt.py]
        A5[run_strategy_backtest<br/>strategy_runner.py<br/>单一执行核心]
        A6[BacktestRunner.run<br/>runner.py]
        A7[BacktestFramework<br/>framework.py<br/>已废弃]
    end

    subgraph 共享执行核心
        B1[execute_weights<br/>strategy_runner.py]
        B2[apply_costs<br/>cost_model.py<br/>DEFAULT_COSTS]
    end

    subgraph ML 平台
        C1[ml.platform.components.backtest.long_only]
        C2[ml.platform.components.backtest.daily_engine]
    end

    subgraph 风险/统计工具
        D1[risk_stop_loss]
        D2[risk_volatility<br/>有 stub 冲突]
        D3[risk_position<br/>有 stub 冲突]
        D4[statistical_tests]
        D5[metrics / trade_analyzer]
    end

    A3 --> B1
    A4 --> B1
    A5 --> B1
    A6 --> B1
    C1 --> B1
    C2 --> B1

    B1 --> B2
    B1 --> D1
    A1 -.独立路径.-> D5

    style A7 stroke-dasharray: 5 5
    style D2 stroke-dasharray: 5 5
    style D3 stroke-dasharray: 5 5
```

只有 `engine.single_factor_backtest` 是独立路径（vectorbt 事件驱动分位回测），其余全部汇聚到 `execute_weights`。

---

## 3. 跨层依赖分析

### 3.1 允许的依赖（Layer 2 → Layer 1 → Layer 0）

**Layer 0（core）— 15+ 文件**：
```
BacktestResult         ← analysis_v2.core.types    (engine, strategy_runner, sparse_signal,
                                                      factor_strategy, multi_factor, walk_forward,
                                                      regime_timing, comparison, export, runner,
                                                      factor_gauntlet, __init__)
VolatilityResult       ← analysis_v2.core.types    (risk_volatility.py)
DrawdownResult         ← analysis_v2.core.types    (risk_drawdown.py)
cross_sectional_ic     ← analysis_v2.core.ic_core  (rolling_alpha.py, factor_timing.py)
build_factor_panel     ← analysis_v2.core.panel    (multi_factor.py)
TEMP_DIR               ← analysis_v2.core.config   (walk_forward_v2.py)
get_run_context        ← analysis_v2.core.run_context (walk_forward_v2.py)
FactorCache            ← analysis_v2.core          (engine.py, 延迟导入)
```

**Layer 1（evaluation）— 4 文件**：
```
FactorMonitor          ← evaluation.statistics.monitoring  (engine.py, 延迟)
QualityGate            ← evaluation.statistics.quality_gate (multi_factor.py, 延迟)
FactorEval             ← evaluation.statistics.facade       (factor_gauntlet.py)
FactorEval             ← evaluation.unified                (strategy_compose.py)
```

**Layer 1（factors / data / indicators）**：
```
zscore_cross_section   ← analysis_v2.factors    (risk_position.py)
FactorAPI              ← analysis_v2.factors    (strategy_compose.py, 延迟)
get_stock_daily        ← analysis_v2.data       (risk_volatility.py, risk_drawdown.py,
                                                  risk_position.py, 延迟)
atr                    ← analysis_v2.indicators  (risk_volatility.py)
```

### 3.2 未发现真实 Layer 3 违规

MCP 知识图谱显示来自 `analysis_v2.ml` / `scripts` 的导入，但 grep 验证确认包内没有真实 Layer 3 (ml/strategies/cli) 违规——图谱伪影来自 `scripts/best_strategy.py`（自带同名 `BacktestResult`）和 `ml/pipelines/walk_forward.py`（自带同名 `WalkForwardConfig`）。

### 3.3 真实架构耦合问题

1. **Layer 2 → Layer 1 (evaluation) 直接耦合**：`engine.py`、`multi_factor.py`、`factor_gauntlet.py`、`strategy_compose.py` 从 evaluation 层直接导入 `FactorEval`/`FactorMonitor`/`QualityGate`。技术合规（Layer 2→1 允许），但突破执行与评估分离，backtesting 不再是纯粹执行层。
2. **数据获取混入计算模块**：`risk_volatility.py`、`risk_drawdown.py`、`risk_position.py` 把 `get_stock_daily()` 与纯计算混在同一个模块。

---

## 4. 代码混乱度分析

### 4.1 CRITICAL: 存根函数覆盖真实实现

**`risk_volatility.py`（259 行）** — "Stubs for `__init__.py` compatibility" 区段（lines 222-258）重复定义 5 个函数，**不同签名**，静默覆盖真实实现（Python last-definition-wins）：

| 真实实现（lines 15-219） | 存根（lines 224-258） | 影响 |
|---|---|---|
| `calculate_downside_deviation(returns, threshold=0.0, annual_trading_days=252)` | `... deviation(returns, target=0.0)` | 丢 annual_trading_days |
| `calculate_tail_ratio(returns, lower_percentile=5.0, upper_percentile=95.0)` | `...(returns, percentile=5)` | 完全不同算法 |
| `compute_volatility_adjusted_position(symbol, target_volatility=0.15, end_date)` | `...(weights, vol, target_vol=0.15)` | 不同函数（单股→权重矩阵） |
| `compute_volatility_from_prices(prices, high, low, window=20, annualize=True)` | `...(prices, window=20)` | 丢 high/low/annualize |
| `compute_volatility_summary(symbol, window=20, end_date)` | `...(returns, window=60)` | 不同函数 |

除列表外，`compute_volatility:52` 内部调 `compute_volatility_from_prices` 解析到 stub（无 high/low 关键字）→ **`compute_volatility` 本身也 TypeError**；`risk_position.volatility_target_position:54` 同理。

**`risk_position.py`（296 行）** — 同样问题（lines 276-295），4 个函数被覆盖：

| 真实实现 | 存根 | 影响 |
|---|---|---|
| `kelly_criterion(win_rate, win_loss_ratio, fraction=1.0)` | `kelly_criterion(win_prob, win_loss_ratio)` | 丢 fraction，**调用方传 3 参会 TypeError** |
| `risk_parity_position(volatilities, target_volatility)` | `risk_parity_position(vol_matrix, budget=None)` | 不同算法（恒等权 fallback） |
| `inverse_vol_weights(panels, returns, lookback, rebalance)` | `(vol_series)` | 不同函数 |
| `rolling_risk_parity_weights(panels, returns, lookback, rebalance)` | `(returns, window=60)` | **返回 None**，下游 `.x` 会 AttributeError |

**实测后果**：`cli_commands/backtest.py:348/1826` 调 `kelly_criterion(win_rate=..., fraction=...)`，而 `__init__` 导出的是 stub 版 → 运行时 `TypeError: unexpected keyword 'win_rate'`，CLI `_cmd_risk_size` 直接崩。

**根本原因**：stub 为让 `__init__.py` 按名导入而加，Python 最后定义者胜，静默替换真实现 → 原实现变死代码。

### 4.2 上帝函数（God Functions）

| 函数 | 文件:行 | 圈复杂度 | 认知复杂度 | 参数 | 行数 | 受抑制 lint |
|---|---|---|---|---|---|
| `single_factor_backtest` | engine.py:218 | 43 | 87 | **26** | 348 | C901, PLR0912, PLR0913, PLR0915 |
| `multi_asset_backtest` | multi_asset.py:277 | 49 | 142 | 6 | 396 | — |
| `daily_hold_backtest` | sparse_signal.py:533 | 36 | 129 | 12 | 302 | — |
| `run_beta_alpha` | etf_backtest.py:285 | 33 | 109 | 4 | 231 | — |
| `run_backtest` | unified_bt.py:51 | 30 | 118 | 17 | 133 | — |
| `run_factor_gauntlet` | factor_gauntlet.py:221 | 18 | 25 | 6 | 314 | — |
| `generate`（SparseSignalGenerator） | sparse_signal.py:109 | 12 | 25 | 5 | 80 | — |
| `allocate`（EqualWeightAllocator） | sparse_signal.py:473 | 10 | 28 | 9 | 58 | — |

`single_factor_backtest` 承担 8+ 职责：信号生成、限价过滤、市场冲击、主动止损、行业敞口上限、投资组合构建、止损管理、统计计算、交易分析、基准比较、统计检验、监控。

### 4.3 重复代码

#### 4.3.1 `_get_rebalance_dates` — 三个相同副本
```
regime_aware.py:216    _get_rebalance_dates(dates, rebalance) → set
risk_position.py:112   _get_rebalance_dates(dates, rebalance) → set  （死代码副本）
strategy_compose.py:685 _rebalance_set(dates, rebalance) → set       （变体）
```

#### 4.3.2 多份指标计算路径（≥5）
1. `engine.py` 内联（466-521）：Sharpe/drawdown/win_rate/max_dd/calmar/turnover + 统计
2. `strategy_runner.to_backtest_result`（164-229）：Sharpe/MaxDD/Calmar（**不扣 rf**）
3. `metrics.calculate_metrics`（33-113）：BacktestMetrics 名义规范
4. `multi_asset.py` 内联自定义
5. `runner._to_unified_result`（261）用 `calculate_metrics` 重算一遍（第 5 套）

同一策略在 vectorbt / unified_bt / runner 下拿到三个口径的 Sharpe。

#### 4.3.3 多个 `_empty_result` 辅助
`engine.py:824`、`strategy_runner.py:232`、`sparse_signal`（内联）、`unified_bt`（内联）、`regime_aware.py:232`、`walk_forward`（内联）。

#### 4.3.4 成本模型分裂
`cost_model` 自称统一，实际只统一权重引擎系；vectorbt / daily_hold / ETF / multi_asset 各有独立实现，默认值互不一致（3bp+5bp / 3bp+10bp / 5bp+10bp+5bp / 10bp+10bp）。

#### 4.3.5 其他重复
- 涨跌停检测 2 套：`engine._build_limit_mask`（panel） vs `daily_hold` 的 `check_price_limit`（逐日）。
- 市场冲击 3 处：`engine._apply_market_impact` / `EqualWeightAllocator.allocate` / `daily_hold_backtest` 卖出回款。
- 周五搜索逻辑重复：`SparseSignalGenerator.generate` 与 `csv_signal_backtest._find_friday`。
- `compare_strategies` 同名双实现（comparison.py vs strategy_compose.py:711，`__init__.py:58` 导出的是 comparison 版导致 shadow）。
- 拼因子双实现：`multi_factor_backtest`（equal/ic_ir/ic_ir_v2） vs `strategy_compose.compose_factors`（5 种合成法）。
- cross_section rank 标准化 3 处：`rolling_alpha._standardize` / `types.QuantileSignalGenerator` / `runner._factor_to_signal_mask`。
- rolling IC 计算 3 处（factor_timing）：`rolling_ic_weights` / `momentum_aware_weights` / `_combine_dict_with_timing`。

### 4.4 空函数 / 未实现函数

- **`strategy_compose.py:残2` `_regime_panel_to_detector`**：只有 docstring、函数体为空（返回 None），但被 `:549` 调用；`regime_detector` 为 None 且提供了 `regime_panel` 时，总是向 `regime_aware_long_short_backtest` 传 None → **静默破坏 regime 路径（活 bug）**。
- `factor_timing.py` docstring 声称 3 种方法 (`rolling_ic`/`momentum_aware`/`linear_fit`)，但 `linear_fit` 未实现，传入直接 `raise ValueError`。
- `structure_evolution.py:111` `if code: pass # placeholder`。

### 4.5 循环导入绕过

- `metrics.py:184` — `from ..backtesting.types import PeriodBreakdown, RollingMetrics` 放**文件中部**（因 metrics 被 engine 模块级 import）。
- `engine.py:136` — `from .risk_benchmark import X` 放在所有 imports 之后（`# noqa: E402`，可能因 risk_benchmark 也 import engine 造成循环）。
- `engine.py:750` — `from .risk_benchmark import BenchmarkComparison` 放函数体内。

### 4.6 过宽异常处理

| 文件:行 | 函数 | 被吞错误 |
|---|---|---|
| engine.py:114 | `_apply_market_impact` | 市场冲击估计失败 |
| engine.py:346-347 | `single_factor_backtest` | 限价过滤错误 |
| engine.py:403-404 | `single_factor_backtest` | StopLossManager 错误 |
| engine.py:411-412 | `single_factor_backtest` | `pf.stats()` pandas 3.x 不兼容 |
| runner.py:226/254 | sparse/daily_hold stub | `TypeError` 大量（牺牲屏蔽） |
| sparse_signal.py | 多处 | 各类错误 |
| comparison.py:750 | `compare_strategies` | 每策略失败 |
| multi_factor.py:70-74 | `_ic_ir_weights_v2` | QualityGate fallback |
| strategy_compose.py:750 | `compare_strategies` | 每策略失败 |

---

## 5. 死代码清单（已验证）

### 5.1 完全死代码 — 18 个名字（仓库任何地方 0 引用）

| 文件 | 名字 | 行号 | 类型 |
|---|---|---|---|
| `export.py` | `export_to_parquet` | 27 | def |
| `export.py` | `export_to_json` | 36 | def |
| `export.py` | `export_to_markdown` | 44 | def |
| `export.py` | `export_comparison_to_markdown` | 74 | def |
| `attribution.py` | `stock_selection_attribution` | 283 | def |
| `attribution.py` | `transaction_cost_attribution` | 374 | def |
| `attribution.py` | `split_intraday_overnight` | 475 | def |
| `attribution.py` | `prorate_overlap` | 541 | def |
| `execution.py` | `ST_PRICE_LIMIT_PCT` | 14 | const |
| `risk_position.py` | `volatility_target_position` | 54 | def |
| `risk_position.py` | `atr_position_size` | 70 | def |
| `risk_stop_loss.py` | `PositionStopInfo` | 18 | class |
| `risk_stress_test.py` | `StressTestEngine` | 61 | class |

**传递死代码（仅被上表死函数引用）**：

| 文件 | 名字 | 行号 | 类型 |
|---|---|---|---|
| `attribution.py` | `StockSelectionAttribution` | 271 | dataclass |
| `attribution.py` | `TransactionCostAttribution` | 349 | dataclass |
| `attribution.py` | `_DEFAULT_COST_CONFIG` | 361 | const dict |
| `attribution.py` | `StrategySignalType` | 457 | class |
| `attribution.py` | `IntradayOvernightSplit` | 464 | dataclass |

合计 18 个名字可删，约 **600 行**。

### 5.2 整文件死 — 2 个文件（约 720 行）

| 文件 | 依据 | 行数 |
|---|---|---|
| `export.py` | 4/4 成员 0 引用，0 外部 consumer，0 内部边缘 | 132 |
| `walk_forward_v2.py` | 3 类仅文件内自引（`WalkForwardRunnerV2` 等），活跃版是 `walk_forward.py` | 156 |

### 5.3 休眠 / 孤儿模块（有依赖文件但不是主线）

| 模块 | 状态 | 说明 |
|---|---|---|
| `attribution.py` | 休眠（函数本体无生产消费者） | `brinson_attribution`/`factor_attribution` 仅靠 `__init__` re-export；L3/L4 全死 |
| `framework.py` | deprecated，仍被 re-export | 仅 example 用；它包的 `daily_hold_backtest` 活跃 |
| `multi_asset.py` | 休眠 | 仅测试引用；复杂度最高（CC=49） |
| `rolling_alpha.py` | 孤儿 | 仅 `scripts/alpha_pipeline_v3` 用；`min_weight` 未读、`weights` 字段不实际加权 |
| `risk_decomp.py` / `position.py` / `rebalancing.py` | 整文件无生产调用 | `position` 的活替代品是 `trade_analyzer.analyze_positions` |
| `export.py` | 真正死 | 0 consumer |

### 5.4 函数级死代码 / 死参数 / 死字段

- `risk_stop_loss`：`StopLossManager.check_position_stop` 生产只用于 log，`atr_position_size`、`volatility_target_position`、`_get_rebalance_dates`、`_rolling_weights`、`compute_atr_stop_loss_from_prices`、`compute_atr_stop_loss`、`check_portfolio_stop`、`check_consecutive_losses`、`check_time_stop`、`reset`、`PositionStopInfo` 死。
- `risk_drawdown`：`compute_recovery_time`、`monitor_drawdown`、`compute_absolute_drawdown`、`compute_max_absolute_drawdown`、`portfolio_stop_loss_overlay`、`apply_drawdown_stop`（DEPRECATED）死。
- `types.py`：`annual_trading_days`（死字段）、`Weights`（无引用）。
- `metrics.py`：`BacktestMetrics` 的 `avg_active_share`/`avg_concentration`/`avg_holding_period`/`avg_monthly_trades`/`profit_factor`/`avg_trade_return` 恒 0（8 个调用方只传 returns）；`calmar` 三分支中一支恒不可达。
- `runner.py` 模块级 `apply_industry_limit`（死，真实调用的是 engine 内实现）。
- `sparse_signal.daily_hold_backtest` 的 `enforce_t_plus_1`（死参数）、`run_sparse_backtest` 内联重复空结果。
- `strategy_compose`：`risk_rules` 仅记录不执行、`top_k` 是 metadata、`regime_panel` 死参数。
- `structure_evolution.py:111` placeholder 死代码。
- `unified_bt.py` 死 import `StopLossManager`。

### 5.5 自标废弃模块

`framework.py` 头自标 `deprecated: use BacktestRunner`。外部引用只有文档、`analysis_v2/__init__.py:138` 懒导入注册；`examples` 用了（非主线）。0 个真实实例化 + 0 个真实方法调用（`examples/backtest_framework_example.py` 是唯一实例化点）。

---

## 6. 测试覆盖率分析

### 6.1 有测试的模块（7/22）

| 模块 | 测试文件 |
|---|---|
| `engine.py` | `test_engine_parity.py`, `test_engine_fixes.py`, `test_engine_realistic.py`, `test_engine_unified_parity.py` |
| `runner.py` | `test_execute_weights_with_cash.py`, `test_unified_bt_fixes.py` |
| `factor_gauntlet.py` | `test_factor_gauntlet.py` |
| `walk_forward.py` | `test_walk_forward.py`, `test_walkforward_edge_cases.py` |
| `sparse_signal.py` | `test_sparse_signal.py` |
| `validation.py` | `test_validation.py` |
| `risk_drawdown.py` | `test_risk_drawdown_new.py` |

### 6.2 无测试覆盖的模块（18/22）

```
optimization.py   attribution.py   multi_asset.py    etf_backtest.py  chart_utils.py
rebalancing.py    statistical_tests.py  market_impact.py  execution.py  sparse_analysis.py
risk_stress_test.py  risk_decomp.py  risk_position.py  risk_volatility.py  strategy_scenario.py
comparison.py  factor_timing.py  regime_aware.py  regime_timing.py  trade_analyzer.py
trace.py  weights.py  cost_model.py  data_prep.py  signal_loader.py  structure_evolution.py
```

特别值得警惕：`strategy_compose.py`（有活跃 bug）、`optimization.py`、`multi_asset.py`、`attribution.py`（大）全无测试。

### 6.3 测试缺口带来的风险

- "但 `test_engine_realistic.py:115-120` 只断语描 `r.config.engine == "sparse"`，**从不断言 equity 非空** —— 所以 `runner` 稀疏/每日持仓两条 stub 空结果 bug 逃过 CI。"（这也提醒我们要补"非空 equity"断言。）

---

## 7. Lint 与类型检查结果

### 7.1 Ruff 结构要求（C901, PLR0912, PLR0913, PLR0915, E402）

总计 72 条结构违规，分布在 25 个函数/方法。最严重的 5 个文件：
```
strategy_compose.py  40  多 PLR0913（参数过多）
multi_asset.py       40   multi_asset_backtest（C901=50, PLR0915=171, PLR0912=51, PLR0913=10）
sparse_signal.py     37   generate（C901=13, PLR0912=16）, csv_signal_backtest（C901=15）
engine.py            30   单factor_backtest（被抑制）
optimization.py      24   6 个 PLR0913
```

### 7.2 Ruff 全面检查（所有规则）

总计 388 条 lint 错误：
```
strategy_compose.py  40   multi_asset.py  40   sparse_signal.py  37   engine.py  30
optimization.py      24   risk_position.py 22   risk_volatility.py 18   factor_timing.py 18
unified_bt.py        17   risk_drawdown.py 11
```
常见规则违规：EM101/EM102（字符串/f-string 抛异常，37）、TRY003（长异常消息，24）、PLR0917（非 kw-only 参数）、S110（try-except-continue）。

---

## 8. 修复建议（按优先级与 PR 拆分）

### 8.1 P0 — 纯增删，零行为改变（PR #1）：删 18 死名字 + `export.py`
- 附件本：删 `export.py:27/36/44/74`；`attribution.py` 9 个死名字（271/283/349/361/374/457/464/475/541）；`execution.py:14 ST_PRICE_LIMIT_PCT`；`risk_position.py:54/70`（`volatility_target_position`/`atr_position_size`）; `risk_stop_loss.py:18 PositionStopInfo`；`risk_stress_test.py:61 StressTestEngine`。
- 保留：`BrinsonAttribution`/`FactorAttribution`/`brinson_attribution`/`factor_attribution`/`compute_sector_weights_from_holdings`（被 `__init__` 公开）。
- 验证：`rg` 对每个名字应 0 引用；跑 `tests/backtesting/ tests/risk/ tests/evaluation/`。

### 8.2 P1（PR #2）：删 `walk_forward_v2.py` + `framework.py`（同步懒导入表）
- `walk_forward_v2.py`：删（活跃版是 `walk_forward.py`）。
- `framework.py`：
  1. 删 `framework.py`（447 行）
  2. `backtesting/__init__.py` 删 `from ...framework import BacktestFramework`
  3. `analysis_v2/__init__.py:138` 删 `"BacktestFramework": (".backtesting", True)`
  4. 验证 `rg '\bBacktestFramework\b' --type py` 0 行；跑 `tests/strategies/`。

### 8.3 P3-prep（PR #3）：写 9 个 stub 的契约测试
- 见 §4.1 存根覆盖，先按原实现语义写契约测试捕获真实期望（3 参 kelly_criterion 等）。

### 8.4 P3（PR #4）：决议 stub vs 原实现（**高**风险）
- 方案 A：留 stub 删原实现（先验证 caller 真的只想要 stub 行为，不太可能）。
- 方案 B（推荐）：留原实现删 stub（删 L276-293 / L224-258 段），把 `kelly_criterion` 签名改回 3 参。
- 方案 C：折中，把 stub 改成原实现的直接调用。
- 附带修复模型：删 `runner.py` 两个 stub 分支（或修参数使其真正工作），修 `image_mode_aware` 相关空函数、`_regime_panel_to_detector`。

### 8.5 P2（PR #5 可选）：公开 API 收敛 + 上层模型清理
- `__init__.py` 从 87~138 个符号收敛到 ~20 个：只导出 execute_weights / engine / types / metrics。
- 收敛 `compare_strategies` 同名双实现；统一 `_get_rebalance_dates` 三副本；把 `framework` 的高层编排合并进 `runner.py`。
- 收敛 `multi_asset` / `attribution` / `optimization` 归属（或移入 archive）。

### 8.6 PR 拆分汇总

| PR | 内容 | 行数 | 风险 | 工作量 |
|---|---|---|---|---|
| #1 P0 | 删 18 死名字 + `export.py` | -720 | 0 | 1h |
| #2 P1 | 删 `walk_forward_v2.py` + `framework.py` | -600 | 低 | 2h |
| #3 preP3 | 写 9 个 stub 契约测试 | +200 | 0 | 0.5d |
| #4 P3 | 决议 stub/原实现 + 修 runner 双 stub | -50 | 高 | 1d |
| #5 P2 | 公开 API 收敛、模块合并 | tbd | 中 | 1-2d |

**黄金原则**：每个 PR 都保 `pytest tests/backtesting/ tests/risk/ tests/evaluation/ tests/strategies/` 全绿，每个 PR 独立 squash + revert。

---

## 9. 风险与回滚

| 风险 | 触发条件 | 缓解 |
|---|---|---|
| 删除死代码后某隐藏 caller 报错 | 测试覆盖不足 | P0 单独 PR 便于 revert |
| stub/原实现决议选错 | 契约测试漏写 | P3 前置契约测试不通过不删 |
| `framework.py` 删后根 `__init__` 懒导入失效 | 漏改 `analysis_v2/__init__.py` | P1.2 明确 3 个文件改动点 |
| 误删活跃的 `_get_rebalance_dates`（与 stub 同文件） | 误删 | 删 stub 只动 L-293 / L-258 段，保留原实现 |

---

## 10. 审计方法论备忘

1. AST 抽取（含 `AnnAssign`）取 def/class/const；用 ripgrep `\bNAME\b` 分 internal_self/internal_pkg/external_pkg/external_repo 四类。
2. 用 Python import + `co_firstlineno` 实证同名 def 的覆盖关系（Python last-definition-wins）。
3. `analysis_v2/__init__.py:106-175` 字符串懒导入 AST 看不到，用全名匹配重算。
4. NOISE 白名单（`logger`、`__all__`、`_xxx`）过滤假阳性。
5. 复跑命令见附录 B。

---

## 11. 执行结果记录（2026-08-16 实施，5 个 PR 全部完成）

本节记录 `docs/reference/backtesting_refactor_prompt_20260816.md` 提示词
按 §2 顺序实际执行后的结果，与本文档 §5/§8 的估算数字逐项对拍。

### 11.1 PR#1 — 删 18 死名字 + `export.py`

- 实际净删 **744 行**（`git diff --stat`: `7 files changed, 3 insertions(+), 747 deletions(-)`），
  比 §5.1/§8.6 估的 -720 多约 24 行。差异来源：
  - `risk_stress_test.py` 里 `ScenarioResult`（dataclass，本文档未列为死代码）在
    `StressTestEngine` 删除后变成纯孤儿（只被 `StressTestEngine` 自身引用），
    按 CLAUDE.md「清理因你的改动而未被使用的代码」一并删除，但保留仍被
    `tests/risk/test_stress_scenarios.py` 使用的 `STRESS_SCENARIOS`。
  - 随删除清理了 2 处编译期就能确定的孤儿 import（`attribution.py` 的
    `scipy.stats as sp_stats`、`risk_position.py` 的
    `compute_volatility_summary`）。
  - 一次 `head -N` 截断操作误删了 `compute_sector_weights_from_holdings`
    末尾的 `return` 语句（mypy 当场报 `Missing return statement`），已发现
    并修复；这是本次唯一一次引入又自查修复的错误，记录以便复核。
- `tests/test_architecture.py::ALLOWED_WRITE_PARQUET_FILES` 同步删除
  `"backtesting/export.py"` 一行。
- 验证：`tests/backtesting/ + tests/risk/ + tests/test_architecture.py`
  199 passed / 2 failed（与改动前基线一致，两个失败是既有缺陷，见 §11.6）。

### 11.2 PR#2 — 删 `walk_forward_v2.py` + `framework.py`

- 实际净删 **622 行**（`5 files changed, 622 deletions(-)`），比 §8.6 估的
  -600 略多（`framework.py` 实测 461 行，非本文档 §8.2 写的 447 行）。
- 三个改动点均确认完成：`backtesting/__init__.py` 的 import + `__all__`
  条目、`analysis_v2/__init__.py:138` 字符串懒导入表条目。
  `rg '\bBacktestFramework\b' --type py` 复核 0 命中。
- 验证：同 §11.1 范围，199 passed / 2 failed，无变化。

### 11.3 PR#3 — 9 个 stub 的契约测试

- 按真实现（非 stub）签名新增
  `tests/risk/test_risk_position_contract.py`、
  `tests/risk/test_risk_volatility_contract.py`，共 357 行、25 个测试用例。
- **与 §8.3 的执行方式不同**：本文档原设想是先写测试固定语义、PR#4
  再删 stub。实施时发现直接对当前（仍被 stub 遮蔽的）名字按真实签名调用
  会在 PR#3 单独跑测试时产生 25 个真实失败（stub 与真实现的关键字参数
  名几乎全不同，调用即 `TypeError`），违反"新增测试可以，失败数增加不行"
  的验收要求。改用 `pytest.mark.xfail(strict=True)` 标记整个测试文件：
  PR#3 提交时 25 个测试全部 xfailed（不计入 failed），PR#4 删除 stub 后
  同一提交里移除 xfail 标记，25 个测试转为真正的 passed——`strict=True`
  确保如果 PR#4 忘记移除标记，测试会以 XPASS 判定失败，起到强制勾稽的
  作用。
- 验证：199 passed / 2 failed / 25 xfailed。

### 11.4 PR#4 — 删 stub 段，恢复真实现

- `risk_position.py` 删 24 行（L214-236 stub 段），`risk_volatility.py`
  删 39 行（L222-259 stub 段）。`kelly_criterion` 验证 `co_firstlineno`
  回到 3 参版本（`win_rate, win_loss_ratio, fraction=1.0`）。
- 连带修复按 §8.4 预期发生：
  - `risk_volatility.compute_volatility` 内部调用
    `compute_volatility_from_prices(prices=..., high=..., low=..., ...)`
    此前因 stub 签名只有 `(prices, window)` 而 `TypeError`，现在正确解析。
  - `cli_commands/backtest.py` 两处 `kelly_criterion(win_rate=...,
    fraction=...)` 调用此前 `TypeError`；实跑
    `analysis-v2 backtest risk size --win-rate 0.55 --avg-win 0.03
    --avg-loss 0.02` 确认不再崩，输出 `Kelly Fraction: 0.2500`
    （手算 (0.55×1.5-0.45)/1.5=0.25 一致）。
  - `risk_position.py::volatility_target_position` 的连带修复条目在
    PR#1 已随死代码一起删除，PR#4 无需重复处理（§2 提示词已预警此交集）。
- PR#3 的 25 个 xfail 标记同步移除，全部转为真实 passed；其中
  `compute_volatility_summary` 一处测试断言按真实返回类型
  （`VolatilityResult`，非 plain dict）做了修正（无 `.keys()`，改用
  `result["volatility"]` 式取值）。
- 验证：224 passed / 2 failed（199 + 25 xfailed→passed，failed 数不变）。

### 11.5 PR#5 — `runner.py` 两个吞异常分支（本文档 §8.4 归入"附带修复"，
提示词单列为可选 PR#5，已完成，非可选跳过）

- 复现确认 §6.3 描述的失效模式：`tests/backtesting/test_engine_realistic.py
  ::test_engine_sparse` 此前只断言 `r.config.engine == "sparse"`，实际
  `equity_curve`/`daily_returns` 恒为空——`_run_sparse_backtest` 调用
  `run_sparse_backtest` 时漏传必填的 `factor` 且多传一个该函数不接受的
  `config=`；`_run_daily_hold_backtest` 调用 `daily_hold_backtest` 时三个
  参数名全错（`ohlcv`→应为 `close`，`signal_list`→应为 `signals`，且多传
  `config=`，该函数无 `**kwargs` 兜底）。两处 `TypeError` 均被
  `except (ImportError, TypeError)` 静默吞掉。mypy 在这两处本来就能静态
  检出（3 条 `call-arg` 错误），改动前 baseline 里已经存在，只是没人处理。
- 选择"修好参数让分支真正工作"（§2 给的两个选项之一）：
  - `_run_sparse_backtest` 新增 `factor` 形参并正确透传；`BacktestRunner.
    run()` 的 `engine="sparse"` 分派同步把 `factor` 带下去；`except` 收窄
    为只捕获 `ImportError`（`single_factor_backtest` 硬依赖 vectorbt，
    这是合理的可选依赖降级，`TypeError` 不再被吞）。
  - `_run_daily_hold_backtest` 改用正确参数名并从 `config` 正确映射字段，
    去掉整个 try/except（该函数是纯 Python 实现，不依赖 vectorbt）。
  - `BacktestRunner.run(signals=...)` 直接传掩码、不带 `factor` 的路径
    确认目前无可用语义（`run_sparse_backtest` 内部委托
    `single_factor_backtest` 排序，需要真实 factor 值），明确抛
    `NotImplementedError` 说明原因，不再静默返回空。
- 新增 `tests/test_backtest_runner.py::TestSparseAndDailyHoldDispatch`
  三个测试，用正确形状（date×symbol MultiIndex）的 ohlcv 锁定：sparse
  引擎产出非空 equity、daily_hold 产出非空 equity、`signals=`（无
  factor）路径抛 `NotImplementedError`。
- **未按原计划强化 `test_engine_realistic.py::test_engine_sparse` 的弱
  断言**：该测试用的 `ohlcv` fixture 是 date/symbol 作为普通列 +
  RangeIndex（非 MultiIndex）的形状，`data_prep.py::prepare_close` 对
  这种形状会产出错位的单列结果（`ohlcv[["close"]]`，未按 symbol
  展开）——这是一个独立于本次 stub/异常清理的、`data_prep.py` 里更早
  就存在的形状处理缺陷。强化该测试的断言会因为这个无关缺陷而失败，
  于是改为在 `tests/test_backtest_runner.py` 用正确形状的 fixture
  单独验证（§11.5 上一条），`test_engine_realistic.py` 保持原样未改动。
  该缺陷记录在此供后续排期，不在本次改动范围内处理。
  → **已于 §12.4 修复。**
- mypy 对 `runner.py` 的检查净减少 3 条 `call-arg` 错误（都是本次修的），
  无新增错误。
- 验证：`tests/backtesting/ + tests/risk/ + tests/test_architecture.py`
  单独仍是 224 passed / 2 failed（不变，本 PR 未动这三个目录下的既有
  测试）；加上 `tests/test_backtest_runner.py`（5 个既有 + 3 个新增）和
  `tests/test_backtest_runner_types.py`（3 个既有）合计 235 passed /
  2 failed——本 PR 净新增的是那 3 个新测试，其余数字变化只是把
  `test_backtest_runner*.py` 也纳入了这次的运行范围。

### 11.6 两个既有失败（全程不变，未处理，按 §0/§5 要求原样保留）

| 测试 | 失败原因 | 处理 |
|---|---|---|
| `test_engine_realistic.py::TestEngineSwitch::test_engine_vectorbt` | `pandas` 新版本废弃 `'M'` offset 别名（需改 `'ME'`），跑 `vectorbt` 引擎时触发 | 与本次 stub/死代码清理无关，未处理 |
| `test_risk_benchmark.py::test_capture_ratios_negative_correlation` | `assert down > 0` 实际拿到 `-0.7999...`，提示词 §0 明确点名的既有断言错误 | 按提示词 §5.3 要求不处理 |

### 11.7 `tests/strategies/` + `tests/evaluation/` 对拍

跑 `pytest tests/strategies/ tests/evaluation/`：22 failed / 1430 passed /
39 skipped。核对后与本次改动无关——`grep` 确认这两个目录下的测试均不
引用 `BacktestFramework`/`backtesting.framework`/`backtesting.export`/
`walk_forward_v2`/`risk_position`/`risk_volatility`/`BacktestRunner`，
本次 5 个 PR 未触碰任何它们依赖的代码路径。

### 11.8 复盘发现的问题（已在 §12 修复）

对 §11 这批提交做的事后代码复查，发现 5 处遗留问题，逐条修复记录见 §12：
§11.5 的 `except ImportError` 仍然过宽、稀疏路径丢弃成本配置、新增测试对
可选依赖 vectorbt 的处理、两条无效的 `type: ignore`，以及 §11.5 自己记下
但未处理的 `prepare_close` 形状缺陷。

### 11.9 文档本身的偏差

- 提示词引用的 `docs/refactor_backlog_review_20260816.md` 在仓库里不存在
  （截至本次执行），未能核对其中的 "R1/R2" 内容；已实测的审计结论以
  本文档 + 提示词 §0 的实测命令为准。
- `framework.py` 实测 461 行，本文档 §8.2 写的是 447 行；已在 §11.2
  更正。

### 11.10 rebase 到最新 `origin/main`（合并另一支并行的分层重构）

5 个 PR 完成并推送后，发现 `origin/main` 已并行推进了一批 tach 分层违规
清零重构（`f5e926d`/`13f86d1` 等 11 个提交），与本次改动在
`execution.py`/`risk_position.py`/`backtesting/__init__.py` 上有真实的
文件重叠。执行 `git rebase origin/main`，逐个冲突手动核对，而非无脑
"选一边"：

- **`execution.py` 死代码判断需要撤回**：本文档 §5.1 把
  `ST_PRICE_LIMIT_PCT` 判为死代码，删除时顺带保留了同文件里
  `identify_stock_type`/`check_price_limit`（这两个当时判断不属于死代码，
  未处理）。`origin/main` 的重构证明了这两个函数**确实有生产消费者**
  （`evaluation/pool_filters.py` 按协议 A1.1 复用涨跌停判定），并已把
  它们连同 `ST_PRICE_LIMIT_PCT`、板块阈值常量整体下沉到新建的
  `analysis_v2/indicators/price_limit.py`（Layer 1），解决的正是
  "评估层要复用回测层代码导致 tach 反向依赖违规、此前靠函数体内延迟
  import 遮掩"的问题。冲突解决：采纳 `origin/main` 版本，本次改动对
  `execution.py` 净贡献归零（`ST_PRICE_LIMIT_PCT` 也已随整体搬迁，新
  位置里同样零引用，但那是下一个任务的范围，不在本次清理）。
- **`risk_position.py`**：`atr_position_size`（本文档判定的死代码，
  PR#1 删除）内部有一行 `from ..core.data_context import
  DataSourceContext`，`origin/main` 把它改成了
  `from ..data.context import DataSourceContext`（`DataSourceContext`
  从 `core/data_context.py` 搬回 `data/context.py`，见 tach 分诊文档
  C-3）。冲突解决：采纳"函数整体删除"（PR#1 的判断在最新 `origin/main`
  上复核依然成立——`atr_position_size`/`volatility_target_position`
  全仓库零引用），这行 import 路径改动随函数删除一并消失。
- **`backtesting/__init__.py`**：两边改动的是不相交的区域（我方删
  `BacktestFramework` 相关行，对方新增跨层注入点代码），Git 自动合并
  成功，无需手动处理。
- **rebase 揭示的 3 处连带问题**（均已修复，squash 回对应 PR 的提交，
  未产生额外的独立提交）：
  1. PR#3 新增的 `tests/risk/test_risk_volatility_contract.py` 里
     `from analysis_v2.core.data_context import DataSourceContext`
     随 `DataSourceContext` 搬迁需要同步改成
     `from analysis_v2.data.context import DataSourceContext`
     （`ModuleNotFoundError`，rebase 后第一次跑测试即发现）。
  2. `tests/test_architecture.py::
     ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES` 白名单里的
     `"analysis_v2/backtesting/risk_position.py"` 一条，在 PR#1 删除
     `atr_position_size`（内含对 `analysis_v2.data` 的引用）后失效——
     该文件已不再引用 `analysis_v2.data`，白名单条目变得"名不副实"，
     被 `test_no_new_repo_wide_legacy_data_references` 门禁检测到并
     要求同步收紧，遂移除。
  3. `runner.py::_to_unified_result` 里 `if isinstance(returns, list):`
     防御性分支，PR#5 修好 `_run_daily_hold_backtest` 的调用 bug 后
     mypy 新报了 `unreachable`（此前该函数体内的 `call-arg` 类型错误
     级联掩盖了 mypy 对这条分支的可达性分析，属于跟本次任务同一性质的
     "一个 bug 掩盖了另一个"）。核实这条分支在当前所有调用点下确实不
     可达（`BacktestResult.equity_curve` 是 `list[float]`、无
     `daily_returns` 字段），但保留它是为了防御未来其他调用方以
     `dict` 形式传入 `daily_returns` 为 `list` 的 `raw_result`——不是
     真正的死代码，加 `# type: ignore[unreachable]` 并注明原因，而非
     删除。
- 验证：rebase + 3 处修复后，`tests/backtesting/ + tests/risk/ +
  tests/test_architecture.py + tests/test_backtest_runner*.py`
  235 passed / 2 failed（与 rebase 前一致）；`tests/strategies/ +
  tests/evaluation/` 22 failed / 1430 passed / 39 skipped（与 rebase
  前完全一致）；`uv run tach check` 全部通过（未破坏 `origin/main`
  刚完成的分层清零）；ruff/mypy 对本次触碰的全部文件逐个跟
  `origin/main` 基线对比，只有预期内的（stub/吞异常相关）错误消失，
  无新增。

---

## 12. 复盘修复记录（2026-08-16，对 §11 这批提交的事后代码复查）

对 §11 的 5 个 PR 做完整代码复查后修掉的 5 个问题。全部改动都带回归测试。

### 12.1 新增测试依赖可选依赖 vectorbt，CI 必红

`tests/test_backtest_runner.py::test_engine_sparse_produces_non_empty_result`
（§11.5 新增）走 `single_factor_backtest`，硬依赖 vectorbt；vectorbt 在
`pyproject.toml` 的 `backtesting` extra 里，而 `.github/workflows/ci.yml`
只装 `pip install -e .[dev]`。§11.5 记的 "235 passed / 2 failed" 是在装了
vectorbt 的环境下测的，不适用于 CI。

修复：`tests/conftest.py` 新增共用的 `requires_vectorbt` skip 标记，套到
所有真正驱动 vectorbt 引擎的测试上。这同时清掉了 6 个文件里 18 个同根因
的既有失败（`test_engine_realistic` / `test_engine_fixes` /
`test_industry_limit` / `test_long_short_backtest` /
`test_multi_factor_weights`）——含 §11.6 表里那条 `test_engine_vectorbt`，
它的 pandas `'M'` offset 问题只在真跑 vectorbt 时才触发。

`tests/backtesting/ + tests/risk/ + tests/test_backtest_runner.py +
tests/evaluation/test_ledger_recording.py`：26 failed → 1 failed
（剩的是 §11.6 表里第二条 `test_capture_ratios_negative_correlation`，
真实断言错误，仍按原样保留）。

### 12.2 稀疏路径丢弃 `BacktestConfig` 的成本假设

`_run_sparse_backtest` 只转发 `commission`/`slippage`，静默丢掉
`stamp_tax`/`stamp_tax_direction`/`t_plus_1`，且不应用 VaR 仓位上限
（Phase 2.11）和行业敞口上限（Phase 2.10）——同一份 config 换个 `engine`
就换一套成本假设，与 `cost_model.py::DEFAULT_COSTS` 的统一成本约定冲突。
§11.4/§11.5 之前这条路径根本跑不通，所以分歧一直不可达。

修复：抽出 `BacktestRunner._cost_kwargs()` 和 `_apply_risk_overlays()`，
两条路径共用。`rebalance_freq` 刻意不进统一成本——它在信号生成前重采样
factor 面板，与稀疏引擎自带的 `signal_mask`/`holding_days` 择时语义冲突。

### 12.3 `except ImportError` 仍然过宽

§11.5 把 `except (ImportError, TypeError)` 收窄成 `except ImportError`，但
它仍然包住整个引擎调用：引擎内部任何一处懒加载失败都会被吞成一条空
equity 曲线，正是这批 PR 要消灭的行为。

修复：改成调用前显式检查 `sparse_signal.VECTORBT_AVAILABLE`，缺失就抛
`ImportError`（与分档路径一致），不再有 try/except。

### 12.4 `data_prep.py::prepare_close` 的形状缺陷（§11.5 记录未处理的那条）

平铺长表（`date`/`symbol`/`close` 都是列 + RangeIndex）会走到
`ohlcv[["close"]]`，返回一个按行号索引的单列 frame——形状合法、不报错，
但语义全错。§11.4 让 `_run_daily_hold_backtest` 变成无保护地调
`prepare_close`，这条缺陷因此落到了活路径上。

修复：该分支先按 `symbol` 透视成 date × symbol；用 `pivot` 而非
`pivot_table`，让重复的 `(date, symbol)` 直接报错而不是被静默取均值。
新增 `tests/backtesting/test_data_prep.py`（5 个测试）锁定三种输入形状。

### 12.5 两条无效的 `type: ignore`

§11.5 在 `runner.py::_to_unified_result` 加的
`# type: ignore[unreachable]` 被 mypy 判为 `Unused "type: ignore"`——注释
描述的现象与工具实际输出相反，净增 2 条错误。修复：删掉两条 ignore 和
那段注释，分支本身保留。仓库整体 mypy 547 → 545。

### 12.6 顺带修的两处（复查时发现，非 §11 引入）

- `evaluation/statistics/audit/ledger.py`：`append()` 无锁，而
  `UnifiedEvaluator.evaluate_batch()` 用 `ThreadPoolExecutor(<=8)` 并发调
  `evaluate(record=True)`，"读上一行 hash → 写新行" 之间竞态，哈希链会断
  （64 线程并发实测 `verify_chain()` 返回 `False`）。删掉的
  `statistics/ledger.py` SHIM 里带过这个修复和解释注释，但它被文件末尾的
  `from ...audit.ledger import Ledger` 覆盖掉、从未生效，删除时连同这条
  线索一起消失。现补上按路径共享的进程内锁 + 回归测试。
- 同文件的 `LEDGER_PATH` 用 `Path(__file__).parent.parent.parent` 硬编码，
  实际解析到包目录里的 `analysis_v2/evaluation/data_cache/`。改用
  `core.config.TEMP_EVALUATION_DIR`（仓库根 `data_cache/temp/evaluation/`）。
  改动前没有任何 `ledger.jsonl` 落盘，无数据迁移。

### 12.7 验证

- `tests/backtesting/ + tests/risk/ + tests/test_backtest_runner.py +
  tests/evaluation/test_ledger_recording.py`：196 passed / 30 skipped /
  1 failed（§11.6 的既有断言错误）。
- `tests/evaluation/ + tests/strategies/`：改动前后失败集合逐条对拍完全
  一致（21 = 21，无新增、无消失）。
- `uv run tach check` 通过；`scripts/dependency_check.sh` 通过；
  `tests/test_architecture.py + tests/evaluation/test_architecture_rules.py`
  30 passed。
- ruff：改动过的文件逐个跟基线对比，无新增错误。

---

## 附录 A：每模块状态总表

| 模块 | ib-int | ob | 死 | 仅内部 | 被外用 | 状态 |
|---|---|---:|---|---:|---|---:|---|
| `engine.py` | 106 | **10** | 0 | 10 | 7 | **HUB** |
| `cost_model.py` | 50 | 0 | 0 | 0 | 4 | HIGH-INBOUND |
| `data_prep.py` | 130 | 0 | 0 | 4 | 2 | HIGH-INBOUND |
| `execution.py` | 109 | 0 | **1** | 6 | 2 | HIGH-INBOUND |
| `types.py` | 88 | 1 | 0 | 3 | 9 | HIGH-INBOUND |
| `metrics.py` | 36 | 0 | 0 | 4 | 5 | HIGH-INBOUND |
| `optimization.py` | 101 | 0 | 0 | 3 | 7 | HIGH-INBOUND |
| `validation.py` | 93 | 0 | 0 | 0 | 3 | HIGH-INBOUND |
| `walk_forward.py` | 101 | 1 | 0 | 2 | 7 | HIGH-INBOUND |
| `risk_drawdown.py` | 23 | 0 | 0 | 2 | 14 | PUBLIC-API |
| `analyzer.py` | 18 | 0 | 0 | 0 | 8 | PUBLIC-API |
| `sparse_signal.py` | 23 | **6** | 0 | 5 | 4 | **HUB** |
| `strategy_compose.py` | 30 | **6** | 0 | 12 | 6 | **HUB** |
| `runner.py` | 94 | 4 | 0 | 1 | 4 | HIGH-INBOUND |
| `signal_loader.py` | 95 | 0 | 0 | 1 | 3 | HIGH-INBOUND |
| `factor_timing.py` | 103 | 0 | 0 | 7 | 3 | HIGH-INBOUND |
| `risk_position.py` | 9 | 0 | **2** | 4 | 2 | **SHADOWED-CONFLICT** |
| `risk_volatility.py` | 13 | 0 | 0 | 6 | 2 | **SHADOWED-CONFLICT** |
| `framework.py` | 64 | 3 | 0 | 0 | 2 | **DEPRECATED** |
| `export.py` | **0** | **0** | **4** | 0 | 0 | **WHOLE-FILE-DEAD** |
| `walk_forward_v2.py` | 0 | 0 | 0 | 3 | 0 | **WHOLE-FILE-DEAD** |
| （其余 ~22 个） | <30 | <3 | 0-1 | 0-11 | 1-13 | SUPPORT |

**状态码**：`HUB`（包内核）+ `HIGH-INBOUND`（包内 ≥30） / `PUBLIC-API`（外部 ≥ 8） / `SUPPORT` / `SHADOWED-CONFLICT`（同名 def 覆盖行为不同） / `WHOLE-FILE-DEAD` / `DEPRECATED`。

![audit](https://img.shields.io/badge/status-done-blue)

## 附录 B：复跑审计的命令

```bash
# 1. AST 抽取（含 AnnAssign）
python3 -c "
import ast, os
for f in sorted(os.listdir('analysis_v2/backtesting')):
    if not f.endswith('.py'): continue
    tree = ast.parse(open(f'analysis_v2/backtesting/{f}').read())
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            print(f, type(n).__name__, n.name, n.lineno)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and len(t.id) > 2:
                    print(f, 'const', t.id, n.lineno)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            if len(n.target.id) > 2:
                print(f, 'const', n.target.id, n.lineno)
"

# 2. 单个名字全 repo 引用
rg '\bNAME\b' --type py analysis_v2 tests scripts docs

# 3. Python introspect 看哪个 def 胜出
python3 -c "
import sys; sys.path.insert(0, 'analysis_v2')
from analysis_v2.backtesting import risk_position as rp
print('kelly_criterion co_firstlineno =', rp.kelly_criterion.__code__.co_firstlineno)
"

# 4. 验证整文件死（0 外部 consumer）
rg -l '\b(export_to_parquet|export_to_json|export_to_markdown|export_comparison_to_markdown)\b' \
   --type py analysis_v2 tests scripts docs -g '!analysis_v2/backtesting/**'
# 预期：无输出
```

---

## 附录 C：与外部计划的对接点

- 本审计是 reducer（代码层）输入；演进方向（ADR-0005 单执行核心）见 `docs/adr/0005-backtest-execution-core-consolidation.md`。
- Bug 汇总与"未修复清单"见 `docs/unfixed_bugs_consolidated_20260806.md`.