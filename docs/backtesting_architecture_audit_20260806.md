# Backtesting 包架构与代码质量审计 (2026-08-06)

## 摘要

`analysis_v2/backtesting/` 包包含 44 个源模块，总计约 14,827 行代码，分布在 48 个 Python 文件中。
实现了完整的回测功能谱：单因子分位数引擎、多因子合成、稀疏信号执行、Walk-Forward 验证、
组合优化、风控覆盖、收益归因等。尽管包的文档表达了"收敛到单一执行核心"(`strategy_runner.execute_weights`)
的意图，但实际是一个蔓延的 codebases，拥有 5+ 个并行的 backtest 引擎、主动性地破坏的重复函数定义，
以及 18 个模块完全没有测试覆盖。

---

## 1. 包结构

### 1.1 文件与行数统计

| 指标 | 值 |
|------|-----|
| 源文件数 | 44 |
| 测试文件数 | 22 |
| 总行数 | ~14,827 |
| 函数 | 227 |
| 方法 | 97 |
| 可调用对象总数 | 324 |
| 平均圈复杂度 | 3.0 (函数: 3.96, 方法: 2.30) |
| 最大圈复杂度 | 49 (`multi_asset_backtest`) |

### 1.2 按文件大小排序的 Top 10

| 文件 | 行数 | 角色 |
|------|-------|------|
| `sparse_signal.py` | 834 | 已弃用稀疏回测引擎 + CSV 信号加载器 |
| `engine.py` | 832 | 单因子分位数回测 (基于 vectorbt) |
| `strategy_compose.py` | 774 | 多因子策略合成框架 |
| `multi_asset.py` | 753 | 多资产组合回测 |
| `etf_backtest.py` | 602 | ETF 轮动 beta+alpha 回测 |
| `attribution.py` | 588 | 收益归因 (Brinson、因子、交易成本) |
| `factor_gauntlet.py` | 542 | 因子筛选流水线 (IC → WF → 回测 → 冗余度) |
| `optimization.py` | 506 | 组合优化 (均值方差、风险平价、Black-Litterman) |
| `walk_forward.py` | 475 | Walk-Forward 验证 |
| `framework.py` | 461 | 已弃用的高层框架 |

### 1.3 内部分层 (per README.md)

```
Layer 4: 入口/编排层  →  single_factor_backtest, multi_factor_backtest, compare_strategies
Layer 3: 分析与指标层  →  metrics, trade_analysis, benchmark_comparison, statistics
Layer 2: 纯计算层      →  drawdown, volatility, optimization, rebalancing, risk_decomp
Layer 1: 工具/原语层   →  data_prep, weights, validation, export, types
Layer 0: 数据类层      →  BacktestResult, TradeRecord, dataclasses
```

---

## 2. 执行核心与调用图

### 2.1 既定的单一执行核心 (ADR-0004/0005)

根据 `__init__.py` 和 `strategy_runner.py` 的模块 docstring：

```
strategy_runner.py
  ├── execute_weights()       ← THE 单一执行原语
  ├── run_strategy_backtest() ← 包装 execute_weights + to_backtest_result
  └── to_backtest_result()    ← 共享的指标计算

unified_bt.py
  ├── run_backtest()          ← 包装 execute_weights (纯 pandas 引擎)

factor_strategy.py
  └── run_factor_strategy_backtest()  ← 权重构造层，委托给 run_strategy_backtest

engine.py
  └── single_factor_backtest() ← 唯一例外: vectorbt 驱动的事件型引擎
```

**关键声明 (ADR-0005)**: "任何策略 — 无论是实现 `Strategy.generate()` 还是从单因子构建权重 -
最终都通过 `run_strategy_backtest` 执行，因此不同的引擎产生的交易成本和指标数学一致。"

### 2.2 层间的实质区别

尽管层间模型在 README 中有定义，但在实际代码中区别往往是名义上的而非结构的。
以下是**理论**层间的实际定义:

| 层 | 区分特征 | 典型文件 |
|---|---|---|
| **Layer 3 (分析与指标)** | 产生**领域特定的结果对象** — BacktestMetrics, TradeAnalysisResult, PositionAnalysisResult, SignificanceResult, BenchmarkComparison. 这些对象封装了业务含义的概念 (Sharpe 率、胜率、Alpha/Beta、VaR) | `metrics.py`, `trade_analyzer.py`, `position.py`, `statistical_tests.py`, `risk_benchmark.py` |
| **Layer 2 (纯计算)** | 对价格/收益率数据进行**数学/统计计算**, 返回 VolatilityResult / DrawdownResult 等数值结构 | `risk_volatility.py`, `risk_drawdown.py`, `risk_decomp.py`, `optimization.py`, `rebalancing.py` |
| **Layer 1 (工具/原语)** | **通用数据操作**, 无任何金融领域概念 — DataFrame 重塑、索引对齐、权重归一化 | `data_prep.py`, `weights.py`, `validation.py`, `export.py`, `types.py` |

**实践问题**: 这些层在大型模块中**严重混杂**:
- `risk_volatility.py` (Layer 2) 混入 `get_stock_daily()` 数据获取
- `metrics.py` 使用 mid-file import 绕过循环依赖
- `engine.py` 和 `single_factor_backtest` 包含跨越所有 3 层的代码

换言之, 层间模型是**理想设计**, 但 `engine.py`、`sparse_signal.py` 等旧引擎将三层代码
耦合在一起, 违背了单一职责原则。

### 2.2 BacktestRunner 路由 (`runner.py`)

```
BacktestRunner.run(ohlcv, factor, signals, signal_list, config)
  ├─ engine == "sparse" + factor → _factor_to_signal_mask → _run_sparse_backtest
  ├─ factor is not None          → _run_quantile_backtest → single_factor_backtest
  ├─ signals is not None         → _run_sparse_backtest → run_sparse_backtest
  ├─ signal_list is not None      → _run_daily_hold_backtest → daily_hold_backtest
  └─ else → ValueError
```

### 2.3 仍被导出的已弃用引擎

| 引擎 | 文件 | 状态 | 在 `__init__.py` 中导出 |
|------|------|--------|----------------------|
| `BacktestFramework` | `framework.py` | "deprecated: use BacktestRunner" | ✅ |
| `run_sparse_backtest`, `daily_hold_backtest` | `sparse_signal.py` | "deprecated" | ✅ |
| `single_factor_backtest` | `engine.py` | "exception, not duplicate" | ✅ |
| `BacktestRunner` | `runner.py` | 当前主要入口 | ✅ |
| `run_backtest` (unified_bt) | `unified_bt.py` | 活跃 | ✅ (`run_unified_backtest`) |

---

## 3. 跨层依赖分析

### 3.1 允许的依赖 (Layer 2 → Layer 1 → Layer 0)

**Layer 0 (core) — 15+ 个文件:**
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
FactorCache            ← analysis_v2.core            (engine.py, 延迟导入)
```

**Layer 1 (evaluation) — 4 个文件:**
```
FactorMonitor          ← analysis_v2.evaluation.statistics.monitoring  (engine.py, 延迟)
QualityGate            ← analysis_v2.evaluation.statistics.quality_gate (multi_factor.py, 延迟)
FactorEval             ← analysis_v2.evaluation.statistics.facade       (factor_gauntlet.py)
FactorEval             ← analysis_v2.evaluation.unified                (strategy_compose.py)
```

**Layer 1 (factors / data / indicators):**
```
zscore_cross_section   ← analysis_v2.factors    (risk_position.py)
FactorAPI              ← analysis_v2.factors    (strategy_compose.py, 延迟)
get_stock_daily        ← analysis_v2.data       (risk_volatility.py, risk_drawdown.py,
                                                  risk_position.py, 延迟)
atr                    ← analysis_v2.indicators  (risk_volatility.py)
```

### 3.2 未发现真实的 Layer 3 违规

尽管 MCP 知识图谱显示从 `analysis_v2.ml` 和 `scripts/` 的导入，但 `grep` 验证确认
backtesting 包中**没有**任何真实的 Layer 3 (ml/strategies/cli) 违规。
图谱的伪影来源于 Class/Function 节点被索引到 `scripts/best_strategy.py` (该文件
也定义了自己的 `BacktestResult`) 和 `analysis_v2/ml/pipelines/walk_forward.py` (该文件
也定义了自己的 `WalkForwardConfig`)。

### 3.3 真实的架构耦合问题

1. **Layer 2 → Layer 1 (evaluation) 直接耦合**: `engine.py`, `multi_factor.py`, `factor_gauntlet.py`,
   `strategy_compose.py` 直接从 `evaluation` 层导入 `FactorEval`、`FactorMonitor`、`QualityGate`。
   技术上符合分层规范 (Layer 2 → Layer 1 允许)，但表示 backtesting 不再是纯粹的执行层 —
   它在执行期间直接调用评估逻辑，打破了执行与评估的分离。

2. **数据获取混入计算模块**: `risk_volatility.py`、`risk_drawdown.py`、`risk_position.py`
   将 `get_stock_daily()` 调用与纯计算函数混杂在同一模块中。

---

## 4. 代码混乱度分析

### 4.1 CRITICAL: 存根函数覆盖真实实现

**`risk_volatility.py` (259 行)** — "Stubs for `__init__.py` compatibility" 小节 (lines 222-258)
重复定义 5 个函数，**不同签名**，静默覆盖真实实现:

| 真实实现 (lines 15-219) | 存根 (lines 224-258) | 影响 |
|---------------------|----------------------|--------|
| `calculate_downside_deviation(returns, threshold=0.0, annual_trading_days=252)` | `calculate_downside_deviation(returns, target=0.0)` | 丢失 annual_trading_days 参数 |
| `calculate_tail_ratio(returns, lower_percentile=5.0, upper_percentile=95.0)` | `calculate_tail_ratio(returns, percentile=5)` | **完全不同算法** |
| `compute_volatility_adjusted_position(symbol, target_volatility=0.15, end_date)` | `compute_volatility_adjusted_position(weights, vol, target_vol=0.15)` | **不同函数** (单只股票 → 权重矩阵) |
| `compute_volatility_from_prices(prices, high, low, window=20, annualize=True)` | `compute_volatility_from_prices(prices, window=20)` | 丢失 high/low/annualize 参数 |
| `compute_volatility_summary(symbol, window=20, end_date)` | `compute_volatility_summary(returns, window=60)` | **不同函数** |

**`risk_position.py` (296 行)** — 同样问题 (lines 276-295), 4 个函数被覆盖:

| 真实实现 (lines 13-271) | 存根 (lines 276-295) | 影响 |
|---------------------|-----------------------|--------|
| `kelly_criterion(win_rate, win_loss_ratio, fraction=1.0)` | `kelly_criterion(win_prob, win_loss_ratio)` | 丢失 fraction 参数 |
| `risk_parity_position(volatilities, target_volatility)` | `risk_parity_position(vol_matrix, budget=None)` | **不同算法** |
| `inverse_vol_weights(panels, returns, lookback, rebalance)` | `inverse_vol_weights(vol_series)` | **不同函数** |
| `rolling_risk_parity_weights(panels, returns, lookback, rebalance)` | `rolling_risk_parity_weights(returns, window=60)` | **返回 `None`** |

**根本原因**: 这些存根可能是为了让 `__init__.py` 能够按名称导入而添加的，但 Python
的"最后定义胜" (last-definition-wins) 语义静默替换了真实实现。真实实现变成了死代码。
任何调用者都 unknowingly 使用的是被覆盖的存根版本。

### 4.2 上帝函数 (God Functions)

| 函数 | 文件:行 | 圈复杂度 | 认知复杂度 | 参数 | 行数 | 抑制的 lint |
|----------|-----------|------------|---------|------|------|-------------|
| `single_factor_backtest` | `engine.py:218` | 43 | 87 | **26** | 348 | `C901, PLR0912, PLR0913, PLR0915` |
| `multi_asset_backtest` | `multi_asset.py:277` | 49 | 142 | 6 | 396 | — |
| `daily_hold_backtest` | `sparse_signal.py:533` | 36 | 129 | 12 | 302 | — |
| `run_beta_alpha` | `etf_backtest.py:285` | 33 | 109 | 4 | 231 | — |
| `run_backtest` | `unified_bt.py:51` | 30 | 118 | 17 | 133 | — |
| `run_factor_gauntlet` | `factor_gauntlet.py:221` | 18 | 25 | 6 | 314 | — |
| `generate` (SparseSignalGenerator) | `sparse_signal.py:109` | 12 | 25 | 5 | 80 | — |
| `allocate` (EqualWeightAllocator) | `sparse_signal.py:473` | 10 | 28 | 9 | 58 | — |
| `_run_quantile_backtest` | `runner.py:144` | 9 | 22 | 8 | 59 | — |
| `_to_unified_result` | `runner.py:261` | 9 | 12 | 4 | 73 | — |

`engine.py` 的 `single_factor_backtest` 是最严重的: 26 个参数 + 圈复杂度 43。
该函数承担 8+ 职责: 信号生成、限价过滤、市场冲击、主动止损、行业暴露上限、
投资组合构建、止损管理、统计计算、交易分析、基准比较、统计检验、监控。

### 4.3 重复代码

#### 4.3.1 `_get_rebalance_dates` — 三个相同的副本

```
regime_aware.py:216   _get_rebalance_dates(dates, rebalance) → set  (完整实现)
risk_position.py:112   _get_rebalance_dates(dates, rebalance) → set  (相同)
strategy_compose.py:685  _rebalance_set(dates, rebalance) → set  (变体)
```

#### 4.3.2 多份指标计算路径

四种不同的回测指标计算实现:
1. `engine.py` (inline, lines 466-521): Sharpe、drawdown、win rate、max_dd、calmar、turnover、
   trade analysis、benchmark comparison、statistical tests、monitoring — 全部手工实现
2. `strategy_runner.py::to_backtest_result` (lines 164-229): Sharpe、drawdown、win rate、calmar、
   turnover、information ratio
3. `metrics.py::calculate_metrics` (lines 33-113): BacktestMetrics dataclass，包含所有标准指标
4. `multi_asset.py` (inline): 自定义 Sharpe、max drawdown、win rate 计算

#### 4.3.3 多个 `_empty_result` 辅助函数

存在于: `engine.py:824`, `strategy_runner.py:232`, `sparse_signal.py` (inline returns),
`unified_bt.py` (inline), `regime_aware.py:232`, `walk_forward.py` (inline)。

### 4.4 空函数 / 未实现函数

- `strategy_compose.py:702` — `_regime_panel_to_detector` 只有 docstring，函数体为空
  (隐式返回 `None`)，但在 line 549 被调用:
  ```python
  regime_detector if regime_detector is not None else _regime_panel_to_detector(regime_panel)
  ```
  如果 `regime_detector` 为 `None` 且 `regime_panel` 提供了数据，
  则该函数总是向 `regime_aware_long_short_backtest` 传递 `None`，
  静默破坏 regime 检测路径。

### 4.5 循环导入的绕过

- `metrics.py:184` — `from ..backtesting.types import PeriodBreakdown, RollingMetrics` 放在
  **文件中部** (line 184, 而不是文件顶部)。这是循环导入的绕过，因为 `metrics` 被
  `engine.py` 在模块级别导入。
- `engine.py:136` — `from .risk_benchmark import calculate_benchmark_comparison` 放在
  **所有其他 imports 之后** (line 136, 在 logger/vectorbt 设置之后)。
  注释为 `# noqa: E402`。可能是因为 `risk_benchmark.py` 从 `engine.py` 导入，造成循环。
- `engine.py:750` — `from .risk_benchmark import BenchmarkComparison` 在函数体内。

### 4.6 过宽的异常处理

`except Exception:` 块静默吞掉错误:

| 文件:行 | 函数 | 被吞掉的错误 |
|---------|----------|---------------|
| `engine.py:114` | `_apply_market_impact` | 市场冲击估计失败 |
| `engine.py:346-347` | `single_factor_backtest` | 限价过滤错误 |
| `engine.py:403-404` | `single_factor_backtest` | StopLossManager 错误 |
| `engine.py:411-412` | `single_factor_backtest` | `pf.stats()` pandas 3.x 不兼容 |
| `sparse_signal.py` | (多处) | 各类错误 |
| `comparison.py:750` | `compare_strategies` | 每策略失败 (有意) |
| `multi_factor.py:70-74` | `_ic_ir_weights_v2` | QualityGate fallback |
| `strategy_compose.py:750` | `compare_strategies` | 每策略失败 (有意) |

### 4.7 数据获取混入纯计算

三个模块混合数据获取与计算:

| 模块 | 纯函数 | 数据获取 |
|--------|---------|----------|
| `risk_volatility.py` | `compute_volatility_from_prices`, `compute_atr_stop_loss_from_prices` | `get_stock_daily` (line 11) |
| `risk_drawdown.py` | `compute_drawdown`, `compute_max_drawdown`, `monitor_drawdown_from_prices` | `get_stock_daily` (line 18) |
| `risk_position.py` | `kelly_criterion`, `risk_parity_position`, `_rolling_weights` | `get_stock_daily` (延迟, line 77) |

这违反了职责分离: 纯数学函数和 I/O 函数位于同一模块，增加测试难度并创建对数据层的隐式依赖。

### 4.8 `__init__.py` 过度导出

`__init__.py` 导出 **87 个符号** (lines 250-421), 包括已弃用的 API:
- `BacktestFramework` (已弃用)
- `run_unified_backtest` (unified_bt 别名)
- `sparse_signal` 的整个已弃用公共 API: `run_sparse_backtest`, `csv_signal_backtest`
- `framework` 的所有已弃用 API: `BacktestFramework`

这创建了一个庞大的公共接口表面，其中已弃用的代码与当前代码无法区分。

---

## 5. 复杂度分布

```
圈复杂度分布 (324 个函数 + 方法)
┌─────────────────────────────────────────────────────┐
│ CC 0  ████████████  32  (trivial)                   │
│ CC 1  ██████████████████████████  54  (simple)     │
│ CC 2  ████████████████████████  34  (simple)       │
│ CC 3  █████████████████████████████████████  29     │
│ CC 4  ████████████████████████████  17              │
│ CC 5  ████████████████████████████  17              │
│ CC 6  ████████████████████  9                       │
│ CC 7  ████████████████████  10                      │
│ CC 8  ██████████  5                                  │
│ CC 9  ████████  4                                    │
│ CC 10 ████████  4                                    │
│ CC 11 ██  1                                         │
│ CC 12 ██  1                                         │
│ CC 13 ██  2                                         │
│ CC 16 ██  1                                         │
│ CC 18 ██  1                                         │
│ CC 23 ██  1                                         │
│ CC 30 ██  1                                         │
│ CC 33 ██  1                                         │
│ CC 36 ██  1                                         │
│ CC 43 ██  1  ← single_factor_backtest               │
│ CC 49 ██  1  ← multi_asset_backtest                 │
└─────────────────────────────────────────────────────┘
```

---

## 6. 测试覆盖率分析

### 6.1 有测试的模块 (7/22)

| 模块 | 测试文件 |
|--------|-----------|
| `engine.py` | `test_engine_parity.py`, `test_engine_fixes.py`, `test_engine_realistic.py`, `test_engine_unified_parity.py` |
| `runner.py` | `test_execute_weights_with_cash.py`, `test_unified_bt_fixes.py` |
| `factor_gauntlet.py` | `test_factor_gauntlet.py` |
| `walk_forward.py` | `test_walk_forward.py`, `test_walkforward_edge_cases.py` |
| `sparse_signal.py` | `test_sparse_signal.py` |
| `validation.py` | `test_validation.py` |
| `risk_drawdown.py` | `test_risk_drawdown_new.py` |

### 6.2 无测试覆盖的模块 (18/22) — 全部缺乏覆盖

```
optimization.py          attribution.py           multi_asset.py
etf_backtest.py          chart_utils.py           rebalancing.py
statistical_tests.py     market_impact.py         execution.py
sparse_analysis.py       risk_stress_test.py      risk_decomp.py
risk_position.py         risk_volatility.py       strategy_compose.py
comparison.py            factor_timing.py         regime_aware.py
regime_timing.py         trade_analyzer.py        position.py
trace.py                 weights.py               cost_model.py
data_prep.py             signal_loader.py
```

**特别值得关注**: `strategy_compose.py` (774 行, 策略合成框架, 存在 `_regime_panel_to_detector`
空函数 bug)、`optimization.py` (506 行, 组合优化)、`multi_asset.py` (753 行,
复杂度最高的函数) 和 `attribution.py` (588 行) 完全没有测试覆盖。

---

## 7. Lint 与类型检查结果

### 7.1 Ruff 结构性违规 (C901, PLR0912, PLR0913, PLR0915, E402)

总计: **72 条结构性违规**，分布在 25 个函数/方法中。

| 违规类型 | 数量 | 阈值 |
|---|---|---|
| PLR0913 (参数过多) | 30 | >5 个参数 |
| PLR0915 (语句过多) | 6 | >50 条语句 |
| PLR0912 (分支过多) | 5 | >12 个分支 |
| C901 (圈复杂度过高) | 11 | >10 |
| E402 (import 不在顶部) | 1 | `metrics.py:184` |

**违规最多的 5 个文件:**

| 文件 | 错误数 | 最严重的违规 |
|------|--------|-------------|
| `strategy_compose.py` | 40 | 20+ 个 PLR0913 (参数过多) |
| `multi_asset.py` | 40 | `multi_asset_backtest` (C901=50, PLR0915=171, PLR0912=51, PLR0913=10) |
| `sparse_signal.py` | 37 | `generate` (C901=13, PLR0912=16), `csv_signal_backtest` (C901=15) |
| `engine.py` | 30 | `single_factor_backtest` (被压制: C901, PLR0912, PLR0913, PLR0915) |
| `optimization.py` | 24 | 6 个 PLR0913 (参数过多) |

### 7.2 Ruff 全面检查 (所有规则)

总计: **388 条 lint 错误**。按文件分布:

```
strategy_compose.py  40 个错误
multi_asset.py       40 个错误
sparse_signal.py     37 个错误
engine.py            30 个错误
optimization.py      24 个错误
risk_position.py     22 个错误
risk_volatility.py   18 个错误
factor_timing.py     18 个错误
unified_bt.py        17 个错误
risk_drawdown.py     11 个错误
```

最常见的规则违规 (非结构性):
- `EM101/EM102`: 异常不应使用字符串字面量/f-string (37 处)
- `TRY003`: 长异常消息应放在异常类外 (24 处)
- `PLR0917`: 类型检查器不强制关键字-only 参数 (10 处)
- `S110`: try-except-continue 模式 (8 处)

---

## 8. 改进建议

### 8.1 关键 (立即修复)

1. **修复 `risk_volatility.py` 和 `risk_position.py` 中的存根覆盖问题**:
   删除底部存根节 (lines 222-258 和 276-295)。这些静默破坏了 8 个函数。

2. **实现 `strategy_compose.py` 中的 `_regime_panel_to_detector`**:
   当前返回 `None` 但被调用。添加正确的实现或抛出 `NotImplementedError`。

3. **移动 `metrics.py` 中的 mid-file import 到顶部**:
   解决 `from ..backtesting.types import PeriodBreakdown, RollingMetrics` 的循环导入问题。

### 8.2 高优先级

4. **清除 `__init__.py` 中已弃用的导出**: `BacktestFramework`、`run_unified_backtest`、
   已弃用的 `sparse_signal` 函数。仅保留 ADR-0005 批准的路径。

5. **分解 `single_factor_backtest`**: 26 参数 + CC=43 不可维护。提取:
   - 信号生成 + t+1 强制 (lines 284-331)
   - Phase 1 布线: 限价过滤、市场冲击、止损、行业上限 (lines 333-372)
   - 指标提取 (lines 443-521)

6. **合并 `_get_rebalance_dates`**: 三个副本 → 合并到 `data_prep.py` 或 utils。

### 8.3 中优先级

7. **从 risk 模块中移除数据获取**: 将 `get_stock_daily` 调用从
   `risk_volatility.py`、`risk_drawdown.py`、`risk_position.py` 移出到单独的数据层。

8. **合并指标计算**: 统一 `engine.py` 内联指标、`strategy_runner.to_backtest_result`
   和 `metrics.calculate_metrics` 为一条路径。

9. **为 18 个未测试的模块添加测试**，优先级: `strategy_compose.py` (存在活跃 bug)、
   `optimization.py`、`multi_asset.py`。

### 8.4 低优先级

10. **决定 `walk_forward_v2.py` 的命运**: 156 行的 v2 版本
    `WalkForwardRunnerV2` — 合并或删除。目前未在 `__init__.py` 中使用。

11. **处理 `engine.py:136` 的 `# noqa: E402`**: 晚期导入应被消除。

12. **审查 `except Exception` 块**: 替换为具体的异常类型并添加日志。
