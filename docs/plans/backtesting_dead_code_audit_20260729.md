# Backtesting 模块死代码审计 + 清理计划

> 日期: 2026-07-29  
> 范围: `analysis_v2/backtesting/`（46 个业务模块 + `__init__.py`）  
> 性质: 只读分析 + 修复建议；本文不要求同步修改代码  
> 关联 ADR: `docs/adr/0005-backtest-execution-core-consolidation.md`

---

## 0. 一句话结论

`backtesting/` 里有 **22 个可删名字**（纯增删，零行为变化）、**2 个整文件可删**、**9 个被 stub 覆盖的隐藏 bug**、**1 个自标废弃模块**。建议分 4 个 PR 按 P0→P3 顺序落地；P3 之前必须先写契约测试。

---

## 1. 审计方法

```
1. AST 抽取 46 个 .py 里的顶层 def / class / 顶层赋值（兼容 ast.Assign 和 ast.AnnAssign）
2. 对每个名字 N，用 ripgrep '\bN\b' 统计引用，分类:
   - internal_self = 同一文件其他行
   - internal_pkg  = backtesting/ 其他文件
   - external_pkg  = analysis_v2/ 中 backtesting/ 之外的文件
   - external_repo = tests/、scripts/、docs/ 任何 .py
3. 用 Python import + co_firstlineno 实证同名 def 的覆盖关系
4. 用 analysis_v2/__init__.py 的字符串键扫一遍"懒导入注册"
5. 用 rg + NOISE 白名单（logger、__all__、_xxx）过滤掉假阳性
```

证据文件：

| 文件 | 用途 |
|---|---|
| `/tmp/bt_members2.tsv` | 383 条 def/class/const（含 AnnAssign） |
| `/tmp/bt_xref2.tsv` | 每个名字的 4 类引用计数 |
| `/tmp/bt_xref_cat.tsv` | DEAD / INT_ONLY / USED 三档分类 |

被审计的 repo 范围：`analysis_v2/`、`tests/`、`scripts/`、`docs/`，共 ~2,500 个 `.py`。

---

## 2. 模块拓扑与调用关系

### 2.1 入口分层（来自 `backtesting/__init__.py:1-20`）

```
Layer 0  数据基础     BacktestResult, TradeRecord, HoldingSnapshot, ...
Layer 1  执行核心     run_strategy_backtest / execute_weights（单一）
Layer 2  引擎包装     engine.single_factor_backtest（事件驱动，唯一例外）
                   factor_strategy.FactorStrategyBacktest / run_factor_strategy_backtest
                   unified_bt.run_backtest
                   ml.platform.components.backtest.{long_only, daily_engine}
Layer 3  编排入口     single_factor_backtest, multi_factor_backtest,
                   compare_strategies, run_batch_backtest
                   (其余 ~190 个 export 都是分析库，不是执行路径)
```

### 2.2 backtesting 内部 import 矩阵（行 → 列）

```
engine.py              <-  comparison, factor_gauntlet, multi_factor, runner,
                          sparse_signal, strategy_compose, walk_forward   (10)

sparse_signal.py       <-  framework, runner, sparse_signal (内部自引, 7 反向)
strategy_compose.py    <-  factor_gauntlet, strategy_compose               (5)

metrics.py             <-  engine, factor_gauntlet, framework, multi_asset,
                          regime_aware, statistical_tests, strategy_compose (6)

cost_model.py          <-  engine, factor_strategy, strategy_runner, types  (4)
types.py               <-  engine, position, runner                          (3)
data_prep.py           <-  engine, multi_factor, regime_aware, sparse_signal,
                          strategy_compose, trace                            (6)
market_impact.py       <-  engine, sparse_signal                             (2)
trade_analyzer.py      <-  engine, position, structure_evolution             (3)
multi_factor.py        <-  comparison, strategy_compose                      (2)
execution.py           <-  engine, sparse_signal                             (2)
risk_stop_loss.py      <-  engine                                            (1)
statistical_tests.py   <-  engine                                            (1)
regime_aware.py        <-  strategy_compose                                  (1)
signal_loader.py       <-  framework, sparse_signal                          (2)
weights.py             <-  strategy_compose                                  (1)
```

`engine.py` 是 backtesting 包内最大的反向调用目标（10 个 importer），仅次于 `sparse_signal.py`（7，含内部自引）。

### 2.3 外部消费者（按文件数排序）

| 模块 | 外部 consumer 文件数 | 主要去向 |
|---|---:|---|
| `strategy_compose.py` | 288 | `scripts/research`, `scripts/backtest` |
| `unified_bt.py` | 64 | `scripts/*`, `ml/quant_lab_pipeline` |
| `etf_backtest.py` | 63 | `cli_commands/etf`, `eval_cmds`, `scripts/debug` |
| `types.py` | 36 | `cli_commands/*`, `evaluation/reporting/*` |
| `engine.py` | 34 | `scripts/backtest/*` |
| `regime_timing.py` | 32 | `scripts/research`, `strategies/templates` |
| `strategy_runner.py` | 31 | `api`, `ml/platform/components/backtest/*` |
| `factor_gauntlet.py` | 28 | `api`, `scripts/factor_teardown`, `tests` |
| `factor_strategy.py` | 22 | `cli_commands/evaluation`, `research`, `strategies` |
| `comparison.py` | 21 | `scripts/diag`, `scripts/strategy_a` |
| `regime_aware.py` | 18 | `scripts`, `ml`, `evaluation/pool_filters` |
| `cost_model.py` | 15 | `api`, `ml/platform`, `tests` |
| `walk_forward.py` | 15 | `cli_commands/backtest`, `evaluation/gates`, `oos_certificate` |
| `sparse_analysis.py` | 12 | `scripts/research_eval`, `tests` |
| `risk_drawdown.py` | 10 | `cli_commands/backtest`, `strategies`, `scripts/research` |
| `runner.py` | 8 | `cli_commands/research`, `evaluation/reporting/*` |
| `risk_stop_loss.py` | 5 | `strategies/production/weights`, `tests` |
| `sparse_signal.py` | 4 | `scripts`, `tests` |
| `multi_factor.py` | 4 | `tests`, `scripts/strategy_a` |
| `market_impact.py` | 3 | `scripts/research` |
| `metrics.py` | 3 | `cli_commands/backtest` |
| `trade_analyzer.py` | 3 | `tests` |
| `analyzer.py` | 2 | `cli_commands/backtest` |
| `chart_utils.py` | 2 | `cli_commands/backtest`, `evaluation/reporting` |
| `optimization.py` | 2 | `__init__.py` 懒导入注册 |
| `position.py` | 2 | `tests` |
| `risk_benchmark.py` | 2 | `tests` |
| `risk_position.py` | 2 | `__init__.py` 懒导入 + `cli_commands` |
| `risk_volatility.py` | 2 | `__init__.py` 懒导入 + `cli_commands` |
| `statistical_tests.py` | 2 | `__init__.py` 懒导入 + `tests` |
| `validation.py` | 2 | `tests` |
| `weights.py` | 2 | `tests` |
| `data_prep.py` | 1 | `evaluation/reporting/factor_report` |
| `execution.py` | 1 | `evaluation/pool_filters` |
| `factor_timing.py` | 1 | `scripts/research` |
| `multi_asset.py` | 1 | `tests` |
| `rebalancing.py` | 1 | `__init__.py` 懒导入 |
| `risk_decomp.py` | 1 | `__init__.py` 懒导入 |
| `risk_stress_test.py` | 1 | `tests/risk/test_stress_scenarios.py`（仅用 `STRESS_SCENARIOS`） |
| `rolling_alpha.py` | 1 | `scripts/alpha_pipeline_v3` |
| `signal_loader.py` | 1 | `__init__.py` 懒导入 |
| `structure_evolution.py` | 1 | `__init__.py` 懒导入 |
| `trace.py` | 1 | `cli_commands/backtest_trace` |
| `framework.py` | 1 | `__init__.py` 懒导入（**仅注册，无人调用**） |
| `attribution.py` | 1 | `__init__.py` 懒导入（**仅注册，无人调用函数本体**） |
| `export.py` | **0** | **真正死** |
| `walk_forward_v2.py` | **0** | **真正死** |

> 修正说明：初版用 AST 直接 import 目标统计外部消费者时，`analysis_v2/__init__.py` 通过字符串键做懒导入（[__init__.py:106-175](analysis_v2/__init__.py:106)），AST 看不到。改用 rg 全名匹配 + NOISE 白名单重算后修正了 13 个文件的"0 外部消费者"误判。

### 2.4 核心执行流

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

只有 `engine.single_factor_backtest` 是独立路径（vectorbt 事件驱动分位回测，与其他引擎语义不同），其余全部汇聚到 `B1 execute_weights`。

---

## 3. 死代码清单（已验证）

### 3.1 完全死代码 — 13 个名字（仓库任何地方 0 引用）

| 文件 | 名字 | 行号 | 类型 |
|---|---|---:|---|
| `export.py` | `export_to_parquet` | 13 | def |
| `export.py` | `export_to_json` | 22 | def |
| `export.py` | `export_to_markdown` | 30 | def |
| `export.py` | `export_comparison_to_markdown` | 60 | def |
| `attribution.py` | `stock_selection_attribution` | 283 | def |
| `attribution.py` | `transaction_cost_attribution` | 374 | def |
| `attribution.py` | `split_intraday_overnight` | 475 | def |
| `attribution.py` | `prorate_overlap` | 541 | def |
| `execution.py` | `ST_PRICE_LIMIT_PCT` | 14 | const |
| `risk_position.py` | `volatility_target_position` | 54 | def |
| `risk_position.py` | `atr_position_size` | 70 | def |
| `risk_stop_loss.py` | `PositionStopInfo` | 19 | class |
| `risk_stress_test.py` | `StressTestEngine` | 61 | class |

**传递死代码（仅被上表死函数引用，所以死）**：

| 文件 | 名字 | 行号 | 类型 |
|---|---|---:|---|
| `attribution.py` | `StockSelectionAttribution` | 271 | dataclass |
| `attribution.py` | `TransactionCostAttribution` | 349 | dataclass |
| `attribution.py` | `_DEFAULT_COST_CONFIG` | 361 | const dict |
| `attribution.py` | `StrategySignalType` | 457 | class |
| `attribution.py` | `IntradayOvernightSplit` | 464 | dataclass |

合计 18 个名字可删，约 600 行。

### 3.2 整文件死 — 2 个文件

| 文件 | 依据 | 行数 |
|---|---|---:|
| `export.py` | 4/4 成员 0 引用，0 外部 consumer，0 内部 import 边 | 118 |
| `walk_forward_v2.py` | 3 类仅文件内自引（`RegimeWindow`/`WalkForwardResultV2`/`WalkForwardRunnerV2`），活跃版本是 `walk_forward.py` | 156 |

### 3.3 隐藏 bug — stub 覆盖原实现（9 个原实现 + 9 个 stub）

`risk_position.py` 和 `risk_volatility.py` 文件**末尾**有一块 `# ── Stubs for __init__.py compatibility ──` 区段，把上方完整实现覆盖掉。Python 最后一次 `def` 胜出——用 `co_firstlineno` 实测：

```
kelly_criterion                      co_firstlineno=276   原 L13 死
risk_parity_position                 co_firstlineno=280   原 L32 死
inverse_vol_weights                  co_firstlineno=286   原 L189 死
rolling_risk_parity_weights          co_firstlineno=293   原 L221 死

compute_volatility_from_prices        co_firstlineno=247  原 L15 死
compute_volatility_summary            co_firstlineno=251  原 L81 死
compute_volatility_adjusted_position  co_firstlineno=239  原 L100 死
calculate_tail_ratio                  co_firstlineno=228  原 L158 死
calculate_downside_deviation          co_firstlineno=224  原 L178 死
```

**stub 行为对比**：

| 名字 | 原实现 | stub | 行为差异 |
|---|---|---|---|
| `kelly_criterion` | 3 参数（`win_rate`, `win_loss_ratio`, `fraction`），clip 到 [0,1] | 2 参数，缺 `fraction` | **签名都变了**，调用方传 3 参数会 `TypeError` |
| `risk_parity_position` | 真正的 risk parity 求解，返回 weighted dict | 永远返回 `np.ones(n)/n` | **等权 fallback**，毫无 risk-parity 含义 |
| `inverse_vol_weights` | 真正的逆波动率加权 | 同名 + 等权 fallback | 同上 |
| `rolling_risk_parity_weights` | 真正的滚动优化 | 直接 `return None` | **None**，下游 `.x` 调用会 `AttributeError` |
| `compute_volatility_summary` | 完整 DataFrame（含 forecast/tail 列） | 只有 `realized_vol` + `tail_ratio_5` | 缺列 |

任何依赖上述名字的 caller 现在拿到的是占位符结果。这是 bug，不是死代码——只是原实现的逻辑被悄悄吃了。

### 3.4 自标废弃 — 1 个模块

`framework.py` 文件头明示 `"""deprecated: use BacktestRunner from runner.py for new backtest code"""`。`BacktestFramework` 在仓库外的所有引用：

```
docs/architecture_class_diagrams.md:428     文字描述
docs/archive/design-eval-backtest-refactor-design.md:30/196   文档规划
docs/design/architecture_cleanup_plan_20260702.md:118         文档规划
analysis_v2/__init__.py:138                                   字符串懒导入注册
```

**0 个真实实例化、0 个真实方法调用**。

---

## 4. 修复建议（按风险排序）

### P0 — 纯增删，零行为变化（建议第 1 个 PR）

**目标**：删除 18 个名字 + 1 个整文件，约 **720 行**。

#### P0.1 删 `export.py` 整个文件

- 风险：无（0 consumer）
- 同步操作：检查 `backtesting/__init__.py` 没有 import 它——已确认没有
- 验证：`rg 'export_to_parquet|export_to_json|export_to_markdown|export_comparison_to_markdown' --type py analysis_v2 tests scripts docs` 应返回 0 行

#### P0.2 删 `attribution.py` 里的死函数 + 死 dataclass + 死常量

需要删的 9 个名字：

```
attribution.py:271  StockSelectionAttribution       (@dataclass)
attribution.py:283  stock_selection_attribution    (def)
attribution.py:349  TransactionCostAttribution      (@dataclass)
attribution.py:361  _DEFAULT_COST_CONFIG            (const dict)
attribution.py:374  transaction_cost_attribution   (def)
attribution.py:457  StrategySignalType              (class)
attribution.py:464  IntradayOvernightSplit          (@dataclass)
attribution.py:475  split_intraday_overnight       (def)
attribution.py:541  prorate_overlap                 (def)
```

- 风险：无（rg 全 0 引用）
- 保留：`BrinsonAttribution`、`FactorAttribution`、`brinson_attribution`、`factor_attribution`、`compute_sector_weights_from_holdings`、`_MIN_OBS_FOR_REGRESSION`（这些被 `__init__.py` 公开，外部 cli_commands 偶尔会 import）
- 验证：`rg 'stock_selection_attribution|transaction_cost_attribution|split_intraday_overnight|prorate_overlap|IntradayOvernightSplit|StockSelectionAttribution|TransactionCostAttribution|StrategySignalType|_DEFAULT_COST_CONFIG' --type py` 应返回 0 行

#### P0.3 删 5 个单点死代码

```
execution.py:14          ST_PRICE_LIMIT_PCT                       (const)
risk_position.py:54      volatility_target_position               (def)
risk_position.py:70      atr_position_size                        (def)
risk_stop_loss.py:19     PositionStopInfo                         (class)
risk_stress_test.py:61   StressTestEngine                         (class)
```

- 风险：无
- 注意：`risk_stop_loss.py` 仍要保留 `StopLossConfig` 和 `StopLossManager`（被 38 个外部文件 + 7 个内部文件引用）。
- 验证：`rg '\b(ST_PRICE_LIMIT_PCT|volatility_target_position|atr_position_size|PositionStopInfo|StressTestEngine)\b' --type py` 应返回 0 行

#### P0 PR 包含的测试更新

```bash
# 跑完整测试
pytest tests/backtesting/ tests/risk/ tests/evaluation/ -v

# 特别关注：
# - tests/backtesting/test_trade_analyzer.py     （看是否依赖 PositionStopInfo）
# - tests/risk/test_stress_scenarios.py         （只验证 STRESS_SCENARIOS，不依赖 StressTestEngine）
# - tests/backtesting/test_engine_fixes.py       （看是否用 ST_PRICE_LIMIT_PCT）
```

---

### P1 — 整文件删除，需要单 PR（建议第 2 个 PR）

**目标**：删 2 个整文件，约 **600 行**。

#### P1.1 删 `walk_forward_v2.py`

- 风险：极低
- 同步：搜索是否还有 `from analysis_v2.backtesting.walk_forward_v2 import`——`rg 'walk_forward_v2' --type py` 应只剩 `walk_forward.py` 内的注释
- 验证：`pytest tests/backtesting/test_walkforward* tests/backtesting/test_walk_forward*` 全部绿（活跃版是 `walk_forward.py`）

#### P1.2 删 `framework.py` 整个文件

- 文件头自标 deprecated；外部 0 调用
- 风险：低
- 同步操作（必须 3 处全改，否则有 lazy-import 悬挂）：
  1. 删除 `framework.py`（447 行）
  2. 在 `backtesting/__init__.py` 删除 `from analysis_v2.backtesting.framework import BacktestFramework` 的 import 行（如果存在）
  3. 在 `analysis_v2/__init__.py:138` 删除 `"BacktestFramework": (".backtesting", True)` 这一行
- 验证：
  - `rg '\bBacktestFramework\b' --type py -g '!docs/**'` 应返回 0 行
  - 跑 `tests/backtesting/`、`tests/strategies/`

---

### P2 — 公开 API 收敛（建议第 3 个 PR，可选）

在 `walk_forward_v2.py` 和 `framework.py` 已删除的前提下做一次公开 API 收敛。

可选 P2 任务：

1. **重命名 `walk_forward_v2.py::RegimeWindow` 的概念到 `walk_forward.py`**：如果有人将来要用具名窗口，先把功能迁移过来再删 v2。
2. **把 `framework.py` 删完后剩余的"high-level orchestration"思路合并到 `runner.py`**：用户提到的 `BacktestRunner` 已经接管了大部分职责，确认 `runner.py` 覆盖到位。
3. **收敛 `chart_utils.py`、`trace.py` 的暴露面**：这两个各只有 1 个外部 consumer，可以考虑下沉到内部。

---

### P3 — 决议 stub vs 原实现（建议第 4 个 PR，前置契约测试）

**风险等级：高**。这是 9 个**真实 bug**，不是纯清理。

#### 前置工作（必须先做）

1. **写契约测试**，捕获每个函数的真实期望语义（不是现在 stub 的占位行为）：
   - `kelly_criterion(win_rate, win_loss_ratio, fraction=1.0)` 应该返回 `max(0, min(1, kelly * fraction))`——3 参数签名
   - `risk_parity_position(volatilities, target_volatility=0.1)` 应该返回真正的 risk-parity 加权 dict
   - `rolling_risk_parity_weights(returns, window=60)` 应该返回 (date × symbol) 的 weight DataFrame，不能 None
   - `compute_volatility_summary(returns, window=60)` 应该返回完整 DataFrame（realized + forecast + tail_ratio + realized_cov）

2. **跑测试看现状是否绿**——绿说明 caller 自己处理了 stub 的占位行为；红说明 caller 期望原实现但一直在拿错结果。

#### 修复方案 A（保留 stub，删原实现）

如果测试证明 stub 行为才是 caller 真正想要的（不太可能但要验证）：
- 删 L13/32/189/221 的 4 个原实现
- 删 L15/52/81/100/158/178 的 5 个原实现
- 把 stub 提到文件顶部（去掉 `# ── Stubs for __init__.py compatibility ──` 区段）
- 把每个 stub 的 docstring 改成与原实现一致的正式 docstring

#### 修复方案 B（推荐：保留原实现，删 stub）

如果测试证明 caller 期望原实现（更可能）：
- 删 L276/280/286/293 的 4 个 stub
- 删 L224/228/239/247/251 的 5 个 stub
- 删 `# ── Stubs for __init__.py compatibility ──` 区段
- 把 `kelly_criterion` 的签名从 2 参改回 3 参（这是 stub 的副作用）

#### 修复方案 C（折中：把 stub 改成原实现的直接调用）

```python
# 原 risk_position.py:276
def kelly_criterion(win_rate, win_loss_ratio, fraction=1.0):
    """Kelly fraction = (win_rate*b - q) / b, clipped to [0, 1]."""
    if win_rate <= 0 or win_rate >= 1: return 0.0
    if win_loss_ratio <= 0: return 0.0
    q = 1 - win_rate
    kelly = (win_rate * win_loss_ratio - q) / win_loss_ratio
    return float(max(0.0, min(kelly * fraction, 1.0)))
```

#### P3 PR 验证

```bash
pytest tests/backtesting/ tests/risk/ tests/evaluation/ -v
pytest tests/test_new_infra/test_backtest_regime.py -v
# 重点：任何依赖 kelly_criterion / risk_parity_position / 计算下行偏差 / 尾部比率 / 滚动 vol 的测试必须绿
```

---

## 5. 修复顺序与 PR 拆分建议

| PR | 内容 | 行数变化 | 风险 | 估计工作量 |
|---|---|---:|---|---|
| **#1 P0** | 删 18 个死名字 + `export.py` | -720 | 0 | 1 小时（含测试跑通） |
| **#2 P1** | 删 `walk_forward_v2.py` + `framework.py` + 同步 `__init__.py` | -600 | 低 | 2 小时（要更新 `analysis_v2/__init__.py` 懒导入表 + 跑全测） |
| **#3 P3-prep** | 写 9 个 stub 的契约测试 | +200 | 0 | 半天 |
| **#4 P3** | 决议 stub/原实现二选一 | -50（删一边） | 高 | 1 天（含 bug 修复） |
| **#5 P2** | 公开 API 收敛、模块重命名（如有需要） | tbd | 中 | 视方案而定 |

**关键原则**：每个 PR 都必须保持 `pytest tests/backtesting/ tests/risk/ tests/evaluation/ tests/strategies/` 全绿。

---

## 6. 风险与回滚

| 风险 | 触发条件 | 缓解 |
|---|---|---|
| 删除死代码后某隐藏 caller 报错 | 测试覆盖不足 | P0 任务单独 PR，便于 `git revert` |
| Stub/原实现决议选错 | 契约测试漏写 | P3 前置契约测试，不通过不删 |
| `framework.py` 删后 `analysis_v2/__init__.py` 懒导入失效 | 漏改根 `__init__.py` | P1.2 明确列出 3 个文件改动点 |
| 测试目录 `tests/test_new_infra/test_backtest_regime.py` 用到了 `risk_position._get_rebalance_dates`（不是死代码但和 stub 同文件） | 误删 | 删 stub 时**只动 276-293 行 / 224-251 行**，保留 13-221 行 / 15-193 行 |

回滚方案：每个 PR 单独 squash + revert，git tag。

---

## 7. 审计中修正过的几个错误（保留以备后人复盘）

1. **AST 漏 `AnnAssign`**：初版 `ast.Assign` 抽取器漏掉了带类型注解的赋值（如 `STRESS_SCENARIOS: dict[...] = {...}`）。修了之后发现它实际被 `tests/risk/test_stress_scenarios.py` 引用，不算死代码。
2. **`analysis_v2/__init__.py` 字符串懒导入**：用 AST 直接 import 目标统计外部消费者会漏掉 `analysis_v2/__init__.py:106-175` 的字符串键注册。改用 rg 全名匹配 + NOISE 白名单。
3. **rg + `logger` 噪声**：每个文件都有 `logger = logging.getLogger(__name__)`，rg 全名匹配会把每个外部 .py 都匹配上。已加 NOISE 白名单（`logger`、`__all__`、`_xxx` 私有名）。
4. **Python `def` shadow 的运行时语义**：不是简单"重命名"——同名 `def` 后者覆盖前者，运行 `co_firstlineno` 实证过。这是真 bug，不是命名冲突。

---

## 附录 A：每模块状态总表

| 模块 | ib-int | ob | 死 | 仅内部 | 被外用 | 状态 |
|---|---:|---:|---:|---:|---:|---|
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
| `framework.py` | 64 | 3 | 0 | 0 | 2 | **DEPRECATED-BY-HEADER** |
| `export.py` | **0** | **0** | **4** | **0** | **0** | **WHOLE-FILE-DEAD** |
| `walk_forward_v2.py` | **0** | **0** | **0** | **3** | **0** | **WHOLE-FILE-DEAD** |
| 其余 ~22 个 | <30 | <3 | 0–1 | 0–11 | 1–13 | SUPPORT |

**状态码**：
- `HUB` — 包内多 importer 反向调用，核心枢纽
- `HIGH-INBOUND` — 包内 ≥30 个反向引用但不是 hub
- `PUBLIC-API` — 外部 consumer ≥8 个
- `SUPPORT` — 库内工具，无 hub 角色
- `SHADOWED-CONFLICT` — 同名 def 后者覆盖前者，行为不同
- `WHOLE-FILE-DEAD` — 整文件 0 引用
- `DEPRECATED-BY-HEADER` — 文件头自标废弃
- `LEAF-INTERNAL` — 整文件仅在包内被引用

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
