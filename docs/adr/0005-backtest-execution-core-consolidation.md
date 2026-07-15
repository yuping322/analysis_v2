# ADR-0005: 回测执行核心收敛（消灭平行引擎的成本/turnover 分歧）

> **状态**: 已实施（Phase 0-4 完成，Phase 3.5 部分完成，见文末"已知缺口"） | **类别**: ADR | **更新**: 2026-07-14

**决策者**: @fengzhi

---

## 背景

ADR-0004 统一了成本模型的**默认值**（`DEFAULT_COSTS`）并把 `run_factor_strategy_backtest`
接到 `run_strategy_backtest` 上，但复查发现"同一笔交易、不同引擎算出不同成本"的问题并未
消灭——ADR-0004 统一的是默认值，不是公式/turnover 口径：

1. `ml/platform/components/backtest/long_only.py::run_bt`、
   `ml/platform/components/backtest/daily_engine.py::run_daily_backtest`、
   `backtesting/unified_bt.py::run_backtest` 三处都各自重新实现了
   "shift → gross return → turnover → 扣费 → equity/指标" 这套数学，
   而不是委托给 `run_strategy_backtest`。
2. 实测证实：`unified_bt.run_backtest` 在算 turnover 时除以 2
   （`w.diff().abs().sum(axis=1) / 2`），而 `run_strategy_backtest`/`long_only.run_bt`
   不除 2；对**完全相同的一组调仓决策**，`unified_bt` 算出的 turnover 只有
   `run_strategy_backtest` 的一半，导致 commission+slippage 成本也只有一半
   （`tests/backtesting/test_engine_parity.py` 的 Phase 0 快照量化验证：比例精确为
   2.0x）。`daily_engine.py::_compute_turnover` 同样除以 2，且是一个 O(n²) 的逐日
   Python 循环。
3. `unified_bt.run_backtest` 的 Sharpe 用 `annual_return / annualized_vol`
   （类似 Calmar 的年化收益/年化波动比），`run_strategy_backtest` 用标准的
   `daily_return.mean() / daily_return.std() * sqrt(252)`——两套公式在数学上不等价，
   同一策略换一个引擎跑出不同 Sharpe。
4. `backtesting/strategies.py` 是一个全空的 stub 模块（未被任何代码 import），
   与"`backtesting/` 不含策略定义"的规则自相矛盾。
5. `ml/platform/components/backtest/long_only.py::run_bt` 的 `cost_bp` 参数
   docstring 写"0.8 = 8bp"，但代码（以及被 vendored 的
   `scripts/strategy_a/backtest_unified.py` / `scripts/strategy_b/backtest_b.py`
   原始实现）按字面 bp 处理，即 0.8 = 0.8bp——docstring 是错的，不是代码是错的。

## 决策

### 1. `apply_costs` 成为唯一的扣费公式

新增 `cost_model.py::apply_costs(gross_returns, turnover, costs) -> (net_returns, cost)`：

```python
cost = turnover * (costs.commission + costs.slippage) + costs.stamp_tax * turnover.clip(lower=0.0) / 2.0
```

`turnover` 统一约定为**不除 2** 的口径（`sum(|w_t - w_{t-1}|)`，与 `run_strategy_backtest`
历史行为一致）——`unified_bt`/`daily_engine` 除以 2 的旧口径被废弃。

新增 `TradingCosts.from_bps(side_bps)` 分类方法，供仍然只接受一个 bps 标量的旧调用点
（`long_only.run_bt` 的 `cost_bp` 参数）转换用，语义不变（`from_bps` 把整个假设折进
`commission`，`slippage=0, stamp_tax=0`）。

### 2. `execute_weights` 成为唯一的执行原语

`strategy_runner.py` 新增：

```python
def execute_weights(
    weights: pd.DataFrame,      # date × symbol 决策权重
    returns: pd.DataFrame,      # date × symbol 同日收益（如 close.pct_change()）
    *,
    costs: TradingCosts = DEFAULT_COSTS,
    execution_lag: int = 1,     # 决策延迟几根bar才能成交；1 == 原 enforce_t_plus_1=True
) -> ExecutionResult:            # gross_returns, net_returns, cost, turnover, executed_weights
```

`run_strategy_backtest` 本身重构为薄壳：`close → pct_change` 之后调用 `execute_weights`，
再走 `to_backtest_result`——这一步是纯重构，Phase 0 黄金快照验证逐位不变
（`tests/backtesting/test_engine_parity.py::test_run_strategy_backtest_snapshot`）。

### 3. 三个平行引擎改为委托，而非重写

| 引擎 | 保留的本地逻辑（建仓层，合法差异化） | 委托给 execute_weights 的部分 | 数值是否变化 |
|---|---|---|---|
| `ml/.../long_only.py::run_bt` | top-k 等权选股 + 调仓频率 mask | gross/turnover/cost/equity/指标 | **不变**（该引擎权重 shift 顺序与 `run_strategy_backtest` 恰好一致，turnover 口径本来就不除 2；迁移后与 Phase 0 快照逐位相同） |
| `ml/.../daily_engine.py::run_daily_backtest` | 无（纯格式适配：长表 pivot 成宽表） | 全部 | **刻意变化**：turnover 不再除 2（约为旧值 2 倍）；T+N 延迟从"按交易日历查找执行日"改为整数行 shift，边界处 gross return 有约 3% 的微小差异（无精确测试断言这个边界行为，可接受） |
| `backtesting/unified_bt.py::run_backtest`（topk 模式） | top-k/quantile/signal 建仓、止损止盈/broad filter 覆盖层、可选市场冲击成本 | gross/turnover/cost/Sharpe 等指标数学 | **刻意变化**：与 `run_strategy_backtest` 的 2x 成本缺口消失（同一笔交易两边成本现在完全相等）；Sharpe 公式从 `ann/vol` 换成标准 `mean/std*sqrt(252)` |

`daily_engine.py` 的旧 `_compute_turnover`（O(n²) 逐日循环）与本地 gross-return
merge 逻辑一并删除。`unified_bt.py` 的本地 `_metrics()` 帮助函数（未被其他地方使用）
一并删除。

`ml/.../transaction_cost.py::apply_transaction_cost` 虽然不再被 `daily_engine.py`
内部调用，但仍是 `ml/platform/components/backtest/__init__.py` 和
`ml/platform/components/__init__.py` re-export 的公开 API，且被
`tests/test_verify_all_bugs.py` 的遗留符号存在性测试覆盖——本次**未删除**，
留作独立清理。

### 4. 死代码清理

`backtesting/strategies.py`（全空 stub，零 import 者）直接删除。
`backtesting/__init__.py` 内重复的 `from .types import (...)` 语句合并成一条
（原第二处多出 `HoldingEntry`/`HoldingSnapshot`/`QuantileSignalGenerator`/`TradeRecord`
四个符号，合并时取并集，无导出丢失）。

### 5. 架构护栏

`tests/test_architecture.py` 新增
`test_ml_backtest_components_delegate_execution_core`：断言
`ml/platform/components/backtest/{daily_engine,long_only}.py` 必须
`from analysis_v2.backtesting.{strategy_runner,cost_model} import ...`，
防止未来又长出第四个平行引擎。

`tests/backtesting/test_engine_parity.py` 新增 Phase 0 黄金快照——固定种子的合成
数据上，冻结每个引擎迁移前/后的具体数值（而非只断言"不报错"），每次迁移的数值变化
都必须显式更新快照并在 commit message 里写清楚"变了什么、为什么"。

## 已知缺口（本次未处理，留作后续）

### `engine.py::single_factor_backtest` 未退役

这是一个 vectorbt 驱动的**事件驱动**分位数回测引擎（rank 越过阈值触发 entry/exit，
不是固定 `hold_days` 周期调仓），语义上与 `run_strategy_backtest`/`unified_bt` 的
"周期性重新算权重矩阵"模型不同，**不是**第二条可以机械替换的执行路径：

- `BacktestRunner`（`runner.py`，`engine="vectorbt"` 模式）本身就包装了这个函数——
  它不是这个函数的替代品，反而依赖它。
- `ml/platform/evaluators/backtest_runner.py::run_backtest` 用它做 A+ 因子的
  `n_quantiles` 多分档回测；`unified_bt.run_backtest(mode="quantile")` 虽然也支持
  分位数选股，但是固定周期调仓（`hold_days`），不是"rank 跌出分位就平仓"的事件驱动——
  机械替换会悄悄改变换手/持仓时间语义，可能影响真实因子研究的排名结论。
- CLI (`cli_commands/backtest.py`/`research.py`) 的调用点依赖 `single_factor_backtest`
  独有的 vectorbt bootstrap 显著性检验、行业限仓等特性，同样没有现成的等价替代。

处理方式：把模块顶部误导性的 `# deprecated: use BacktestRunner from runner.py`
注释改成准确说明其定位；`__all__`/CLI 调用点保持不变。真正退役需要先决定
"要不要给共享核心加事件驱动持仓语义"或者"接受语义变化并让研究侧签字确认"——
这是一次需要产品/研究判断的独立工作，不适合作为本次基础设施收敛顺带做掉。

### `backtesting/__init__.py` 门面未收窄导出

原计划将 ~170 个导出收窄到 ~20 个主路径符号，其余改为 `__getattr__` 惰性转发。
复查后发现这个门面被仓库内大量调用点直接 `from analysis_v2.backtesting import X`
（分析/风控/归因等独立工具函数，非执行核心），且没有测试覆盖"每个符号是否仍可
访问"——贸然收窄导出面在没有全量调用点清单的情况下风险/收益比不划算。改为更保守的
处理：模块 docstring 顶部新增"主执行路径"说明（`run_strategy_backtest` +
`execute_weights` 起步，其余是独立分析工具库），不删除/隐藏任何现有导出。

## 验证

- `tests/backtesting/test_engine_parity.py`：5 个黄金快照测试（4 引擎 + 1 个
  "两引擎成本一致"回归门槛），迁移前/后分别验证。
- `tests/test_architecture.py::test_ml_backtest_components_delegate_execution_core`：
  从 `xfail(strict=True)`（Phase 0 建立时，daily_engine.py 尚未迁移）翻转为
  普通通过测试（Phase 3.3 完成后）。
- 全量 `tests/backtesting/`、`tests/ml/`、`tests/ml_platform/`、
  `tests/test_strategy_migration/` 套件在每个 Phase 之后重跑，确认新增失败数为 0
  （通过 `git stash` 与改动前状态对照排除环境自带的 pre-existing 失败，如
  `test_no_new_spearmanr_ic`、`test_capture_ratios_negative_correlation`、
  `test_p3_jk2bt_bridge.py` 的插件自动加载测试等，均与本次改动无关）。
