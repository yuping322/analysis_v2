# ADR-0004: 策略统一可比化（成本模型收敛 + 根目录 strategies/ 归并）

> **状态**: 已实施（Phase 1-5 完成，Phase 6 部分完成，见文末"已知缺口"） | **类别**: ADR | **更新**: 2026-07-13

**决策者**: @fengzhi

---

## 背景

ADR-0003 完成了 `analysis_v2/` 包内 `factors → backtesting → strategies → ml.platform`
的直线分层，三条硬性依赖规则在包内达标。但复查发现"所有策略在同一可比框架/数据/代码路径中"
这个更大的目标并未达成，存在以下缺口：

1. 仓库根目录（不在 `analysis_v2/` 包内）存在 `strategies/`：自带 `vectorized_backtest()`
   引擎、自带 `StrategyRecipe` 注册表、s1-s5 五个策略——与 `analysis_v2/strategies/` 完全
   平行、互不注册，游离于官方框架之外。
2. `analysis_v2/backtesting/` 内 `engine.py`、`factor_strategy.py`、`types.py`、
   `unified_bt.py` 四处各自硬编码手续费/滑点/印花税默认值，互不一致
   （slippage 分别是 0.001 / 0.0005 / 0.0003；`unified_bt` 的 `cost_bp=0.8` 更是数量级偏低）。
3. `analysis_v2/strategies/legacy/strat_01_etf_premium.py` 自带 `run()` 回测循环，
   手续费/年化 Sharpe 自行计算，不走统一引擎。
4. `analysis_v2/ml/platform/components/strategy/legacy_strategies.py` 手工维护一份
   与 `analysis_v2/strategies/legacy/__init__.py` 内容重复的 `LEGACY_STRATEGIES`
   （两份真相来源，存在漂移风险）。

## 决策

### 1. 单一成本模型 `TradingCosts`

新增 `analysis_v2/backtesting/cost_model.py`：

```python
@dataclass(frozen=True)
class TradingCosts:
    commission: float = 0.0003       # 单边佣金 3bp
    slippage: float = 0.0005         # 单边滑点 5bp
    stamp_tax: float = 0.0005        # 卖出印花税 5bp（2023-08 起现行税率）
    stamp_tax_direction: str = "sell"
    risk_free_rate: float = 0.03
```

`engine.py::single_factor_backtest`、`factor_strategy.py::FactorStrategyConfig`、
`types.py::BacktestConfig`、`unified_bt.py::run_backtest` 的默认值全部改为引用
`DEFAULT_COSTS`，不再各自硬编码。`__init__.py` 导出 `DEFAULT_COSTS` / `TradingCosts`。

**行为变化说明**（已知、刻意）：
- `engine.py` 的 slippage 默认值 0.001 → 0.0005；
- `unified_bt.run_backtest` 的 `cost_bp` 默认值 0.8 → 8.0（对齐 `commission+slippage`
  换算成 bp；原 0.8bp 明显偏低，是一处历史 bug），`stamp_tax` 默认值 0.0 → 0.0005。
- 受影响的两个测试断言（`test_default_slippage_positive`、
  `test_stamp_tax_uses_shared_default`）已同步更新为引用 `DEFAULT_COSTS`，不再断言写死的旧值。

### 2. 官方策略回测入口 `run_strategy_backtest`

新增 `analysis_v2/backtesting/strategy_runner.py::run_strategy_backtest(weights, close, costs=DEFAULT_COSTS, ...)`：
接收 `Strategy.generate()` 产出的权重矩阵（date × symbol，行和 ≈ 1，可小于 1 表示留现金），
T+1 执行、按 `TradingCosts` 扣费，复用 `factor_strategy.to_backtest_result()`（原
`_to_backtest_result` 改为公开函数）计算 Sharpe/回撤/胜率等指标——与
`run_factor_strategy_backtest`（因子面板 + top-K 入口）共享同一套指标数学，
两个入口的策略业绩因此可比。

`factor_strategy.run_factor_strategy_backtest`（因子面板驱动）与
`run_strategy_backtest`（权重矩阵驱动）是两个合法的官方入口，服务不同调用场景，
不合并成一个函数；`comparison.py` 的 `compare_all`（静态权重组合对比）继续用前者，
自定义逻辑策略（regime 类）用后者。

### 3. 根目录 `strategies/` 归并进 `analysis_v2/strategies/regime/`

s1-s5 迁移为实现 `analysis_v2.strategies.protocol.Strategy` 的类：

| 原文件 | 新位置 | 说明 |
|---|---|---|
| `s1_regime_conditional.py` | `regime/s1_regime_conditional.py::RegimeConditionalStrategy` | regime 因子切换 + 现金控仓，逻辑原样保留 |
| `s2_dynamic_weights.py` | `regime/s2_dynamic_weights.py::DynamicWeightsStrategy` | 滚动 IR 动态因子权重（AlphaForge） |
| `s3_fscore_quality.py` | `regime/s3_fscore_quality.py::FscoreQualityStrategy` | F-Score/质量/价值等权合成 |
| `s4_low_vol_defensive.py` | `regime/s4_low_vol_defensive.py::LowVolDefensiveStrategy` | 低波防御 + regime 控仓 |
| `s5_single_factor_baseline.py` | `regime/single_factor_scan.py::run_single_factor_scan()` | **未注册为策略**——本质是"逐因子独立回测排名"的研究诊断工具，不产出单一权重矩阵；其候选因子已与 `SINGLE_FACTOR_STRATEGIES`/`NEW_FACTOR_STRATEGIES` 组重叠 |
| `data_loader.py` | `regime/common.py` | `compute_market_regime` 等；`zscore_cross_section` 改用 `factors/cross_section_ops.cross_zscore`；未使用的 `winsorize_cross_section` 未迁移（死代码） |
| `backtest.py::vectorized_backtest` | 退役 | 由 `run_strategy_backtest` 取代；`rebalance_days` 周期调仓 + 现金缩放逻辑保留在 `regime/common.py::build_topk_weights` |
| `registry.py::StrategyRecipe` | 退役 | 由 `analysis_v2.strategies.registry.StrategyMeta` + `ALL_STRATEGIES` 取代 |
| `run_all.py` / `reporting.py` | 退役 | 由 `cli_commands/strategy_commands.py` + `strategies/comparison.py` 覆盖 |

`REGIME_STRATEGIES` 注册进 `analysis_v2/strategies/registry.py::ALL_STRATEGIES`
（`group="regime"`），`weights={}`（这类策略是自定义逻辑而非静态权重组合，
`factors_needed` 显式列出依赖因子）。仓库根目录 `strategies/` 已整体删除。

### 4. legacy 收口

`strat_01_etf_premium.py::run()`（自算成本/Sharpe 的回测循环）已删除；
`generate_signals()`/`get_weights()` 接口保留，交给统一引擎驱动。

被同名包 `strategies/legacy/` shadow、永远不会被 import 的死文件
`analysis_v2/strategies/legacy.py`（模块）已删除。

### 5. ml 侧元数据单源化

`ml/platform/components/strategy/legacy_strategies.py` 改为
`from analysis_v2.strategies.legacy import LEGACY_STRATEGIES` 的薄 re-export
（`ml/platform/components/strategy/__init__.py` 其实早已通过 `strategy_registry.py`
拿到规范来源，这个独立文件是唯一还在手工维护副本的地方，且确认全仓无人直接 import 它）。

## 已知缺口（本次未处理，留作后续）

`ml/platform/components/strategy/production_strategies.py`（1142 行）**未**做同样的
单源化处理：它包含每策略专属的 `StopLossConfig`（`_STOP_LOSS_BY_NAME`），这份数据在
canonical `analysis_v2.strategies.production.PRODUCTION_STRATEGIES` 里不存在
(`stop_loss_config=None`)；且策略名单与 canonical 有 3+2 个不重合的差异
（`P14/P14a/P14b_IntGrowthV1*` 仅在 ml 侧，`E1_ETFBetaAlpha`/`P13_GrowthQualityLowVol`
仅在 canonical 侧）。`scripts/eval_production_strategies.py`、
`tests/strategies/test_strategy_meta_risk.py`、`tests/test_verify_all_bugs.py`
直接 import 这个模块的 `_STOP_LOSS_BY_NAME`/具体结构，贸然替换成简单 re-export
会丢失止损配置数据、破坏这些依赖方。正确做法是先把 `stop_loss_config` 字段合并进
canonical `StrategyMeta`、核对/合并策略名单差异，再切换——这是一次独立的、需要
逐策略核对的工作，不在本次"统一回测框架"范围内，风险/收益比不适合在这次改动里顺带做。

`scripts/` 目录（382 个文件，含 32 个 legacy/production/composite 对比脚本、94 个
硬编码路径脚本）未清理——本次已确认它们不依赖任何本次退役的 API
（`vectorized_backtest`/`StrategyRecipe`/`strat_01.run()`），无需改动；
但它们依旧游离于 `strategies/registry` 和 `data/` 路由之外，是单独的技术债，
不在本次范围。

## 验证

- 新增 `tests/test_architecture.py` 中的 ADR-0004 guardrail 测试：根目录无
  `strategies/`、三条硬性依赖规则、四个回测入口成本默认值一致、
  `run_strategy_backtest` 已导出、S1-S4 已注册且满足 `Strategy` 协议、
  ml 侧 legacy 元数据与 canonical 是同一对象。
- 因为本沙箱环境没有真实行情数据（`data_cache/` 不存在），Phase 0 的"基线对比"
  用现有 pytest 套件的通过/失败状态作为回归门槛（而非真实业绩数字）：重构前
  `tests/backtesting tests/strategies tests/test_strategy_migration*` 等套件为
  388 passed / 12 pre-existing failed（均为历史遗留的写死策略数量断言、
  `F1_ICWeighted` 权重和 bug 等，与本次改动无关）；重构后同等范围内新增
  4 个 regime 策略、通过数上升，未引入新的失败。
