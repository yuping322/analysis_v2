# ADR-0002: Rebalance Sample Mode for Long/Short Backtest

**Status**: Accepted
**Date**: 2026-07-08
**Decision Owner**: Quant Research

## Context

`regime_aware_long_short_backtest` 当前在 `rebalance="monthly"` 模式下只在月份切换日重算仓位，其余交易日沿用上一次的组合。这与因子评估中常用的"每日重算"模式（`FactorEval.long_short`）行为不同，导致：

1. 风控（止损、`regime gate`、`vol target`）只在月初生效，月内大跌无法触发
2. 同一因子组合在日频评估（IC/Sharpe）和月频回测（NAV 路径）下结果差异显著
3. 加成本时月频低估换手，日频高估换手 — 真实调仓介于二者之间

## Decision

为 `regime_aware_long_short_backtest` 引入 **`rebalance="sample"`** 模式：

- 在月初采样日强制重算（保留月频调仓的换手水平）
- 在 `regime` 切换或 `portfolio stop-loss` 触发时即时重算（保留风控灵敏度）
- 其他日期沿用上次仓位

**触发条件**（满足其一即重算）：

1. `date in month_starts` — 月初固定调仓
2. `regime_name != prev_regime_name` — `regime` 切换
3. `current_dd <= stop_dd_threshold` — `portfolio stop-loss` 触发

## Implementation Plan

### Phase 1 — `regime_aware.py` 修改

```python
def regime_aware_long_short_backtest(
    ...
    rebalance: str = "monthly",  # 新增: "sample" 模式
    stop_dd_threshold: float | None = None,  # 新增: -0.20 等触发即重算
    ...
):
```

### Phase 2 — `agent10_same_period.py` 接入

- `eval_strat_v3` 改用 `rebalance="sample"` + `stop_dd_threshold=-0.20`
- 保留 `rebalance="daily"` 作为基线对比

### Phase 3 — 验证

```bash
pytest tests/backtesting/test_regime_aware_sample_mode.py -v
```

## Consequences

- 同一因子组合在日频/月频回测下的 NAV 路径更接近
- 风控触发延迟从 ~20 个交易日降到 1 个交易日
- 月内换手率从 ~5% 升到 ~10%（成本估算更接近真实）
- `regime_aware_long_short_backtest` 不再是被 `FactorEval.long_short` 完全替代
