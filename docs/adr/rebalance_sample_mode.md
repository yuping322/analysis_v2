# ADR: 回测采样模式 (Rebalance Sample Mode)

**Status**: Accepted
**Date**: 2026-07-08

## 问题

`scripts/research/fusion_agents/agent10_same_period.py` 等 25+ 个脚本中的因子组合，本质上是"等权（或逆波动率加权）多因子融合"。其核心计算路径为：

```
因子面板 → 截面标准化 → 多因子等权组合 → long_short回测 → 指标计算
```

此路径在 25 个脚本中被重复实现，且实现细节各有不同：
1. 截面标准化：6 个变体（rank_pct、rank_standardize、zscore 等）
2. 等权组合：组合方式一致（mean + reindex + align_columns）
3. long_short 回测：用的都是 `FactorEval.long_short`，但参数（n_groups, cost 等）各异
4. 指标计算：MDD、Sharpe、Calmar 均为 `calculate_metrics`

本轮 ADR 的目标：将**截面标准化**和**滚动权重计算**两部分抽取为公共函数，放入框架，让后续脚本可以直接 import 使用。

## 决策

在 `analysis_v2` 中新增 4 类公开 API：

### 1. 截面标准化 (`analysis_v2.factors.transforms`)

```python
from analysis_v2.factors.transforms import rank_pct, rank_standardize_with_fill, zscore_cross_section

ranked = rank_pct(panel)                                # df.rank(axis=1, pct=True)
filled = rank_standardize_with_fill(panel, 0.5)          # + fillna(0.5)
zscored = zscore_cross_section(panel)                   # (x - mu.extended)/sigma
```

### 2. 滚动权重 (`analysis_v2.backtesting.risk_position`)

```python
from analysis_v2.backtesting.risk_position import inverse_vol_weights, rolling_risk_parity_weights

# 滚动逆波动率
w_inv = inverse_vol_weights(panels, returns, lookback=252, rebalance="monthly")

# 滚动风险平价 (SLSQP)
w_rp = rolling_risk_parity_weights(panels, returns, lookback=252, rebalance="monthly")
```

### 3. 后处理风控 (`analysis_v2.backtesting.risk_drawdown`)

```python
from analysis_v2.backtesting.risk_drawdown import portfolio_stop_loss_overlay

controlled = portfolio_stop_loss_overlay(ls_returns, threshold=-0.20)
```

### 4. 市宽 gate (`analysis_v2.signals.market_breadth`)

```python
from analysis_v2.signals.market_breadth import breadth_to_leverage

lever = breadth_to_leverage(market_breadth_ratio)
```

## 预期结果

- 25+ 个脚本可以移除 ~30 行自实现的标准化/权重/RP 代码
- 6 份重复 SLSQP RP 实现获得单点维护入口
- 后续脚本直接 import 而非 copy-paste
- `agent10_same_period.py` 改为从上述 API 调用

## 不改动的部分

- `FactorEval.long_short` 自身不变（不集成滚动权重和标准化）
- `regime_aware_long_short_backtest` 不变
- 不新增文件，只在现有文件加函数
