# Backtesting Package

单因子/多因子回测、投资组合分析、风险管理一体化模块。

## Architecture

```
Layer 4: 入口/编排层  →  single_factor_backtest, multi_factor_backtest, compare_strategies
Layer 3: 分析与指标层  →  metrics, trade analysis, benchmark comparison, statistics
Layer 2: 纯计算层      →  drawdown, volatility, optimization, rebalancing, risk decomp
Layer 1: 工具/原语层   →  data_prep, weights, validation, export, types
Layer 0: 数据类层      →  BacktestResult, TradeRecord, dataclasses
```

## Submodules

### Core Engine

| Module | Entry | Description |
|--------|-------|-------------|
| `engine.py` | `single_factor_backtest()` | 单因子分位数回测，含完整分析流水线 |
| `multi_factor.py` | `multi_factor_backtest()` | 多因子合成回测（等权/IC-IR/自定义权重）|
| `comparison.py` | `compare_strategies()`, `run_batch_backtest()` | 多策略对比、批量回测、共识选股 |
| `walk_forward.py` | `walk_forward_backtest()` | 滚动时间窗样本外验证 |

### Metrics & Analysis

| Module | Description |
|--------|-------------|
| `metrics.py` | `BacktestMetrics`, `PeriodBreakdown`, `RollingMetrics` — 核心绩效指标 |
| `trade_analyzer.py` | `RoundTrip`, `TradeAnalysisResult` — FIFO 往返交易重建与分析 |
| `position.py` | `PositionAnalysisResult` — 持仓数量、集中度、换手率、暴露度 |
| `statistical_tests.py` | `SignificanceResult` — Bootstrap Sharpe CI、t 检验、敏感性分析 |
| `risk_benchmark.py` | `BenchmarkComparison` — Alpha, Beta, IR, Capture Ratios |

### Portfolio

| Module | Description |
|--------|-------------|
| `weights.py` | 等权、逆波动率、逆协方差、分数归一化 |
| `optimization.py` | 均值方差、风险平价、Black-Litterman、有效前沿 |
| `rebalancing.py` | 再平衡交易计算、阈值触发、时间表执行 |
| `analyzer.py` | 行业暴露、因子暴露、集中度、香农熵、基尼系数 |
| `structure_evolution.py` | HHI 趋势、最大权重趋势、换手率分解 |

### Risk Management

| Module | Description |
|--------|-------------|
| `risk_volatility.py` | 波动率计算、ATR 止损、尾部比率、下行偏差 |
| `risk_drawdown.py` | 回撤序列、最大回撤、恢复时间、溃疡指数 |
| `risk_position.py` | Kelly 公式、风险平价仓位、波动率目标仓位 |
| `risk_decomp.py` | 风险分解、因子风险分解、压力测试、Monte Carlo VaR |

### Utilities

| Module | Description |
|--------|-------------|
| `data_prep.py` | `prepare_close()`, `prepare_factor_wide()`, `align_data()` |
| `validation.py` | `BacktestValidator` — 输入数据质量、格式、幸存者偏差检查 |
| `export.py` | `export_to_json()`, `export_to_parquet()`, `export_to_markdown()` |
| `types.py` | `TradeRecord`, `HoldingSnapshot`, `SignalGenerator` 协议 |

## Usage

### Single Factor Backtest

```python
from analysis_v2.backtesting import single_factor_backtest

result = single_factor_backtest(
    ohlcv=ohlcv_data,                    # MultiIndex(date, symbol) 或宽表
    factor=factor_series,                # 因子值
    factor_name="my_factor",
    n_quantiles=5,                       # 分 5 层
    direction="long",                    # long / short / both
    commission=0.0003,                   # 万三佣金
    benchmark=benchmark_returns,         # 基准收益序列（可选）
)

print(f"Sharpe: {result.sharpe_ratio:.3f}")
print(f"Alpha: {result.alpha:.4f}")
print(f"Max DD: {result.max_drawdown:.2%}")
```

### Multi Factor Backtest

```python
from analysis_v2.backtesting import multi_factor_backtest

result = multi_factor_backtest(
    ohlcv=ohlcv_data,
    factors={"factor_a": df_a, "factor_b": df_b},
    factor_names=["factor_a", "factor_b"],
    weight_scheme="ic_ir",               # equal / ic_ir / ic_ir_v2
)
```

### BacktestResult Fields

`BacktestResult` 由 6 个子数据类组合，所有旧字段通过 property 保持扁平访问：

```python
result.alpha                    # → result.benchmark.alpha
result.monthly_returns          # → result.period.monthly_returns
result.rolling_sharpe           # → result.rolling.rolling_sharpe
result.sharpe_ci_lower          # → result.stats.sharpe_ci_lower
result.trade_analysis           # → result.trade.trade_analysis
result.run_config               # 独立字典字段

# 子数据类直接访问
result.benchmark.beta
result.period.best_month
result.stats.return_p_value
```

## Testing

```bash
pytest tests/portfolio/ -v
pytest tests/backtesting/ -v
```

## Notes

- 所有风险函数同时支持 `dict` 和属性访问（VolatilityResult、DrawdownResult 实现了 `__getitem__`）
- `trade_log` 可用 `dict` 或 `TradeRecord` 列表传入
- `HoldingSnapshot` 替代了原始的 `dict` 格式持仓快照
