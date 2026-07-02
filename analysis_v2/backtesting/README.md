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

## 因子 → 策略 标准路径

本模块是"基于因子构建策略"的唯一入口，标准流程：

```
factors / factor_batch   产出因子面板 (date × symbol)
        ↓
evaluation               UnifiedEvaluator 评估出证书 (IC / FDR / gates)
        ↓
backtesting              factor_strategy.FactorStrategyBacktest 构建策略
        ↓
backtesting              runner.BacktestRunner / engine.single_factor_backtest 执行
```

桥接层说明：`evaluation/evaluation_backtest_bridge.py`、`ml/bridge_backtest.py`
只做参数/结果的转换适配，**不得复制回测逻辑**；任何新的回测需求应扩展本模块，
而不是在其他模块另起炉灶。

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

### Single Factor Backtest (完整示例)

```python
from analysis_v2.factors import FactorAPI
from analysis_v2.data import get_stock_daily
from analysis_v2.backtesting import single_factor_backtest
from pathlib import Path
import pandas as pd

api = FactorAPI()

# 获取因子数据
result = api.get_factors(
    securities=["600000.SH", "000002.SZ"],
    factors=["rsi_14"],
    start_date="2024-01-01",
    end_date="2025-12-31",
)
factor_data = result.data["rsi_14"]          # 注意: .data[key], 不是 dict

# 获取价格数据
dfs = []
for sym in ["600000.SH", "000002.SZ"]:
    df = get_stock_daily(sym, start_date="2024-01-01", end_date="2025-12-31")
    if df is not None and not df.empty:
        dfs.append(df[["close"]].rename(columns={"close": sym}))
ohlcv = pd.concat(dfs, axis=1).dropna(how="all")

# 运行回测
result = single_factor_backtest(
    ohlcv=ohlcv,                    # DataFrame, index=date, columns=symbols
    factor=factor_data,             # DataFrame, index=date, columns=symbols
    factor_name="rsi_14",
    n_quantiles=5,                  # 分 5 层，取 top 20%
    direction="long",               # long / short / both
    initial_capital=1_000_000,
    commission=0.0003,              # 万三佣金
    size=0.1,                       # 每笔交易 10% 仓位（引擎自动换算）
    benchmark=benchmark_returns,    # 基准收益序列（可选）
)

print(f"收益率: {result.total_return:.2%}")
print(f"Sharpe: {result.sharpe_ratio:.3f}")
print(f"最大回撤: {result.max_drawdown:.2%}")
print(f"交易次数: {result.trades}")
print(f"Alpha: {result.alpha:.4f}")
print(f"Beta: {result.beta:.4f}")
```

> **注意**：`size=0.1` 表示 10% 仓位。引擎内置了 `size_type=SizeType.Percent` 转换，
> 无需手动处理 vectorbt 的 SizeType 参数。该修复已写入 `engine.py`。

### 端到端程序

项目根目录的 `run_backtest.py` 包含完整的回测流程（单因子、批量、对比、Walk-Forward）：

```bash
python run_backtest.py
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

## Troubleshooting

| 现象 | 原因 | 修复 |
|------|------|------|
| `ValueError: cannot reindex on an axis with duplicate labels` | 因子数据有重复日期索引 | 已在 `base.py:compute_batch` 和 `data_prep.py` 自动去重 |
| `vbt 报 shape mismatch: (168,1) vs (84,1)` | Close 与 factor 列名不匹配（MultiIndex vs 简单 Index） | `prepare_factor_wide()` 已自动展平 MultiIndex 列 |
| 收益率接近 0%，仓位几乎为 0 | `size=0.1` 被 vectorbt 误解为"0.1 股"（默认 SizeType.Amount） | 引擎已内置 `size_type=SizeType.Percent` 转换 |
| 只有 1 笔交易 | 缺乏退出信号，持仓被持有到期末 | `QuantileSignalGenerator` 已自动生成退出信号 |
| Walk-Forward 结果全是 0 | ohlcv 和 factor 长度不同，`iloc` 切片错位 | `walk_forward_backtest()` 已按日期对齐 |
| CLI 命令报错 | CLI `select.py` 旧代码调用不存在或不匹配的库函数 | 已重写 batch/compare/walk-forward 命令 |
| 因子数据只回溯到 2025-07 | 请求时未指定 `count`，默认只取 250 天 | `compute_batch()` 已根据 `start_date` 自动估算 count |
| `float() argument must be a real number, not 'complex'` | `total_return < -1` 时年化公式产生复数 | 引擎已做 `max(total_return, -0.999)` 保护 |
