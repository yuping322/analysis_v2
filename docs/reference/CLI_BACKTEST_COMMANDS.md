# Analysis V2 Backtest 命令示例

> Status: living

> 运行时间: 2026-05-17
> 环境: analysis-v2 (4层架构量化研究框架)
> 所有命令均以最小时间区间 `--start 2025-01-02 --end 2025-01-20` 运行，标的 `600000.SH`。

---

## 目录

- [1. backtest run — 单因子回测（single）](#1-backtest-run--单因子回测single)
- [2. backtest run — 批量回测（batch）](#2-backtest-run--批量回测batch)
- [3. backtest run — 因子对比（compare）](#3-backtest-run--因子对比compare)
- [4. backtest run — 步进优化（walkforward）](#4-backtest-run--步进优化walkforward)
- [5. backtest run — 策略列表（strategy --list）](#5-backtest-run--策略列表strategy---list)
- [6. backtest optimize — 组合优化](#6-backtest-optimize--组合优化)
- [7. backtest analyze — 持仓分析](#7-backtest-analyze--持仓分析)
- [8. backtest risk size — 凯利公式仓位计算](#8-backtest-risk-size--凯利公式仓位计算)

---

## 1. backtest run — 单因子回测（single）

### 命令

```bash
analysis-v2 backtest --json run \
  --mode single \
  --factor rsi_14 \
  --symbols 600000.SH \
  --start 2025-01-02 --end 2025-01-20 \
  --direction both \
  --benchmark 000300.SH \
  --n-quantiles 5 \
  --commission 0.0003 \
  --capital 1000000 \
  --output-dir data_cache/temp/backtest
```

### 输出

```json
{
  "total_return": 0.0030437704918032976,
  "annual_return": 0.06068264688570091,
  "sharpe_ratio": 2.1730551869131096,
  "max_drawdown": -0.0029641115997421264,
  "calmar_ratio": 30.051604101569257,
  "volatility": 0.013549488856539846,
  "trades": 1,
  "alpha": 0.032434425534166866,
  "beta": 0.0610253308613027,
  "information_ratio": 0.007547320734819849,
  "tracking_error": 0.15256239631997462,
  "treynor_ratio": 0.5027854245547113,
  "metrics": {
    "Start Value": 1000000.0,
    "End Value": 1003043.7704918033,
    "Total Return [%]": 0.30437704918032976,
    "Benchmark Return [%]": 2.339776195320442,
    "Max Drawdown [%]": 0.29641115997421263,
    "Total Trades": 1.0,
    "Sharpe Ratio": 5.240914575120587,
    "Calmar Ratio": 30.051604101569257,
    "Sortino Ratio": 9.085305330581917,
    "Omega Ratio": 2.0156616638504516
  },
  "backtest_id": "bt_20260517_210159_75567c",
  "run_config": {
    "initial_capital": 1000000.0,
    "commission": 0.0003,
    "n_quantiles": 5,
    "direction": "both",
    "size": 0.1
  }
}
```

---

## 2. backtest run — 批量回测（batch）

### 命令

```bash
analysis-v2 backtest --json run \
  --mode batch \
  --factors rsi_14,ma_5 \
  --symbols 600000.SH \
  --start 2025-01-02 --end 2025-01-20 \
  --direction both \
  --benchmark 000300.SH \
  --n-quantiles 5 \
  --output-dir data_cache/temp/backtest
```

### 输出

```json
{
  "rsi_14": {
    "total_return": 0.0030437704918032976,
    "annual_return": 0.06068264688570091,
    "sharpe_ratio": 2.1730551869131096,
    "max_drawdown": -0.0029641115997421264,
    "calmar_ratio": 30.051604101569257,
    "trades": 1
  },
  "ma_5": {
    "total_return": 0.0030437704918032976,
    "annual_return": 0.06068264688570091,
    "sharpe_ratio": 2.1730551869131096,
    "max_drawdown": -0.0029641115997421264,
    "calmar_ratio": 30.051604101569257,
    "trades": 1
  }
}
```

> 说明：同一标的同区间内 rsi_14 与 ma_5 因子表现一致（均为多头持仓）。

---

## 3. backtest run — 因子对比（compare）

### 命令

```bash
analysis-v2 backtest --json run \
  --mode compare \
  --factor1 rsi_14 \
  --factor2 ma_5 \
  --symbols 600000.SH \
  --start 2025-01-02 --end 2025-01-20 \
  --direction both \
  --benchmark 000300.SH \
  --n-quantiles 5 \
  --output-dir data_cache/temp/backtest
```

### 输出

```json
[
  {
    "strategy": "rsi_14",
    "total_return": 0.0030428576,
    "annual_return": 0.0606639348,
    "sharpe_ratio": 2.1724000841,
    "max_drawdown": -0.0029632248,
    "calmar_ratio": 30.0512065417,
    "trades": 1,
    "rank": 1
  },
  {
    "strategy": "ma_5",
    "total_return": 0.0030428576,
    "annual_return": 0.0606639348,
    "sharpe_ratio": 2.1724000841,
    "max_drawdown": -0.0029632248,
    "calmar_ratio": 30.0512065417,
    "trades": 1,
    "rank": 2
  }
]
```

---

## 4. backtest run — 步进优化（walkforward）

### 命令

```bash
analysis-v2 backtest --json run \
  --mode walkforward \
  --factor rsi_14 \
  --train 10 --test 5 \
  --symbols 600000.SH \
  --start 2025-01-02 --end 2025-01-20 \
  --direction both \
  --benchmark 000300.SH \
  --n-quantiles 5 \
  --output-dir data_cache/temp/backtest
```

### 输出

```json
{
  "window_results": [],
  "avg_oos_sharpe": 0.0,
  "avg_oos_return": 0.0,
  "oos_sharpe_std": 0.0,
  "sharpe_drop": 0.0,
  "stability_score": 1.0
}
```

> 说明：13 个交易日不足以产生有效的 rolling window（train=10, test=5 需要至少 15 天）。

---

## 5. backtest run — 策略列表（strategy --list）

### 命令

```bash
analysis-v2 backtest run --mode strategy --list
```

### 输出

```
Strategies (8):
  - EqualWeightStrategy
  - MarketCapWeightStrategy
  - MomentumStrategy
  - MeanReversionStrategy
  - RegimeAwareStrategy
  - MultiFactorLayeredStrategy
  - TopKRankStrategy
  - SignalTimingStrategy
```

---

## 6. backtest optimize — 组合优化

### 6.1 Mean-Variance

```bash
analysis-v2 backtest optimize \
  --method mean_variance \
  --returns data_cache/temp/backtest/rsi_14_returns.csv
```

```
asset       weight
----------  ------------------
Unnamed: 0  0.3529347975429368
return      0.6470652024570632
```

### 6.2 Risk Parity

```bash
analysis-v2 backtest optimize \
  --method risk_parity \
  --returns data_cache/temp/backtest/rsi_14_returns.csv
```

```
asset       weight
----------  ----------------------
Unnamed: 0  0.00021306910096255828
return      0.9997869308990374
```

### 6.3 Black-Litterman（需额外参数）

```bash
analysis-v2 backtest optimize \
  --method black_litterman \
  --returns data_cache/temp/backtest/rsi_14_returns.csv
```

```
Error: black_litterman requires --views and --view-confidences (via JSON or config)
```

> 说明：Black-Litterman 模型需要提供 `--views` 和 `--view-confidences` 参数。

---

## 7. backtest analyze — 持仓分析

### 命令

```bash
analysis-v2 backtest analyze \
  --holdings sample_holdings.csv \
  --industry --factor --concentration --diversification
```

### 输出

```
=== Analysis ===
{}
```

> 说明：当前 `analyze` 实现为骨架，依赖具体的持仓分析引擎（待 Layer 3 完善）。

### 持仓 CSV 格式参考

```csv
date,symbol,weight
2025-01-02,600000.SH,1.0
2025-01-03,600000.SH,1.0
...
```

---

## 8. backtest risk size — 凯利公式仓位计算

### 命令

```bash
analysis-v2 backtest risk size \
  --win-rate 0.55 \
  --avg-win 0.02 \
  --avg-loss 0.015
```

### 输出

```
  Kelly Fraction: 0.2125
```

> Kelly 公式: `f* = p - q / R`, 其中 `R = avg_win / avg_loss = 1.333`, `p = 0.55`, `q = 0.45`。
> 结果: `0.55 - 0.45/1.333 = 0.2125`（建议仓位 21.25%）。

---

## 附录：参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--mode` | `single\|batch\|compare\|walkforward\|strategy` | `single` | 回测模式 |
| `--symbols` | str | - | 股票代码，逗号分隔 |
| `--pool` | str | - | 股票池（HS300/ZZ500/ZZ800/...或指数代码或文件路径） |
| `--start` / `--end` | str | - | 起止日期 YYYY-MM-DD |
| `--factor` | str | - | 因子名称（single/walkforward 模式） |
| `--factors` | str | - | 逗号分隔因子名（batch 模式） |
| `--factor1` / `--factor2` | str | - | 对比因子（compare 模式） |
| `--train` / `--test` | int | 24 / 6 | 步进窗口大小（walkforward 模式） |
| `--strategy-name` | str | - | 策略名称（strategy 模式） |
| `--list` | flag | - | 列出可用策略（strategy 模式） |
| `--benchmark` | str | `000300.SH` | 基准指数 |
| `--n-quantiles` | int | 5 | 分位数 |
| `--direction` | `long\|short\|both` | `long` | 交易方向 |
| `--commission` | float | 0.0003 | 手续费率 |
| `--capital` | float | 1000000 | 初始资金 |
| `--output-dir` | str | auto | 输出目录 |
| `--background` | flag | - | 后台任务提交 |
| `--json` | flag | - | JSON 格式输出（加在 backtest 后） |

---

*文档版本: 2026-05-17，随 CLI 演进更新。*
