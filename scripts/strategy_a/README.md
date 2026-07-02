# Strategy A — 质量多因子组合

## 概述

基于 2.5 年跨周期回测验证的量化选股策略，核心逻辑：
- **质量因子** (70%): defense_profitability + dim_quality
- **非流动性溢价** (15%): liquidity_amihud
- **资金动量** (15%): flow_net_mom_20

## 文件结构

```
scripts/strategy_a/
├── README.md              # 本文件
├── CONCLUSIONS.md         # 完整回测结论与数据
├── RISK.md                # 实盘风控框架
├── results.json           # 2026 H1 回测核心指标
├── cross_period_results.json  # 2024-2026 跨周期回测
├── equity.csv             # 净值曲线
├── factor_evaluation.csv  # 231 因子 × 17 维度评估
├── daily_picks.py         # 每日选股脚本
├── tracker.py             # 实盘跟踪监控
├── backtest.py            # 独立回测脚本
└── tests/                 # 单元测试
    ├── test_picks.py
    ├── test_backtest.py
    └── test_risk.py
```

## 快速开始

### 1. 每日选股

```bash
# 最新交易日 Top 30
uv run python scripts/strategy_a/daily_picks.py

# 指定日期
uv run python scripts/strategy_a/daily_picks.py --date 2026-06-30 --top-k 10

# JSON 输出
uv run python scripts/strategy_a/daily_picks.py --json
```

### 2. CLI 命令（复用 analysis-v2）

```bash
# 选股
analysis-v2 research strategy-a --action picks --date 2026-06-30 --top-k 30

# 回测
analysis-v2 research strategy-a --action backtest --start 2024-01-01 --end 2026-06-30

# 因子评估
analysis-v2 research strategy-a --action evaluate --start 2026-01-01 --end 2026-06-30
```

### 3. 实盘跟踪

```bash
uv run python scripts/strategy_a/tracker.py --save output/strategy_a_tracker
```

## 核心结论

| 指标 | 2026 H1 | 2.5年总计 |
|------|---------|-----------|
| 总收益 | +65.75% | +126.13% |
| 年化收益 | +276.75% | +42.46% |
| Sharpe | 4.11 | 1.23 |
| 最大回撤 | -11.0% | -28.9% |
| Info Ratio vs CSI300 | 4.70 | — |
| 月度超额 | 3.8~12.3% (全正) | — |

## 风险提示

1. **2024 H1 回撤 -25.8%** — 质量因子在价值驱动行情中失效
2. **6 个月窗口较短** — 需更长周期验证
3. **Top 30 集中** — 冲击成本不可忽视
4. **建议**: 先 paper trading 3 个月

## 风控规则

详见 `RISK.md`，核心规则：
- 单票止损 -7%
- 组合回撤 -15% 降至 50% 仓位
- 组合回撤 -25% 全部清仓
- 因子连续 20 天失效 → 切换策略
