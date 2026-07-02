# Strategy A — 质量多因子选股

> **最终推荐**: S8_GrowthDefense (成长 60% + 防御 40%), Top-30, 周调仓, 单向做多
> 四段全期正收益 (2024/2025H1/2025H2/2026H1), Sharpe: 0.32→1.43→2.66→1.13

## 目录结构

```
scripts/strategy_a/
├── README.md           # 本文件 — 总导航
├── docs/               # 文档
│   ├── 结论.md          # 最终结论
│   ├── 风控规则.md       # 实盘风控框架
│   ├── 验证报告.md       # 完整验证流水（泄漏修复+跨期回测+Walk-Forward）
│   ├── 全部候选策略.md    # 9 策略 × 4 期间完整排名
│   ├── 候选策略评估报告.md # 早期候选评估（含随机对照）
│   └── 原始结论_含泄漏.md  # 泄漏修复前结论（历史存档）
├── results/            # 最终结果数据
│   ├── final_verified_results.json  # 18 个配置 × 4 期间完整回测指标
│   └── all_strategies_results.json  # 全部候选汇总
├── scripts/            # 可运行脚本
│   ├── backtest.py     # 独立回测
│   ├── daily_picks.py  # 每日选股
│   └── tracker.py      # 实盘跟踪
└── tests/              # 单元测试
    ├── test_backtest.py
    ├── test_picks.py
    ├── test_risk.py
    └── test_no_lookahead.py
```

## 快速开始

```bash
# 每日选股
uv run python scripts/strategy_a/scripts/daily_picks.py

# 回测验证
uv run python scripts/strategy_a/scripts/backtest.py --top-k 30

# 实盘跟踪
uv run python scripts/strategy_a/scripts/tracker.py
```

## 核心结论

| 指标 | 2024 | 2025H1 | 2025H2 | 2026H1 |
|------|------|--------|--------|--------|
| 总收益 | +4.67% | +20.85% | +27.24% | +11.92% |
| Sharpe | 0.32 | 1.43 | 2.66 | 1.13 |
| IR | -0.12 | +1.99 | +1.16 | +1.01 |
| MaxDD | -29.9% | -20.2% | -6.9% | -18.1% |
| vs CSI300 | +14.7% | +0.03% | +17.6% | +4.5% |

## 关键发现

1. **泄漏已修复**: 因子用 `concurrent_rets = c.pct_change()` 构造，IC 从泄漏时 +0.159 降至 +0.014
2. **S8_GrowthDefense 唯一四段全正**: 其余策略（FlowLiq/FlowFilterGrowth）2026H1 均接近零
3. **成长因子是核心驱动**: 防御因子提供下行保护，弱化了 2024 年的回撤
4. **不足**: 仅 2.5 年回测，未覆盖 2018/2022 等极端市场

## 风险提示

详见 `docs/风控规则.md`。核心规则：
- 单票止损 -7%，组合 -15% 半仓，-25% 清仓
- 因子连续 20 天失效 → 暂停策略
- 实盘前建议 paper trading 3 个月
