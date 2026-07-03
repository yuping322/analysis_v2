# Strategy A — 质量多因子选股 (scripts/strategy_a)

> **最终推荐**: S8_GrowthDefense (YOY 60% + DEF 40%), Top-30, 周调仓, 单向做多  
> 四段全期正收益 (2024/2025H1/2025H2/2026H1), Sharpe 均值 1.78  
> 所有脚本可直接从 `factors_cache/` 加载数据运行, 也可调用 `analysis_v2.backtesting` / `evaluation` 官方模块。

## 目录结构

```
scripts/strategy_a/
├── README.md              # 本文件 — 总导航
├── 真实数据结论.md          # 最终结论 (2026-07-03, 权威版本)
├── docs/                  # 文档
│   ├── 风控规则.md          # 实盘风控框架
│   ├── 实盘验证报告.md       # 实盘前验证报告
│   ├── 最终验证报告.md       # 全链路最终验证 (60 测试通过)
│   └── archive/            # 过期历史文档
├── factors_cache/         # 因子 Parquet 缓存 (自包含数据源)
│   ├── close.parquet      # 前复权收盘价 (630d × 2723 stocks)
│   ├── yoy_eps_q.parquet  # PE 同比动量因子 (IC +0.015~+0.034)
│   ├── defense_profitability.parquet  # 防御因子 (修复后 IC ≈ 0)
│   ├── dim_quality.parquet           # 质量合成因子
│   ├── liquidity_amihud.parquet      # 非流动性因子
│   └── flow_net_mom_20.parquet       # 资金流因子 (全窗口负 IC)
├── results/              # 验证结果
│   ├── official_backtest_results.json # 9 策略 × 4 期间官方管线回测结果
│   ├── official_ic_evaluation.json   # 因子 IC 评估
│   └── charts/                       # 图表输出
├── scripts/              # 自包含可运行脚本
│   ├── daily_picks.py    # 每日选股 (支持 --output 落盘)
│   ├── tracker.py        # 实盘跟踪监控
│   ├── run_comprehensive_official.py # 全链路: 官方模块回测 + IC 评估 + 图表
│   ├── backtest.py       # 独立回测引擎
│   └── comprehensive_verify.py  # 全链路验证
└── tests/                # 单元测试
    ├── test_backtest.py
    ├── test_no_lookahead.py  # 前视泄漏屏障测试
    ├── test_picks.py
    └── test_risk.py
```

## 快速开始 (自包含版)

```bash
# 每日选股
uv run python scripts/strategy_a/scripts/daily_picks.py
# 保存到文件
uv run python scripts/strategy_a/scripts/daily_picks.py --output picks.csv

# 回测某个策略
uv run python scripts/strategy_a/scripts/backtest.py   --strategy S8_GrowthDefense --from 2024-01-01 --to 2026-06-30

# 实盘跟踪
uv run python scripts/strategy_a/scripts/tracker.py   --date 2026-06-30 --save output/tracker

# 运行全部测试
uv run pytest scripts/strategy_a/tests/ -v -o addopts=

# 全链路: 使用官方 backtesting/ + evaluation/ 模块
uv run python scripts/strategy_a/scripts/run_comprehensive_official.py
```

## 全链路 (官方模块版)

`run_comprehensive_official.py` 使用 `analysis_v2.backtesting.factor_strategy` 和 `analysis_v2.evaluation.statistics` 模块:

```bash
# 全链路默认 (9 策略 × 4 期间 + IC 评估 + 图表)
uv run python scripts/strategy_a/scripts/run_comprehensive_official.py

# 指定 top-k
uv run python scripts/strategy_a/scripts/run_comprehensive_official.py --top-k 50

# 仅回测
uv run python scripts/strategy_a/scripts/run_comprehensive_official.py --skip-ic --skip-charts

# 仅 IC 评估
uv run python scripts/strategy_a/scripts/run_comprehensive_official.py --skip-backtest
```

## 泄漏修复确认

前视泄漏 (look-ahead) 已修复: defense_profitability IC 从 +0.159 降至 ±0.02。
因子全部使用 `c.pct_change()` (不含未来信息) 构造。通过 9 项 point-in-time 屏障测试
(静态代码分析 + 收益时序验证 + 前向/同期 IC 对比 + IC 正负分布检查)，
详见 `tests/test_no_lookahead.py`。**注意**：这些是必要条件而非充分验证
(当前项目缺乏从原始 OHLCV 重算因子的数据基础设施，未做真正的逐日重算)。
`yoy_eps_q` 是唯一全窗口一致正 IC 的因子 (均值 +0.028)。

## 待完成 (Paper Trading 前)

1. **ST/涨跌停过滤**: 因子缓存缺乏 volume/change_pct, 需同步全量数据后补充
2. **Paper Trading**: 通过 `tracker.py` 跟踪 3 个月, 验证预测 vs 实际
3. **敏感性分析**: 扰动权重 / top-k / 调仓频率

## 风险提示

详见 `docs/风控规则.md`。核心规则:
- ⚠️ **收益含大量市场 β**: 等权全市场同期均录得正收益，S8 在 2025H1 相对市场超额 ≈ 0%。
  IC 为负的因子(如 defense_profitability)做多 Top-30 照样大涨。主体收益来自做多 β，不是 α。
- 单票止损 -7%, 组合 -15% 半仓, -25% 清仓
- 因子连续 20 天失效 → 暂停策略
- 实盘前建议 paper trading 3 个月
