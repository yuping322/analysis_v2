# Strategy A — 质量多因子选股

> **最终推荐**: S8_GrowthDefense (YOY 60% + DEF 40%), Top-30, 周调仓, 单向做多
> 四段全期正收益 (2024/2025H1/2025H2/2026H1), Sharpe 均值 1.78
> 自包含版本: 所有脚本不依赖 `analysis_v2` 包, 直接从 `factors_cache/` 加载数据

## 目录结构

```
scripts/strategy_a/
├── README.md              # 本文件 — 总导航
├── 真实数据结论.md          # 最终结论 (2026-07-03)
├── docs/                  # 文档
│   ├── 结论.md             # 官方管线结论
│   ├── 风控规则.md          # 实盘风控框架
│   ├── 验证报告.md          # Walk-Forward 验证
│   └── ...
├── factors_cache/         # 因子 Parquet 缓存 (自包含数据源)
│   ├── close.parquet      # 前复权收盘价 (630d × 2723 stocks)
│   ├── yoy_eps_q.parquet  # PE 同比动量因子
│   ├── defense_profitability.parquet  # 防御因子
│   ├── dim_quality.parquet           # 质量合成因子
│   ├── liquidity_amihud.parquet      # 非流动性因子
│   └── flow_net_mom_20.parquet       # 资金流因子
├── results/              # 验证结果
│   ├── final_verified_results.json   # 18 策略 × 4 期间完整指标
│   └── verify_v2_results.json        # 随机对照结果
├── scripts/              # 自包含可运行脚本
│   ├── daily_picks.py    # 每日选股 (S8/S16/S12 等 9 策略)
│   ├── tracker.py        # 实盘跟踪监控
│   ├── backtest.py       # 独立回测引擎
│   └── comprehensive_verify.py  # 全链路验证
└── tests/                # 单元测试 (27 tests)
    ├── test_backtest.py
    ├── test_no_lookahead.py  # 前视泄漏屏障测试
    ├── test_picks.py
    └── test_risk.py
```

## 快速开始

```bash
# 每日选股 (默认 S8_GrowthDefense, Top-30)
uv run python scripts/strategy_a/scripts/daily_picks.py

# 指定策略和日期
uv run python scripts/strategy_a/scripts/daily_picks.py \
  --strategy S16_QualityGrowth --date 2026-06-30 --top-k 30 --json

# 回测某个策略 (自包含引擎, 无需 analysis_v2 包)
uv run python scripts/strategy_a/scripts/backtest.py \
  --strategy S8_GrowthDefense --from 2024-01-01 --to 2026-06-30

# 回测所有策略
uv run python scripts/strategy_a/scripts/backtest.py --all

# 实盘跟踪
uv run python scripts/strategy_a/scripts/tracker.py \
  --date 2026-06-30 --save output/tracker

# 运行全部测试
uv run pytest scripts/strategy_a/tests/ -v -o "addopts="
```

## 可用策略 (9 种)

| 策略 | 权重 | 2024 | 2025H1 | 2025H2 | 2026H1 | All+ |
|---|---|---|---|---|---|---|
| **S8_GrowthDefense** | YOY 60% + DEF 40% | +44.6%/1.23 | +20.2%/1.65 | +28.3%/2.60 | +28.7%/2.28 | ✅ |
| **S16_QualityGrowth** | DIM 60% + YOY 40% | +38.3%/1.02 | +13.7%/1.16 | +32.7%/2.90 | +49.2%/3.25 | ✅ |
| S1_YoyOnly | YOY 100% | +44.5%/1.11 | +31.8%/2.24 | +26.3%/2.93 | -4.3%/-0.26 | ❌ |
| S2_GrowthFlow | YOY 50% + FLOW 50% | +67.1%/1.63 | +20.9%/1.65 | +22.4%/2.13 | -2.1%/-0.09 | ❌ |
| S3_LiqOnly | LIQ 100% | +24.7%/1.10 | +4.6%/0.60 | +28.0%/2.82 | +12.2%/1.34 | ✅ |
| S4_DefOnly | DEF 100% | -24.8%/-0.75 | -0.3%/0.13 | +33.7%/2.21 | +20.8%/1.44 | ❌ |
| S5_DimOnly | DIM 100% | +7.9%/0.40 | +9.2%/0.71 | +32.7%/2.05 | +50.4%/2.60 | ✅ |
| S6_FlowOnly | FLOW 100% | +12.9%/0.52 | -9.2%/-0.38 | +18.8%/1.36 | -4.5%/-0.17 | ❌ |
| S12_StrategyA | 40/30/15/15 | +2.3%/0.23 | +2.6%/0.33 | +20.4%/1.46 | +38.4%/2.22 | ✅ |

## 泄漏修复确认

因子全部使用 `c.pct_change()` (不含未来信息) 构造。IC 从泄漏时 +0.159 降至修正后 ≈ ±0.02。
通过 7 个点-时间 (point-in-time) 不变性测试验证。

## 实盘准备 (需完成项)

1. **数据同步**: `analysis-v2 data sync daily` 确保最新行情数据
2. **可交易性过滤**: ✅ 已实现 `--min-price` 参数, 基础价格过滤
3. **ST/涨跌停过滤**: 因子缓存缺乏 volume/change_pct, 需同步全量数据后补充
4. **Paper Trading**: 建议通过 `tracker.py` 跟踪 3 个月, 验证预测 vs 实际
5. **敏感性分析**: 扰动权重 / top-k / 调仓频率

## 风险提示

详见 `docs/风控规则.md`。核心规则:
- 单票止损 -7%, 组合 -15% 半仓, -25% 清仓
- 因子连续 20 天失效 → 暂停策略
- 实盘前建议 paper trading 3 个月

## 全链路运行（使用 backtesting/ + evaluation/ 模块）

以下脚本使用 `analysis_v2.backtesting` 和 `analysis_v2.evaluation` 模块执行正式评估：

```bash
# 全链路：所有策略回测 + 因子IC评估
uv run python scripts/strategy_a/scripts/run_full_pipeline.py

# 跳过回测，只做IC评估
uv run python scripts/strategy_a/scripts/run_full_pipeline.py --skip-backtest

# 跳过IC评估，只做回测
uv run python scripts/strategy_a/scripts/run_full_pipeline.py --skip-eval

# 全部任务（官方CLI + 全链路）
bash scripts/strategy_a/scripts/run_all.sh
```

### 输出说明

```
scripts/strategy_a/results/
├── backtest_all_strategies.json   # 9 策略 × 4 期间回测结果
├── factor_ic_full_period.json     # 全期因子IC评估
├── ic_evaluation_*.json           # 分时段IC评估
├── backtest_result.txt            # S12_StrategyA(Top-30)回测结果
└── full_pipeline.log              # 全链路日志
```

### 注册到 CLI 的策略

所有 9 个 Strategy A 变体已注册到 `analysis-v2 backtest run --mode strategy`：

```bash
# 列出所有可用策略
analysis-v2 backtest run --mode strategy --list

# 运行指定策略
analysis-v2 backtest run --mode strategy --strategy-name S8_GrowthDefense \
  --start 2024-01-01 --end 2026-06-30
```

### 官方命令

```bash
# 使用官方 research strategy-a 子命令（底层同样调用 backtesting/ + evaluation/）
analysis-v2 research strategy-a --action evaluate   # IC评估
analysis-v2 research strategy-a --action backtest   # 回测
analysis-v2 research strategy-a --action picks      # 每日选股
```
