# Strategy A — 多因子选股策略验证套件

> **⚠️ 深度审查结论（2026-07-03）**
> 这套策略的所有超额收益集中在 2026-05~06 两个月的特定市场环境。
> 85% 的因子权重在 2024-2025 年 IC 接近零，回测结果实质是 data snooping。
>
> 详见 `docs/zh/真实数据结论.md`

## 目录结构

```
scripts/strategy_a/
├── README.md                     ← 本文件
├── .gitignore                    ← 忽略 __pycache__/ + 生成文件 + factors_cache/
├── src/                          ← 可运行脚本
│   ├── run_comprehensive_official.py  [主] 全链路: 官方模块回测 + IC + 图表
│   ├── backtest_unified.py       独立回测引擎 (多频率 × 多策略, 含新因子)
│   ├── run_comparison.py         新因子 vs baseline 对比
│   ├── daily_picks.py            每日选股 (落盘 CSV)
│   ├── tracker.py                纸交易跟踪 (picks 持久化 + 持仓对比)
│   └── strategy_definitions.py   策略注册中心
├── verify/                       ← 验证脚本 (独立于 src/)
│   ├── self_contained.py        自包含验证 (无 analysis_v2 依赖)
│   └── bridge_official.py       官方模块交叉验证 (backtesting + evaluation)
├── lib/                          ← 共享工具库
│   ├── __init__.py
│   ├── common.py                共享函数 (load_factors, safe_rank, build_composite)
│   └── cjk_font.py              中文字体辅助
├── factors_cache/                ← 因子缓存 (gitignored, 可重新生成)
├── results/                      ← 验证结果 (gitignored)
│   ├── official_*.json           官方管线结果
│   └── charts/                   可视化图表
├── tracker_data/                 ← 纸交易跟踪数据 (gitignored)
├── docs/                         ← 文档
│   ├── master_comparison.md      新旧架构对比
│   └── zh/
│       ├── 真实数据结论.md         最终结论 (权威版本)
│       ├── 最终验证报告.md         60项测试完整报告
│       └── 风控规则.md            实盘风控框架
└── tests/                        ← 单元测试
    ├── test_no_lookahead.py       PIT 屏障 (9项)
    ├── test_backtest.py           回测合理性验证
    ├── test_comprehensive_verification.py  综合统计验证
    ├── test_picks.py              每日选股正确性
    ├── test_risk.py               风控规则验证
    └── _verification_utils.py     测试用回测引擎
```

## 策略一览

| ID | 展示名 | 权重 | 推荐持有期 |
|---|---|---|---|
| **S8_GrowthDefense** 🥇 | 成长防御 **(推荐)** | yoy_eps_q 60%, defense_profitability 40% | weekly |
| **S16_QualityGrowth** 🥇 | 质量成长 **(弹性候选)** | dim_quality 60%, yoy_eps_q 40% | weekly |
| S1_YoyOnly | 纯成长 | yoy_eps_q 100% | weekly |
| S2_GrowthFlow | 成长+资金流 | yoy_eps_q 50%, flow_net_mom_20 50% | weekly |
| S3_LiqOnly | 纯流动性 | liquidity_amihud 100% | weekly |
| S12_StrategyA | 原策略A (已弃用) | defense_profitability 40%, dim_quality 30%, ... | weekly |

> **新因子策略** (S1_CorrCore~S6_Full, F1~F5): 未超越 baseline, 详见 `results/master_comparison.md`

## 验证脉络

### 三路交叉验证

```
verify/self_contained.py  ──────┐
                                 ├──→ 一致? → 结论可信
src/run_comprehensive_official.py ──┘
verify/bridge_official.py  ──────┘  (官方模块独立交叉验证)
```

- `verify/self_contained.py`: 自包含引擎, 零 analysis_v2 依赖, 纯 numpy/pandas
- `src/run_comprehensive_official.py`: 使用官方 `factor_strategy` 管线
- `verify/bridge_official.py`: 使用 `analysis_v2.backtesting` + `evaluation` 模块独立交叉验证

## Key Findings (泄漏修复后)

### IC 信号 — yoy_eps_q 唯一稳定正 IC

| 因子 | 全期 IC | IR |
|---|---|---|
| **yoy_eps_q** | **+0.0214** | **+1.85** |
| defense_profitability | −0.0080 | −0.83 |
| dim_quality | −0.0052 | −0.46 |
| liquidity_amihud | +0.0023 | +0.26 |
| flow_net_mom_20 | −0.0152 | −1.59 |

### 回测 — S8 / S16 四段全正 Sharpe

| 策略 | 2024全年 | 2025H1 | 2025H2 | 2026H1 |
|---|---|---|---|---|
| S8_GrowthDefense | +3.8%/0.28 | +7.6%/0.84 | +13.7%/1.86 | +18.8%/1.66 |
| S16_QualityGrowth | +6.9%/0.37 | +3.9%/0.52 | +19.9%/2.30 | +10.8%/1.03 |
| S4_DefOnly | +8.5%/0.46 | +2.6%/0.36 | +28.8%/2.10 | +41.8%/2.53 |
| S1_YoyOnly | +12.0%/0.52 | +10.0%/1.00 | +20.5%/2.85 | −5.0%/−0.33 |
| 全市场等权 | +17.5% | +6.4% | +20.7% | −0.9% |

> **注意**: 以上回测使用修复后的 build_composite（在 close 800 列 universe 内排名），
> 旧版在 2701+ 列全量 universe 排名后 reindex 到 800 列，造成"单因子全亏但组合大赚"的虚假结论。
> 使用正确的 null 分布（随机 uniform），defense_profitability z=10.24 (pct=100%) 高度显著。
> 但 defense 在 2024 年和 2025H1 超额为负，策略有显著的市场风格敞口。

### 前视泄漏修复

修复前 defense_profitability IC = +0.159 (伪信号, 因子内嵌未来收益), 修复后降至 ±0.02。
通过 9 项 point-in-time 屏障测试 (`tests/test_no_lookahead.py`)。
**注意**: 这是必要条件验证, 非真正逐日 point-in-time 重算 (缺乏原始 OHLCV 数据基础设施)。

### build_composite universe 不一致（2026-07-03 发现并修复）

**问题**: `build_composite` 原逻辑在全量因子面板（yoy_eps_q, 2701 列）内做排名，
但回测时只对齐到 close 的 800 列。2701 列中的 top 30 在 800 列中平均只有 ~4 只是真正的 top 30，
其余 26 只混入了随机股票。

**修复**: 在 close 的 800 列 universe 内做排名，确保选股 universe 与交易 universe 一致。

**影响**: S8_GrowthDefense 结果几乎不变（+18.7% → +18.8%），
但单因子结果大幅变化。修复前的"单因子全亏但组合大赚"是虚假结论。

### 诚实评估

- **收益含大量市场 β**: 等权全市场同期均正收益, S8 2025H1 超额 ≈ 0%
- **幸存者偏差**: 缓存只包含活到 2026-06 的股票
- **无真正 OOS**: 2026H1 不是前向验证, 至今零纸交易
- **无可交易性过滤**: 未过滤 ST/停牌/涨跌停

## 使用方式

```sh
# ── 全链路 (推荐) ──
uv run python scripts/strategy_a/src/run_comprehensive_official.py
uv run python scripts/strategy_a/src/run_comprehensive_official.py --top-k 50
uv run python scripts/strategy_a/src/run_comprehensive_official.py --skip-ic --skip-charts

# ── 官方模块交叉验证 ──
uv run python scripts/strategy_a/verify/bridge_official.py

# ── 独立回测 (含新因子) ──
uv run python scripts/strategy_a/src/backtest_unified.py --list-strategies
uv run python scripts/strategy_a/src/backtest_unified.py --strategy S8_GrowthDefense
uv run python scripts/strategy_a/src/backtest_unified.py --all --rebalance 5d,10d,20d

# ── 自包含精简验证 ──
uv run python scripts/strategy_a/verify/self_contained.py

# ── 每日选股 ──
uv run python scripts/strategy_a/src/daily_picks.py
uv run python scripts/strategy_a/src/daily_picks.py --output picks.csv

# ── 纸交易跟踪 ──
uv run python scripts/strategy_a/src/tracker.py --date 2026-06-30

# ── 新因子对比 ──
uv run python scripts/strategy_a/src/run_comparison.py

# ── 测试 ──
uv run pytest scripts/strategy_a/tests/ -v -o addopts=
```

## 风险提示

详见 `docs/zh/风控规则.md`。核心规则:
- 单票止损 −7%, 组合 −15% 半仓, −25% 清仓
- 因子连续 20 天失效 → 暂停策略
- 实盘前建议 paper trading 3 个月

## 更新历史

| 日期 | 变更 |
|---|---|
| 2026-07-03 | 目录重构: 拆分 src/verify/lib/, 共享 common.py, 新增 bridge_official.py |
| 2026-07-03 | 新增 S7_Combo_S8_S3 正交混合 |
| 2026-07-02 | 泄漏修复验证; 全链路回测; 60 项测试 |
| 2026-07-01 | 初始结构搭建; 泄漏发现与修复 |
