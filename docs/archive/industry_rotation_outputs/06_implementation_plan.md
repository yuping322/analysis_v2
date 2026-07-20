# 行业轮动后续工作 — 详细实施方案

**日期**: 2026-07-13
**状态**: 待审核
**依赖**: Phase 1-4 研究（`00_research_plan.md` ~ `04_final_report.md`）

---

## 0. 审查结论回顾

来自 2026-07-13 审查的核心问题：

1. **OOS 不是真正的 OOS**：grid search 在全周期上选参，报告的 OOS Sharpe 3.0 是数据窥探
2. **三份报告互相打架**：H_eps_reversal / N_eps_dmi / O_eps_mfs_reversal 三个"最优"互不一致
3. **H2 概念级轮动完全未验证**：概念代码 BK vs .TI 零交集 + 无 PIT 快照
4. **回撤 -51.6% 无法实盘**：全周期最大回撤太大
5. **成本模型理想化**：固定 0.2%/单边 vs 80% 换手率，实盘滑点大概率更高
6. **行业层反转信号是稳健的**：composite_3f IC=-0.114, t=-19.86，这是整个研究中最扎实的发现

本方案针对以上 6 个问题逐一设计工作线。

---

## 1. 基础设施清单（已就绪）

本方案中每个步骤直接调已有设施，不重新实现。

| 设施 | 位置 | 功能 |
|------|------|------|
| `FactorCache` | `analysis_v2.core` | 统一数据入口（因子/行情/估值/行业） |
| `FactorEval` | `analysis_v2.evaluation.unified` | IC/IR/分组收益/significance |
| `WalkForwardConfig` / `PurgedWalkForwardConfig` | `analysis_v2.backtesting.walk_forward` | expanding + purge 窗口 |
| `WalkForwardRunnerV2` | `analysis_v2.backtesting.walk_forward_v2` | regime-aware walk-forward |
| `IndustryRotationV1` | `analysis_v2.strategies.industry_rotation` | 已冻结策略（protocol 接口，158 行） |
| `estimate_market_impact` / `almgren_chriss_impact_bps` / `compute_turnover_cost` / `estimate_capacity` | `analysis_v2.backtesting.market_impact` | 冲击成本 5 函数 |
| `risk_overlay` / `apply_drawdown_stop` / `apply_volatility_target` / `apply_sector_cap` / `RiskParams` | `analysis_v2.backtesting.risk_drawdown` | 三层风控，完整实现 |
| `_shared_backtest.py` | `scripts/research/_shared_backtest.py` | `load_market` / `safe_get` / `rank_pct` / `build_weighted_composite` |

**已有测试**：
- `tests/strategies/test_industry_rotation_new.py`（8 个用例）
- `tests/backtesting/test_market_impact_new.py`（4 个 class，17 个用例）
- `tests/backtesting/test_risk_drawdown_new.py`（6 个 class，15+ 个用例）

---

## 2. 工作流总览

| ID | 工作线 | 优先级 | 工作量 | 核心产出 | 前置 |
|:--:|--------|:------:|--------|----------|------|
| W1 | True Walk-Forward 复核 | **P0** | 2 天 | 无数据窥探的 OOS 绩效 + 参数稳定性评估 | — |
| W2 | 策略锁定 & 配置冻结 | **P0** | 0.5 天 | 单一策略 YAML 配置 + OOS 基线回归锁 | W1 |
| W3 | 现实成本 + 流动性压力测试 | P1 | 1.5 天 | Almgren-Chriss 成本曲线 + AUM 容量上限 | W2 |
| W4 | 回撤控制层覆盖 | P1 | 1.5 天 | 三层风控叠加 + 5 变种对比 + MDD 目标 | W2 |
| W5 | H2 概念级数据基础设施 | P2 | 5 天 | 概念 PIT 快照 + 概念级轮动可行性 | — |
| W6 | 量化+基本面混合框架 | P3 | 1 天 | 设计文档 + 接口定义代码 | W1/W3/W4 结论 |

### 依赖图

```
W1 (Walk-Forward) ──→ W2 (策略锁定)
                          │
             ┌────────────┼────────────┐
             v            v            v
        W3 (成本)    W4 (回撤)    W6 (混合)
                                       │
                                  W5 (概念数据)
```

W5 与 W1-W4 并行。W6 设计阶段与 W3/W4 并行，实现阶段（如果 W1 显示个股层失效）排在 W1 结论后。

---

## 3. W1: True Walk-Forward 复核（P0，2 天）

### 3.1 问题诊断

`01_industry_rotation_v2.py` 的 grid search 逻辑：

```
for N in [2,3,4]:          # 行业数
  for K in [5,10,15]:      # 每行业选股数
    for R in [5,10,20]:    # 调仓频率
      for w in [0.3,0.5,0.7]: # EPS权重
        sharpe = backtest(全周期 2020-2026)
        # ↑ 参数选择过程见过 OOS 数据

best = argmax(sharpe)
report(best 在 OOS 2025-2026 的表现)  # 循环论证，OOS Sharpe 3.0 不可信
```

正确流程：

1. 只用 IS（train）数据选参数
2. 固定参数，在从未见过的 OOS（test）数据上测**一次**
3. 如果要调参，必须基于 OOS 表现回头调整 IS 选择逻辑——这在新一轮 OOS 数据上再测

### 3.2 已有资产

[`scripts/research/industry_rotation_walkforward.py`](/Users/fengzhi/Downloads/git2/analysis_v2/scripts/research/industry_rotation_walkforward.py)（509 行）已实现：

| 函数 | 功能 |
|------|------|
| `expanding_windows()` | 生成 expanding window 列表（含 purge gap） |
| `grid_search_in_window()` | 在单窗口 **train 上** 网格搜索，返回 best_params |
| `run_walkforward()` | 循环 9 个窗口，每窗 train 选参 + test 评估 |
| `analyze_walkforward()` | 汇总：avg_oos_sharpe / 稳定性 / 参数一致性 |
| `write_wf_report()` | 写三件套（result.json / report.md / manifest.json） |

**当前状态**：脚本存在但尚未端到端跑通验证。

### 3.3 Step 1.1：审查并修复 walkforward 脚本（0.5 天）

**审查清单**：

1. **train/test 隔离**：确认 `grid_search_in_window()` 的 `backtest_strategy()` 调用只使用 train 窗口日期。
2. **Purge gap 长度**：当前为 5 天。DMI 因子用 14 日滚动窗口，EPS 用 90 日 ffill——5 天 purge 可能不够。**修改为 10 个交易日**。
3. **dmi 因子名匹配**：`dmi` 是 `01_industry_rotation_v2.py` 内建因子，不是 `FactorCache` 预存因子。确认调用路径上正确传递。
4. **参数搜索范围**：N∈[2,3,4], K∈[5,10], R∈[5,10,20], w_eps∈[0.3,0.5,0.7]，共 54 组合/窗口 × 9 窗口 = 486 次回测，~80 分钟。不扩大网格。
5. **窗口配置**：expanding，初始 train 24 个月，每窗 test 6 个月，共约 9 个窗口。如果数据覆盖不够 9 窗，自动减少。

### 3.4 Step 1.2：运行（0.5 天）

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv run python3 scripts/research/industry_rotation_walkforward.py
```

输出到 `data_cache/temp/research/industry_wf_<ts>/`，含三件套。

### 3.5 Step 1.3：分析 & 决策（1 天）

审查 `result.json` 的 `summary` 对象：

| 指标 | 含义 | 通过标准 |
|------|------|---------|
| `avg_oos_sharpe` | 9 个 test 窗口的均值 | > 0.5 |
| `oos_sharpe_std` | 窗口间标准差 | 越小越好（参考：< avg 的 60%） |
| `stability_score` | OOS Sharpe > 0 的窗口比例 | > 70% |
| `params_mode` | 各窗口最优参数的最频值 | 单一 variant + 单组 params 占主导 |

**决策矩阵**：

| avg_oos_sharpe | stability | 结论 | 下一步 |
|:---:|:---:|------|------|
| > 1.0 | > 80% | 策略稳健 | W2 锁定，不调参 |
| 0.5 ~ 1.0 | > 70% | 策略有效但波动 | W2 锁定 + W4 风控优先 |
| 0.3 ~ 0.5 | 50-70% | 边际有效 | 考虑 regime 条件化 |
| < 0.3 | 任意 | 个股层不够稳健 | **Plan B**：纯行业 ETF 轮动 |

**Plan B 触发条件**：如果 W1 显示个股层不稳定但行业层 IC 仍然显著（composite_3f t-stat > 10），策略退化为只输出行业权重，通过行业 ETF 执行——volume/cost 问题也一并解决。

---

## 4. W2: 策略锁定 & 配置冻结（P0，0.5 天）

### 4.1 前提

W1 通过，avg_oos_sharpe > 0.5。

### 4.2 Step 2.1：确认最终策略

W1 的 `analyze_walkforward()` 输出最优 variant + params。假设仍是 N_eps_dmi：

```
variant: N_eps_dmi
params: N=4, K=5, R=10, w_eps=0.5
```

### 4.3 Step 2.2：更新 IndustryRotationV1 类值

**文件**：[`analysis_v2/strategies/industry_rotation.py`](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/strategies/industry_rotation.py)（158 行）

当前已冻结：
```python
N_INDUSTRIES: int = 4
K_STOCKS_PER_INDUSTRY: int = 5
REBAL_DAYS: int = 10
W_EPS: float = 0.5
```

如果 W1 输出不同参数，更新这些常量。**W2 完成后不再修改**——后续任何调参必须经过新的 walk-forward 周期。

### 4.4 Step 2.3：注册到策略注册表

**文件**：`analysis_v2/strategies/registry.py`

确认 `IndustryRotationV1` 已在 registry 中注册（检查 name="industry_rotation_v1" 是否在可用策略列表中）。

### 4.5 Step 2.4：锁定 OOS 基线测试

**文件**：[`tests/strategies/test_industry_rotation_new.py`](/Users/fengzhi/Downloads/git2/analysis_v2/tests/strategies/test_industry_rotation_new.py)

参照 `test_composite_factor.py` 的 `TestOOSPerformanceBaseline` 模式，新增：

```python
class TestIndustryRotationOOSBaseline:
    """Lock OOS performance from W1 walk-forward (2026-07-13).

    These values are the 9-window average from true walk-forward.
    If future changes cause regression >20%, the test fails.
    """

    # Replaced with W1 actual values after walkforward completes
    BASELINE_OOS_SHARPE = 0.85
    BASELINE_OOS_ANNUAL_RETURN = 0.18
    BASELINE_OOS_MAX_DRAWDOWN = -0.30

    def test_oos_sharpe_within_tolerance(self): ...
```

运行：`uv run pytest tests/strategies/test_industry_rotation_new.py -v --no-cov`

---

## 5. W3: 现实成本 & 流动性压力测试（P1，1.5 天）

### 5.1 问题

原回测用固定 0.2%/单边。真实冲击成本随交易规模非线性增长——Almgren-Chriss 模型中，冲击 ∝ sqrt(参与率) × 波动率。策略 20-30 只持仓、80% 换手率下，固定成本模型大概率低估了实盘成本。

### 5.2 已有资产

[`analysis_v2/backtesting/market_impact.py`](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/backtesting/market_impact.py) 的函数及测试全部就绪：

| 函数 | 公式 |
|------|------|
| `estimate_market_impact(trade_value, adv, vol)` | sqrt-T rule: vol/sqrt(252) × sqrt(participation) |
| `almgren_chriss_impact_bps(trade_value, adv, vol, eta, gamma)` | 永久冲击 η×σ + 临时冲击 γ×σ×(Q/VT)^(3/5) |
| `compute_turnover_cost(w_before, w_after, prices, adv20, vol, aum)` | 完整调仓：对每只股算买入/卖出冲击后加总 |

### 5.3 Step 3.1：编写压力测试脚本（1 天）

**新建**：`scripts/research/industry_cost_stress_test.py`

核心逻辑：

```python
from analysis_v2.backtesting.market_impact import compute_turnover_cost

# 在每个 rebalance 日，用 Almgren-Chriss 模型替代固定 0.2%
for date in rebal_dates:
    w_before = prev_weights
    w_after = strategy.generate(factors, close, date)
    cost = compute_turnover_cost(
        w_before, w_after, close.loc[date],
        adv20.loc[date], vol20.loc[date], aum
    )
    nav *= (1 + portfolio_return - cost)
```

5 个 AUM 场景：
- S1: 100 万（个人投资者）
- S2: 500 万（小型产品）
- S3: 2000 万（中型产品）
- S4: 1 亿（机构）
- S5: 高滑点（eta × 2，模拟流动性差的月份）

输出：
- 每个 AUM 级别的全周期 Sharpe（含 Almgren-Chriss 滑点）
- 平均单边冲击成本（bps）
- 冲击成本占收益比

### 5.4 Step 3.2：容量评估报告（0.5 天）

Sweep AUM 从 50 万到 5 亿（10 个点），用 `estimate_capacity()` 估算容量上限（Sharpe 相对 baseline 衰减 < 30% 的最大 AUM）。输出到 `data_cache/temp/research/cost_stress_<ts>/`。

---

## 6. W4: 回撤控制层覆盖（P1，1.5 天）

### 6.1 问题

2014-2026 全区间 MDD -51.6%，无法实盘。当前策略满仓轮动，不做现金管理——熊市里所有行业都跌时仍然满仓硬扛。解决方案：在因子层之外叠加三层仓位管理，不修改因子信号。

### 6.2 已有资产

[`analysis_v2/backtesting/risk_drawdown.py`](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/backtesting/risk_drawdown.py) 的三层风控全部实现且有测试：

| 层 | 函数 | 逻辑 |
|:--:|------|------|
| L1 | `apply_drawdown_stop(weights, nav, params)` | 回撤 > 25% → 空仓；回撤 > 15% → 半仓 |
| L2 | `apply_volatility_target(weights, returns, params)` | 当前 vol > target → scale down；低 vol 保持满仓 |
| L3 | `apply_sector_cap(weights, sectors, params)` | 单行业 > 40% → 压缩到 40% |
| — | `risk_overlay(weights, nav, returns, sectors, layers)` | 综合叠加，可选择性启停 |

参数默认值（`RiskParams`）：
```python
max_drawdown_exit=0.25       # -25% 空仓
max_sector_exposure=0.40      # 单行业 ≤ 40%
volatility_target=0.20        # 对标中证 500 长期波动率
```

### 6.3 Step 4.1：编写风控集成脚本（0.5 天）

**新建**：`scripts/research/industry_risk_overlay_test.py`

在 W2 锁定的回测函数中，每个 rebalance 日之后调用 `risk_overlay`：

```python
from analysis_v2.backtesting.risk_drawdown import risk_overlay, RiskParams

params = RiskParams()
adj_weights, position = risk_overlay(
    raw_weights, nav_series, returns_series, industry_map,
    layers=(True, True, True)  # 三层全开; (True,False,False) = 仅止损; etc.
)
```

跑 5 个变种对比：

| 变种 | L1 | L2 | L3 | 目的 |
|------|:--:|:--:|:--:|------|
| Baseline | — | — | — | W2 锁定结果复现 |
| 仅止损 | Y | — | — | 回撤止损独立效果 |
| 仅波动率 | — | Y | — | 波动率缩放对 Sharpe 的影响 |
| 仅集中度 | — | — | Y | 行业集中约束的成本 |
| 全开 | Y | Y | Y | 综合效果 |

### 6.4 Step 4.2：分析报告（0.5 天）

重点回答：
- MDD 从 -51.6% 降到多少？（目标 < -35%）
- Sharpe 衰减多少？（目标 < 0.2）
- L1 止损是否导致"反复止损 → 踏空反弹"？（看触发频率 + 恢复时间序列）
- L2 波动率目标在 2015 股灾 vs 2022 成长杀 vs 2024-2026 慢牛的表现差异
- L3 集中度约束对 2023 AI 行情的限制（半导体单一行业占比可能很高）

**参数规则**：W4 不调因子层参数（N/K/R/w_eps 已锁定）。风控参数允许多做 1 轮 sensitivity check（3 值试），但**不做 grid search**——风控参数是"风险偏好"不是"alpha 捕捉"，避免过拟合。

### 6.5 Step 4.3：更新 IndustryRotationV1（0.5 天）

当前 `IndustryRotationV1` 已有风控参数占位（`MAX_DRAWDOWN_EXIT` / `VOLATILITY_TARGET` / `MAX_SECTOR_EXPOSURE`）但 `generate()` 中尚未调用。接入 `risk_overlay` 调用，使得策略类内部自带风控。

---

## 7. W5: H2 概念级数据基础设施（P2，5 天）

### 7.1 问题

- 概念代码体系不匹配：`concept_list`（BK 代码，486 个）与 `concept_member`（.TI 代码，1324 个）**零交集**
- 无 PIT 快照：`concept_member` 只有 2026-07-08 一个 fetch_date 分区，`include_date` 全 NaT
- 无法知道 2018 年的"液冷概念"包含哪些股票，也无法跟踪成分股变更

### 7.2 Step 5.1：统一概念代码体系（1 天）

**新建**：`scripts/data/build_concept_mapping.py`

从东方财富（AKShare 底层源）重新拉取：

```python
import akshare as ak

# 概念列表（东方财富行情中心，BK 代码）
concepts = ak.stock_board_concept_name_em()  # ~400 个概念

# 逐概念拉成分股
members = {}
for bk_code in concepts["code"]:
    try:
        df = ak.stock_board_concept_cons_em(symbol=bk_code)
        members[bk_code] = df[["code", "name"]]
    except Exception:
        continue
```

输出到 `data_cache/market_data/meta/concept_unified/concept_members.parquet`。

### 7.3 Step 5.2：构建概念 PIT 快照（2 天）

核心难点：东方财富 API 只返回**当前**成分股，不提供历史快照。

**首选方案**：tushare `concept_detail` 接口

```python
import tushare as ts
pro = ts.pro_api(token)
detail = pro.concept_detail(trade_date='20180331')  # 如果可用
```

如果可用：按季度拉取 2014-2026（~50 个季度），~250K rows，完全可控。

**降级方案**（tushare 不可用时）：接受单一快照 + 概念成立日期截断

```python
# concept_founding.csv 从东方财富概念页面手动整理
# fields: bk_code, bk_name, founding_date

def load_concept_pit(date: str) -> pd.DataFrame:
    all_members = pd.read_parquet("concept_members.parquet")
    founding = pd.read_csv("concept_founding.csv")
    valid = founding[founding["founding_date"] <= date]["bk_code"]
    return all_members[all_members["bk_code"].isin(valid)]
```

**文件**：`scripts/data/build_concept_pit.py`

输出到 `data_cache/market_data/meta/concept_pit/date=<date>/`（Parquet 分区）。

### 7.4 Step 5.3：概念级轮动回测（1.5 天）

**新建**：`scripts/research/concept_rotation_test.py`

两层嵌套结构：

```
L1: 申万一级行业轮动 (composite_3f) → bottom-3 行业
L2: 概念级子轮动（在选中行业内）
    → 对该行业下概念板块做动量排序
    → 概念动量 = concept_momentum(成分股 close, lookback=5, threshold=0.03)
    → 选 top-2 概念
L3: 概念内选股 → N_eps_dmi
```

概念动量代理因子（不依赖东财概念指数，从成分股层面聚合）：

```python
def concept_momentum(
    concept_members: list[str],
    close: pd.DataFrame,
    lookback: int = 5,
    threshold: float = 0.03,
) -> float:
    """概念板块动量强度：过去 N 天涨幅超阈值的成分股占比."""
    ret = close[concept_members].pct_change(lookback).iloc[-1]
    return (ret > threshold).mean()
```

基准对比：SW L1 轮动 + N_eps_dmi（W2 锁定版）vs SW L1 轮动 → 概念子轮动 → N_eps_dmi。

### 7.5 Step 5.4：决策（0.5 天）

如果概念级能在 2019-2021 半导体行情、2023 AI 行情上显著跑赢基准（OOS Sharpe 差 > 0.1），概念级值得单独推进。否则退回到 W2 锁定的 SW L1 方案，并在报告中标明"H2 已评估，超额不显著"。

---

## 8. W6: 量化+基本面混合框架（P3，1 天）

### 8.1 定位

设计文档 + 接口定义代码。不接实盘。不写完整实现。

### 8.2 设计思路

个股层 DMI/EPS 是统计惯性——"买已强势的"而非"判断出下一个优势企业"。行业层反转信号相对稳健，但行业内选"真正的竞争优势企业"需要基本面判断。两层解耦设计：

```
┌─────────────────────────────────────────┐
│  L1 量化层 (analysis_v2)                   │
│  composite_3f → bottom-4 行业 → 权重建议    │
│  不可覆盖，系统产出                          │
└──────────────┬──────────────────────────┘
               │
               v
┌─────────────────────────────────────────┐
│  L2 个股层（可切换）                        │
│  mode=quant:  N_eps_dmi 自动选股           │
│  mode=human:  人工指定行业→个股（CSV/Excel）  │
│  mode=hybrid: 部分行业 quant，部分 human      │
│                                           │
│  统一风控: W4 risk_overlay 盖在 L2 之上     │
└─────────────────────────────────────────┘
```

### 8.3 接口定义

**输出接口**（行业信号，给人看的）：

```python
# analysis_v2/api/industry_signal.py（新增）

@dataclass
class IndustrySignal:
    date: str
    industry_code: str          # SW L1
    industry_name: str          # 申万行业名
    composite_score: float      # composite_3f（越低=越超跌）
    momentum_60d: float         # 60d Sharpe
    crowding: float             # DAVOL20
    prosperity: float           # netprofit_yoy 行业中位数
    rank: int                   # 1 = 最超跌
    recommended: bool           # 在 bottom-N 中

def generate_industry_signals(date: str) -> list[IndustrySignal]: ...
def export_signals_csv(start: str, end: str, path: str) -> None: ...
```

**输入接口**（人工选股覆盖）：

```python
# analysis_v2/api/human_picks.py（新增）

@dataclass
class HumanStockPick:
    industry_code: str
    symbol: str                 # 000001.SZ
    weight_override: float | None = None
    rationale: str = ""         # 选择理由（记录用）

def load_human_picks(path: str, date: str) -> dict[str, list[HumanStockPick]]: ...
```

**组合构建器**：

```python
# analysis_v2/strategies/hybrid_rotation.py（新增）

def build_hybrid_portfolio(
    date: str,
    industry_signals: list[IndustrySignal],
    human_picks: dict[str, list[HumanStockPick]] | None,
    mode: Literal["quant", "human", "hybrid"] = "hybrid",
) -> pd.Series:  # symbol → weight
    ...
```

### 8.4 为什么先只做设计

W6 的优先级取决于 W1 结论：
- W1 通过（avg_oos_sharpe > 0.5）→ 量化选股本身稳定，人工层是锦上添花，P3 不变
- W1 不通过 → 个股层不可靠，人工选股成为刚需，W6 升级到 P1，做完整实现

所以 W6 先出设计文档和接口代码（跑通 ruff/mypy + 基础单元测试），等 W1 结论后再决定优先级。

---

## 9. 实施时间线

```
Day 1-2  (W1): Walk-Forward 复核
  Day 1:      审查 + 修复 walkforward 脚本（purge gap 10d）
  Day 2:      运行（~80 min），分析结果，决策通过/不通过/Plan B

Day 3    (W2): 策略锁定（W1 通过后）
  半天:      更新 IndustryRotationV1 常量 + registry + OOS 基线 test

Day 4-5  (W3): 成本 & 流动性
  Day 4:     编写 industry_cost_stress_test.py + 5 AUM 场景运行
  Day 5:     容量曲线 + 报告

Day 6-7  (W4): 回撤控制层
  Day 6:     编写 industry_risk_overlay_test.py + 5 变种运行
  Day 7:     分析 + 更新 IndustryRotationV1.generate()

Day 8-12 (W5): H2 概念级（可与 W1-W4 并行）
  Day 8:     统一概念代码体系（AKShare 拉取）
  Day 9-10:  PIT 快照构建（选方案 A/B）
  Day 11:    概念级轮动回测
  Day 12:    决策报告

Day 13   (W6): 混合框架设计 + 接口代码 + 单元测试
```

W5 不需要等 W1-W4 完成——数据工程和策略复核是独立的，可以并行推进。

---

## 10. 成功标准

| 里程碑 | 标准 | 验证方式 |
|--------|------|---------|
| W1 通过 | avg_oos_sharpe > 0.5, stability > 70% | `result.json` summary |
| W2 完成 | 策略注册 + 基线 test 通过（不依赖 external data） | `pytest tests/strategies/test_industry_rotation_new.py -v --no-cov` |
| W3 通过 | 500 万 AUM 下 Sharpe 衰减 < 30% | 衰减曲线 ≥ 0.7 × baseline |
| W4 通过 | MDD < -35%, Sharpe 衰减 < 0.2 | 5 变种对比表 |
| W5 通过 | 概念级 OOS Sharpe 超额 > 0.1 vs 基准 | 2023-2026 AI 行情对比 |
| W6 完成 | 设计文档 + 3 个新文件通过 ruff/mypy + 单元测试 | CI pass |

### 10.1 最终目标

一套**参数锁定、OOS 验证通过、成本现实、回撤可控**的行业轮动策略。附带：
- Plan B（纯行业 ETF 轮动，W1 不通过时激活）
- 概念级扩展路径（W5 通过后可选接入）
- 混合框架接口（W6 设计完成后可选实现人工选股层）

### 10.2 不做的事情

- **不重新做 IC 评估**：Phase 1 composite_3f IC=-0.114 / t=-19.86 已确认
- **不重新比较 H/N/O 三个 variant**：对比已完成，W1 锁定一个
- **不在 W1-W4 完成前接实盘**：没有 OOS 验证和压力测试的策略不碰实盘
- **不重新拉取全量行情数据**：已有数据缓存不重建
- **不在 W1 通过前做 W2-W6 的参数/策略修改**：先验证，再锁定，再覆盖

---

*前置研究：Phase 1-4（`00_research_plan.md` ~ `04_final_report.md`）*
*已有方案参考：`05_followup_technical_plan.md`（2026-07-13，设计稿）*
