# growth_score Factor — Technical Specification

**Strategy ID:** JQ558_0064 (A1) + B1-9 (ML Feature)
**JQ Benchmark:** 160.54% ann / Sharpe 4.45 / DD -14.91%
**Core:** `growth_score = rank(np_parent_growth) + rank(revenue_growth) + rank(PEG)`
**Status:** All 3 sub-factors already registered — no new data pipeline needed
**Implementation priority:** **P1** (1-2 weeks for both A1 + B1-9)

---

## 0. Pre-Flight Verification

All three sub-factors for `growth_score` are **already registered** in the live system:

| Factor | File | Category | Status |
|---|---|---|---|
| `np_parent_growth` | `analysis_v2/factors/style_growth.py:57` | growth | ✅ Registered |
| `revenue_growth` | `analysis_v2/factors/style_growth.py:136` | growth | ✅ Registered |
| `PEG` (alias: `市盈率相对盈利增长比率`) | `analysis_v2/factors/financials.py:242` | financial | ✅ Registered |

All three have `compute_batch` implementations with `_ctx` panel support.

**No data dependency gap exists.** This is purely a composite factor registration + strategy implementation task.

---

## 1. Factor Implementation — `growth_score`

### 1.1 Registration Strategy

**Option A (Preferred): Use `CompoundExpressionFactor`**
- Use the existing `CompoundExpressionFactor` in `compound.py:308` which resolves variable references to other registered factors.
- Expression: `rank(np_parent_growth) + rank(revenue_growth) + rank(PEG)`
- This is the idiomatic path — zero new Python code for the factor itself.

**Option B (Fallback): Standalone `FactorBase` subclass**
- Only needed if the expression engine cannot handle rank-based cross-sectional composition (depends on how `rank()` resolves in the expression evaluator).

### 1.2 Option A — Expression Registration

**No file needed.** Add in `analysis_v2/factors/compound.py` or a new `factors/fundamental/growth_score.py`:

```python
# Method 1: Expression registration (preferred — zero boilerplate)
from .base import FactorRegistry

FactorRegistry.register_expression(
    name="growth_score",
    expression="rank(np_parent_growth) + rank(revenue_growth) + rank(PEG)",
    description="等权成长评分 = rank(归母净利润增长率) + rank(营收增长率) + rank(PEG)",
    category="composite",
    aliases=["growth_composite", "JQ558_0064"],
)
```

**Caveat:** The expression evaluator currently operates on per-symbol time series, not cross-sectional panels. `rank()` inside the expression engine applies per-symbol historical rank, not cross-sectional rank. We need to verify this behavior.

### 1.3 Option B — Standalone Factor (If Expression Engine Cannot Do Cross-Sectional Rank)

**File:** `analysis_v2/factors/fundamental/growth_score.py`

```python
"""
成长评分复合因子 growth_score

计算公式（横截面）:
  growth_score = rank_cs(np_parent_growth) + rank_cs(revenue_growth) + rank_cs(PEG)

其中 rank_cs 为每日截面排序（0~1），三因子等权求和。
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from ..base import FactorBase, FactorRegistry
from .._vectorize import get_or_create_ctx, vec_to_wide


@FactorRegistry.register(
    "growth_score",
    aliases=["growth_composite", "JQ558_0064", "成长评分"],
)
class GrowthScoreFactor(FactorBase):
    name = "growth_score"
    category = "composite"
    cross_sectional = True
    phase = 2  # depends on np_parent_growth, revenue_growth, PEG
    description = "等权成长评分 = rank(归母净利润增长率) + rank(营收增长率) + rank(PEG)"
    detail = (
        "数据来源：委托 np_parent_growth、revenue_growth、PEG 三因子计算，"
        "每日横截面 rank 归一化后等权求和。"
        "\n构造/计算方法：\n"
        "1. 获取三因子每日截面值\n"
        "2. 每日期、在截面内 rank(pct=True) 归一化到 [0,1]\n"
        "3. 三因子等权求和\n"
        "4. 最终值域 [0, 3]，越高表示综合成长性越好"
        "\n经济含义：综合衡量公司归母净利润增长、营收增长和估值匹配度的复合成长指标。"
        "\n使用场景：多因子选股模型的成长维度；与量价类因子（prod_*）相关性低，正交性好。"
    )

    depends_on = ["np_parent_growth", "revenue_growth", "PEG"]

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from .._vectorize import get_or_create_ctx, vec_to_wide

        # Step 1: Compute the three sub-factors via shared panel ctx
        ctx = get_or_create_ctx(
            _ctx, symbols, end_date, start_date,
            self.data_source, self.min_history,
            include_financial=True, include_valuation=True,
            **kwargs,
        )

        np_parent = ctx.get_or_compute("np_parent_growth", symbols, end_date, start_date)
        revenue = ctx.get_or_compute("revenue_growth", symbols, end_date, start_date)
        peg = ctx.get_or_compute("PEG", symbols, end_date, start_date)

        # Step 2: Cross-sectional rank normalize each
        def rank_cs(panel: pd.DataFrame) -> pd.DataFrame:
            return panel.rank(axis=1, pct=True).fillna(0.5)

        score = rank_cs(np_parent) + rank_cs(revenue) + rank_cs(peg)

        return vec_to_wide(score, ctx, symbols, start_date, self.name, **kwargs)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute requires cross-sectional data — fallback to batch."""
        raise NotImplementedError(
            "growth_score is cross-sectional; use compute_batch() or FactorCache"
        )
```

### 1.4 Registration in Lazy Loader

Add to `analysis_v2/factors/__init__.py:_LAZY_FACTOR_MODULES`:

```python
"growth_score": ".fundamental.growth_score",
```

Or if using `CompoundExpressionFactor`, no new entry needed — `compound.py` is already loaded.

### 1.5 Factor Registration Summary

| Property | Value |
|---|---|
| Registered name | `growth_score` |
| Aliases | `growth_composite`, `JQ558_0064`, `成长评分` |
| Category | `composite` |
| Phase | `2` (depends on Phase 1 financial factors) |
| cross_sectional | `True` |
| Cache status | Requires pre-computed `np_parent_growth`, `revenue_growth`, `PEG` in Parquet |

---

## 2. Strategy Implementation (A1)

**File:** `analysis_v2/cli_commands/strategy_growth_score.py`

### 2.1 Registration in CLI

`register(subparsers)` hook following `analysis_v2/cli_commands/*.py` convention:

```python
def register(subparsers) -> None:
    parser = subparsers.add_parser("growth-score", help="A1: growth_score 独立策略")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-07-01")
    parser.add_argument("--top-k", type=int, default=50, help="持仓数量")
    parser.add_argument("--rebalance", type=int, default=20, help="调仓周期(交易日)")
    parser.add_argument("--slippage", type=float, default=0.001)
    parser.add_argument("--commission", type=float, default=0.0005)
    parser.add_argument("--universe", default="ALL", help="股票池: HS300/ZZ500/ZZ800/ALL")
    parser.add_argument("--mcap-filter", type=float, default=0.0,
                        help="市值上分位阈值(0=不过滤, 0.5=只留下半)")
    parser.set_defaults(func=_run_growth_score_strategy)
```

### 2.2 Strategy Logic

```python
def _run_growth_score_strategy(args):
    """A1 独立策略: growth_score 取 top-K → 等权持仓."""
    from analysis_v2.api import load_factors, load_market_data
    from analysis_v2.backtesting.engine import BacktestEngine

    # 1. 获取因子面板
    factors = load_factors(dims=["growth_score"], start=args.start, end=args.end)
    # factors["growth_score"] → DataFrame(date × symbol) with score values

    # 2. 可选市值过滤
    score = factors["growth_score"]
    if args.mcap_filter > 0:
        from analysis_v2.api import load_factors as load_multi
        mcap_data = load_multi(dims=["market_cap"], start=args.start, end=args.end)
        mcap_rank = mcap_data["market_cap"].rank(axis=1, pct=True)
        score = score.where(mcap_rank >= args.mcap_filter, 0.0)  # filter out top X%

    # 3. 信号生成: top-K per rebalance date
    def growth_signal_fn(date, current_scores):
        selected = current_scores.nlargest(args.top_k).index
        weights = pd.Series(0.0, index=current_scores.index)
        weights[selected] = 1.0 / args.top_k
        return weights

    # 4. 运行回测
    market_data = load_market_data(start=args.start, end=args.end)
    bt = BacktestEngine(
        signal_fn=growth_signal_fn,
        factor_panel=score,
        close_panel=market_data["close"],
        rebalance_days=args.rebalance,
        slippage=args.slippage,
        commission=args.commission,
        universe=args.universe,
    )
    result = bt.run()
    result.report()
```

### 2.3 Entry/Exit Logic

| Aspect | Rule |
|---|---|
| **Entry** | Every `rebalance_days` (default 20 trading days), select `top_k` stocks with highest `growth_score` |
| **Exit** | All positions closed on rebalance day; no partial exit between rebalances |
| **Position sizing** | Equal weight (`1/top_k`) |
| **Rebalance** | Full turnover each period (no holdover — avoids stale positions) |
| **Cash rule** | April empty (optional, configurable via `--april-empty`) |
| **Stop conditions** | None in base strategy; trailing stop can be layered via B0-3 |

### 2.4 Portfolio Constraints

| Constraint | Default | Configurable? |
|---|---|---|
| Max weight per stock | `1/top_k` (~2% at k=50) | Via `top_k` |
| Min holdings | `top_k` | No |
| Turnover limit | None (full rebalance) | Future: `--max-turnover` |
| Universe filter | ALL stocks | `--universe` |
| Market cap filter | None | `--mcap-filter` |
| Sector cap | None | Future addition |

---

## 3. OOS Validation Harness

### 3.1 Time Periods

| Period | Label | Purpose |
|---|---|---|
| 2018-01 — 2020-12 | Train / Warm | Parameter discovery |
| 2021-01 — 2023-12 | OOS-1 | Primary OOS validation |
| 2024-01 — 2026-07 | OOS-2 | Recent regime test |

### 3.2 Walk-Forward Config

```python
from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig, run_walk_forward

config = PurgedWalkForwardConfig(
    train_window=36,       # 36 months train
    test_window=12,        # 12 months test
    step_size=6,           # 6-month step
    embargo_days=60,       # purge 60d after each train window
    min_train_symbols=200,
)
result = run_walk_forward(strategy_fn, config)
```

### 3.3 Pass/Fail Thresholds

| Metric | Pass | Target |
|---|---|---|
| Sharpe (per OOS period) | > 1.0 | 1.5 |
| Max Drawdown | ≤ -25% | -20% |
| Positive month ratio | ≥ 60% | 65% |
| Calmar ratio | ≥ 0.8 | 1.0 |
| Period consistency (min/max Sharpe) | > 0.5 | > 0.7 |
| Correlation with P6 | ≤ 0.5 | ≤ 0.3 |
| Hit rate (weekly) | — | ≥ 55% |

### 3.4 Sensitivity Tests

| Parameter | Range | Rationale |
|---|---|---|
| `top_k` | {30, 50, 100, 200} | Capacity sensitivity |
| `rebalance_days` | {10, 20, 40} | Turnover sensitivity |
| `slippage` | {0.0, 0.001, 0.003} | Cost sensitivity (JQ used 0!) |
| `mcap_filter` | {0.0, 0.3, 0.5} | Size exposure control |
| `april_empty` | {True, False} | Calendar effect test |

---

## 4. Code Skeleton

### 4.1 Factor Registration (Option B — Standalone)

```
analysis_v2/factors/fundamental/
├── __init__.py              (empty)
├── growth_score.py          (← new file: GrowthScoreFactor class)
```

File at `analysis_v2/factors/fundamental/growth_score.py`:

```python
from __future__ import annotations
import pandas as pd
from ..base import FactorBase, FactorRegistry
from .._vectorize import get_or_create_ctx, vec_to_wide

@FactorRegistry.register("growth_score", aliases=["growth_composite", "JQ558_0064"])
class GrowthScoreFactor(FactorBase):
    name = "growth_score"
    category = "composite"
    cross_sectional = True
    phase = 2
    description = "等权成长评分 = rank(np_parent_growth) + rank(revenue_growth) + rank(PEG)"
    depends_on = ["np_parent_growth", "revenue_growth", "PEG"]

    def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs) -> pd.DataFrame:
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                                self.data_source, self.min_history,
                                include_financial=True, include_valuation=True, **kwargs)
        np_parent   = ctx.get_or_compute("np_parent_growth", symbols, end_date, start_date)
        revenue     = ctx.get_or_compute("revenue_growth", symbols, end_date, start_date)
        peg         = ctx.get_or_compute("PEG", symbols, end_date, start_date)
        score = (np_parent.rank(axis=1, pct=True)
                 + revenue.rank(axis=1, pct=True)
                 + peg.rank(axis=1, pct=True))
        return vec_to_wide(score, ctx, symbols, start_date, self.name, **kwargs)

    def compute(self, symbol, end_date=None, **kwargs):
        raise NotImplementedError("growth_score is cross-sectional; use compute_batch")
```

### 4.2 Strategy Implementation

```
analysis_v2/cli_commands/strategy_growth_score.py  (← new file)
```

```python
from __future__ import annotations
import argparse

def register(subparsers):
    p = subparsers.add_parser("growth-score", help="A1: growth_score 独立alpha策略")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end",   default="2026-07-01")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--rebalance", type=int, default=20)
    p.add_argument("--slippage", type=float, default=0.001)
    p.add_argument("--commission", type=float, default=0.0005)
    p.add_argument("--universe", default="ALL")
    p.add_argument("--mcap-filter", type=float, default=0.0)
    p.set_defaults(func=_run)

def _run(args):
    from analysis_v2.api import load_factors, load_market_data
    from analysis_v2.backtesting.engine import BacktestEngine

    score = load_factors(dims=["growth_score"], start=args.start, end=args.end)["growth_score"]

    market = load_market_data(start=args.start, end=args.end)

    def signal_fn(date, panel):
        if args.mcap_filter > 0:
            mcap = load_factors(dims=["market_cap"], start=str(date.date()), end=str(date.date()))
            rank = mcap["market_cap"].iloc[0].rank(pct=True)
            panel = panel.where(rank >= args.mcap_filter, 0.0)
        top = panel.nlargest(args.top_k).index
        w = pd.Series(0.0, index=panel.index)
        w[top] = 1.0 / args.top_k
        return w

    eng = BacktestEngine(signal_fn, score, market["close"],
                         rebalance_days=args.rebalance,
                         slippage=args.slippage, commission=args.commission,
                         universe=args.universe)
    eng.run().report()
```

---

## 5. Verification Steps

### 5.1 Factor Registration & Computation

```bash
# Check factor is registered
analysis-v2 factor list --json | jq '.[] | select(.name | test("growth"))'

# Batch compute growth_score (requires np_parent_growth, revenue_growth, PEG pre-computed)
analysis-v2 factor factor-batch --categories composite --pool ZZ500

# Or compute all deps first then the composite
analysis-v2 factor factor-batch --categories growth,financial --pool ZZ500
analysis-v2 factor factor-batch --categories composite --pool ZZ500
```

### 5.2 IC Test

```bash
# Quick IC over full period
analysis-v2 eval run --factor growth_score --start 2018-01-01 --end 2026-07-01

# Compare IC vs prod_* factors
analysis-v2 eval run --factor growth_score,prod_market_cap_inv,prod_amt_std --start 2018-01-01
```

### 5.3 Strategy Backtest

```bash
# Baseline A1 strategy
analysis-v2 growth-score --start 2018-01-01 --end 2026-07-01 --top-k 50

# Sensitivity: top-k
analysis-v2 growth-score --top-k 30
analysis-v2 growth-score --top-k 100

# With market cap filter
analysis-v2 growth-score --mcap-filter 0.3
```

### 5.4 Correlation with Existing Factors

```python
from analysis_v2.api import load_factors

factors = load_factors(dims=["growth_score", "market_cap_inv", "amt_std",
                               "vol_std", "momentum_20d", "pb_inv"],
                         start="2018-01-01", end="2026-07-01")

# Cross-sectional rank correlation (daily average)
import numpy as np
corrs = {}
for name, panel in factors.items():
    if name == "growth_score": continue
    daily_corrs = []
    for dt in panel.index:
        common = panel.loc[dt].dropna().index.intersection(
                 factors["growth_score"].loc[dt].dropna().index)
        if len(common) < 30: continue
        c = panel.loc[dt, common].corr(
            factors["growth_score"].loc[dt, common], method="spearman")
        daily_corrs.append(c)
    corrs[name] = np.mean(daily_corrs)

print(pd.Series(corrs).sort_values())
```

---

## 6. Risk Mitigation

### 6.1 Risk Matrix

| Risk | Severity | Probability | Mitigation |
|---|---|---|---|
| Small-cap beta exposure | High | High | `--mcap-filter 0.3` removes top 30% mcap; test both with/without |
| Growth trap (high growth + overvalued) | Medium | Medium | `growth_score` already includes PEG as a value anchor; monitor PEG vs growth deciles in tear sheet |
| JQ benchmark overfitting (sample period 2025-04 to 2026-04) | High | Very High | Three-period OOS 2018-2026 + sensitivity tests per §3.4 |
| Financial data lag (quarterly refresh) | Medium | Medium | `np_parent_growth`/`revenue_growth`/`PEG` are TTM measures — lag is ~45d; strategy should survive stale data |
| Correlation increase with P6 during market stress | Low | Medium | Monitor regime-conditional correlation during drawdown periods |
| IPO/small stock survivorship bias | Medium | High | Backtest uses all stocks, but ensure `backtester` correctly handles delisted stocks |

### 6.2 Growth Trap Detection

Add to tear-sheet output:

```python
def detect_growth_trap(date, growth_scores, pe, pb):
    """Flag stocks with top-quartile growth but top-quartile valuation."""
    g_hi = growth_scores >= growth_scores.quantile(0.75)
    pe_hi = pe >= pe.quantile(0.75)
    pb_hi = pb >= pb.quantile(0.75)
    return (g_hi & (pe_hi | pb_hi)).sum() / growth_scores.notna().sum()
```

### 6.3 Capacity Estimate

| Parameter | Value | Notes |
|---|---|---|
| Typical hold count | 50 | Configurable via `--top-k` |
| Average mcap (top 50) | ~20B CNY | Expected at mcap_filter=0 |
| Single-stock position | 2% | At k=50, equal weight |
| Estimated AUM capacity | 200M-500M CNY | Before significant market impact |
| With mcap_filter=0.3 | 500M-1B CNY | Larger stocks → higher capacity |

### 6.4 Monthly Maintenance

- **Quarterly**: Recompute `np_parent_growth`/`revenue_growth`/`PEG` after each earnings season (Apr, Aug, Oct)
- **Monthly**: Check IC stability via `analysis-v2 eval run --factor growth_score --start (last 3 months)`
- **Rolling**: Monitor correlation with P6 — if >0.5, the orthogonal assumption is violated

---

## 7. Implementation Plan

```mermaid
gantt
    title A1 + B1-9 Implementation
    dateFormat  YYYY-MM-DD
    section Factor
    Implement growth_score (Option B)     :a1, 2026-07-08, 1d
    Register in lazy loader + test        :a2, after a1, 0.5d
    section Strategy
    CLI command + strategy logic           :b1, after a1, 1d
    Backtest engine integration           :b2, after b1, 1d
    OOS validation harness                :b3, after b2, 1d
    section Testing
    Factor IC test over full period       :c1, after a2, 0.5d
    Correlation test with prod_*          :c2, after c1, 0.5d
    3-period OOS backtest                 :c3, after b3, 1d
    Sensitivity analysis                  :c4, after c3, 1d
    section Docs
    Update migration_checklist.md         :d1, after c4, 0.5d
```

**Total estimated effort: 7-8 days (single developer)**

### Day-by-Day Breakdown

| Day | Deliverable | Verification |
|---|---|---|
| 1 | `growth_score` factor registered + lazy loaded | `analysis-v2 factor list \| grep growth` |
| 2 | Factor batch compute test on ZZ500 | Parquet output in `data_cache/factors/growth_score/` |
| 3 | IC test over full period | `analysis-v2 eval run` output |
| 4 | CLI strategy command | `analysis-v2 growth-score --help` |
| 5 | Full 3-period OOS backtest | Report in `data_cache/temp/backtest/` |
| 6 | Sensitivity analysis (top-k, slippage, mcap) | 5+ scenario comparison |
| 7 | Documentation + correlation test with P6 | Final report |

---

## 8. Files Created/Modified

| File | Action | Lines |
|---|---|---|
| `analysis_v2/factors/fundamental/growth_score.py` | **CREATE** | ~80 |
| `analysis_v2/factors/fundamental/__init__.py` | **CREATE** (empty) | ~1 |
| `analysis_v2/factors/__init__.py` | **MODIFY** (add `growth_score` to `_LAZY_FACTOR_MODULES`) | +1 |
| `analysis_v2/cli_commands/strategy_growth_score.py` | **CREATE** | ~80 |
| `analysis_v2/cli_commands/__init__.py` | **MODIFY** (add domain registration) | +2 |

---

## 9. Future Improvements (Not In Scope)

| Enhancement | Rationale | Trigger |
|---|---|---|
| Weight by IC instead of equal | Equal weight is intentionally simple; IC-weighted can be Phase 2 | IC-weighted > 0.05 improvement over equal |
| Add ROE growth as 4th component | JQ558_0064 may include ROE | Validated from original JQ source |
| Sector-neutral variant | Reduces sector concentration risk | Sector concentration > 30% in top-k |
| Kalman smooth individual sub-factors | Reduces whipsaw from quarterly jumps | B1-11 integration |
| February/April earnings season empty | Avoids earnings-driven volatility | A3 CalendarGate integration |
