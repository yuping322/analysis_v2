#!/usr/bin/env python3
"""
Strategy B — 新因子策略 vs 现有 S8/S16 跨期间对比回测

策略说明
────────
使用 rank 排名复合（rank(zscore(f1)) + rank(zscore(f2)) ...），
等权选 Top-K，模拟用户推荐持有期的 5d/10d/20d 调仓。

新因子策略（基于用户优先表）:
  S1_CorrCore:   rank(corr_c10_amt20) × 1.0
  S2_ValStable:  rank(val_pb_amt_corr) × 1.0
  S3_XaRisk:     rank(xa_qvix_mom10_amt_corr) × 1.0
  S4_Composite:  corr(40%) + val(35%) + xa(20%) + llr(5%)
  S5_Quick:      corr(50%) + val_pb_corr(50%)
  S6_Full:       corr(40%) + val(30%) + xa(20%) + v34a(10%)

Baseline 策略（复用 strategy_a 已有因子, CSI1000 子集）:
  S8_GrowthDefense:   yoy_eps_q(60%) + defense_profitability(40%)
  S16_QualityGrowth:  dim_quality(60%) + yoy_eps_q(40%)

调仓: 5d (默认), 10d, 20d (用户推荐持有期)
选股: Top-30, 等权, T+1 延迟, 0.8bp 成本
期间: 2024全年 / 2025H1 / 2025H2 / 2026H1
"""

from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_b/run_compare.py is deprecated. Use analysis_v2.ml.platform.components.strategy.comparison.compare_all instead.",
    DeprecationWarning,
    stacklevel=2,
)


import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FACTOR_B = Path(__file__).resolve().parent / "factors_cache"
FACTOR_A = PROJECT_ROOT / "scripts/strategy_a/factors_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Data Loading ─────────────────────────────────────────────────────────────


def load_factors_b() -> dict[str, pd.DataFrame]:
    """Load new factors from strategy_b factors_cache."""
    names = [
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "val_pb_corr_only",
        "corr_c10_only",
        "corr_c10_vol60",
        "llr_low_corr_amt",
        "v34a_simple",
    ]
    factors = {}
    for n in names:
        f = pd.read_parquet(FACTOR_B / f"{n}.parquet")
        factors[n] = f.sort_index()
    close = pd.read_parquet(FACTOR_B / "close.parquet").sort_index()
    return close, factors


def load_factors_a(
    csi1000_symbols: list[str],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load existing S8/S16 factors and restrict to CSI1000 symbols."""
    close_a = pd.read_parquet(FACTOR_A / "close.parquet").sort_index()
    factors_a = {}
    for name in [
        "yoy_eps_q",
        "defense_profitability",
        "dim_quality",
        "liquidity_amihud",
        "flow_net_mom_20",
    ]:
        f = pd.read_parquet(FACTOR_A / f"{name}.parquet").sort_index()
        factors_a[name] = f
    # Restrict to CSI1000 symbols
    common = sorted(set(close_a.columns) & set(csi1000_symbols))
    print(
        f"[baseline] S8/S16 factors: {len(common)} CSI1000 stocks of {len(close_a.columns)} total"
    )
    close_a = close_a.reindex(columns=common)
    for name in factors_a:
        factors_a[name] = factors_a[name].reindex(columns=common)
    return close_a, factors_a


# ── Backtest Engine ───────────────────────────────────────────────────────────


@dataclass
class BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    n_days: int = 0
    total_cost: float = 0.0
    period_ret: str = ""


BT_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Generate rebalance date mask for given frequency."""
    s = pd.Series(False, index=index)
    if freq == "5d":
        s.iloc[::5] = True
    elif freq == "10d":
        s.iloc[::10] = True
    elif freq == "20d":
        s.iloc[::20] = True
    elif freq == "weekly":
        s = pd.Series(index.weekday == 4, index=index)
        if not s.any():
            week = pd.Series(index).dt.isocalendar().week.values
            s = pd.Series(week != np.roll(week, 1), index=index)
    elif freq == "monthly":
        month = pd.Series(index).dt.to_period("M").values
        s = pd.Series(month != np.roll(month, 1), index=index)
    else:  # daily
        s = pd.Series(True, index=index)
    return s


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "10d",
    cost_bp: float = 0.8,
) -> BTResult:
    """Simplified long-only backtest with T+1 lag and transaction cost."""
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    # Build target weights from factor (top-k equal-weight)
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    # Enforce T+1: weights take effect next day
    w = w.shift(1).fillna(0.0)

    # Apply rebalance schedule
    mask = _rebalance_mask(w.index, rebalance)
    w = w.where(mask, np.nan, axis=0)
    w = w.ffill().fillna(0.0)

    # Run P&L
    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = to * cost_bp * 0.0001
    net = gross - cost
    eq = (1.0 + net).cumprod()

    tr = float(eq.iloc[-1]) - 1.0 if len(eq) > 0 else 0.0
    days = len(net)
    ar = (1.0 + tr) ** (252.0 / max(days, 1)) - 1.0 if days > 0 else 0.0
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) > 0 else 0.0
    cr = ar / abs(mdd) if mdd < 0 else 0.0
    wr = float((net > 0).mean()) if len(net) > 0 else 0.0
    total_cost = float(cost.sum())

    return BTResult(
        total_return=tr,
        annual_return=ar,
        sharpe_ratio=sr,
        max_drawdown=mdd,
        calmar_ratio=cr,
        win_rate=wr,
        total_trades=len(w.index),
        n_days=days,
        total_cost=total_cost,
        period_ret=f"{tr * 100:.1f}%",
    )


# ── Strategies ────────────────────────────────────────────────────────────────


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


def build_composite(
    factors: dict[str, pd.DataFrame], weights: dict[str, float], close: pd.DataFrame
) -> pd.DataFrame:
    """Build composite from factor ranks (pct rank)."""
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    return comp.reindex(index=close.index)


# ── Strategy Definitions ──────────────────────────────────────────────────────

# New factor strategies (from user priority table)
STRAT_NEW = {
    "S1_CorrCore": {"corr_c10_amt20": 1.0},
    "S2_ValStable": {"val_pb_amt_corr": 1.0},
    "S3_XaRisk": {"xa_qvix500_mom10_amt_corr": 1.0},
    "S4_Composite": {
        "corr_c10_amt20": 0.40,
        "val_pb_amt_corr": 0.35,
        "xa_qvix500_mom10_amt_corr": 0.20,
        "llr_low_corr_amt": 0.05,
    },
    "S5_Quick": {"corr_c10_amt20": 0.50, "val_pb_corr_only": 0.50},
    "S6_Full": {
        "corr_c10_amt20": 0.40,
        "val_pb_amt_corr": 0.30,
        "xa_qvix500_mom10_amt_corr": 0.20,
        "v34a_simple": 0.10,
    },
}

# Baseline strategies (from existing strategy_a)
STRAT_BASELINE = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
}


# ── Runner ────────────────────────────────────────────────────────────────────


def backtest_all(
    close: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    strategies: dict[str, dict],
    rebalance: str = "10d",
    top_k: int = 30,
    cost_bp: float = 0.8,
) -> dict:
    """Run backtest for all strategies × periods."""
    results = {}
    for sname, weights in sorted(strategies.items()):
        comp = build_composite(factors, weights, close)
        sres = {}
        for plabel, ps, pe in BT_PERIODS:
            r = run_bt(
                close.loc[ps:pe],
                comp.loc[ps:pe],
                top_k=top_k,
                rebalance=rebalance,
                cost_bp=cost_bp,
            )
            sres[plabel] = {
                "total_return": r.total_return,
                "annual_return": r.annual_return,
                "sharpe_ratio": r.sharpe_ratio,
                "max_drawdown": r.max_drawdown,
                "calmar_ratio": r.calmar_ratio,
                "win_rate": r.win_rate,
                "n_days": r.n_days,
                "total_cost": r.total_cost,
            }
        results[sname] = sres
    return results


def print_summary(all_results: dict, strategies: dict, label: str = ""):
    """Print a summary table."""
    if label:
        print(f"\n  {'─' * 60}")
        print(f"  {label}")
    hdr = f"  {'Strategy':20s}"
    for plabel, _, _ in BT_PERIODS:
        hdr += f" {plabel:>10s}"
    hdr += f" {'Avg (Sharpe)':>13s}"
    print(hdr)
    print(f"  {'-' * 85}")
    for sname in sorted(strategies.keys()):
        sres = all_results.get(sname, {})
        sharps = []
        line = f"  {sname:20s}"
        for plabel, _, _ in BT_PERIODS:
            r = sres.get(plabel, {})
            ret = r.get("annual_return", 0) * 100
            sr = r.get("sharpe_ratio", 0)
            line += f" {ret:>5.1f}%/{sr:>4.2f}"
            sharps.append(sr)
        avg_s = np.mean(sharps) if sharps else 0
        fn = sum(1 for s in sharps if s >= 0)
        line += f"  {avg_s:>5.2f} ({fn}/4)"
        print(line)


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Strategy B — 新因子 vs 现有对比回测")
    parser.add_argument(
        "--rebalance",
        choices=["5d", "10d", "20d", "weekly", "monthly"],
        default="10d",
        help="调仓频率（用户推荐5d/10d/20d）",
    )
    parser.add_argument("--top-k", type=int, default=30, help="选股数量")
    parser.add_argument("--cost", type=float, default=0.8, help="交易成本 (bp)")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    args = parser.parse_args()

    t_global = time.time()
    print("=" * 90)
    print("  Strategy B — 新因子策略 vs 现有 Baseline 对比回测")
    print(
        f"  股票池: CSI1000 | 调仓: {args.rebalance} | Top-{args.top_k} | 成本: {args.cost}bp"
    )
    print("=" * 90)

    # Load strategy_b factors (CSI1000)
    print("\n[load] B factors ...", end=" ", flush=True)
    t0 = time.time()
    close_b, factors_b = load_factors_b()
    print(f"done ({time.time() - t0:.1f}s) {close_b.shape}")

    # Load strategy_a baseline factors, restricted to CSI1000
    print("[load] A baseline factors ...", end=" ", flush=True)
    t0 = time.time()
    close_a, factors_a = load_factors_a(list(close_b.columns))
    print(f"done ({time.time() - t0:.1f}s) {close_a.shape}")

    # Align close panels (use B's close since it's CSI1000)
    close = close_b.sort_index()

    # ── Run new strategies ──
    print("\n>>> New Factor Strategies (CSI1000) <<<")
    results_new = backtest_all(
        close,
        factors_b,
        STRAT_NEW,
        rebalance=args.rebalance,
        top_k=args.top_k,
        cost_bp=args.cost,
    )
    print_summary(results_new, STRAT_NEW, "新因子策略 — CSI1000")

    # ── Run baseline strategies ──
    print("\n>>> Baseline Strategies (CSI1000 subset) <<<")
    results_baseline = backtest_all(
        close,
        factors_a,
        STRAT_BASELINE,
        rebalance=args.rebalance,
        top_k=args.top_k,
        cost_bp=args.cost,
    )
    print_summary(results_baseline, STRAT_BASELINE, "Baseline 策略 — CSI1000")

    # ── Merge and output ──
    all_results = {**results_new, **results_baseline}

    # JSON
    output_path = OUTPUT_DIR / f"comparison_{args.rebalance}_top{args.top_k}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Results saved: {output_path}")

    # ── Final summary comparison ──
    print(f"\n{'=' * 90}")
    print(f"  FINAL COMPARISON — CSI1000, {args.rebalance} rebalance, Top-{args.top_k}")
    print(f"{'=' * 90}")

    all_strats = {**STRAT_NEW, **STRAT_BASELINE}
    print(
        f"\n  {'Strategy':22s} {'2024全年':>12s} {'2025H1':>12s} {'2025H2':>12s} {'2026H1':>12s}  {'AvgSR':>6s}  ALL+?"
    )
    print(f"  {'-' * 90}")
    winners = {"count": 0, "name": ""}
    for sname in sorted(all_strats.keys()):
        sres = all_results.get(sname, {})
        sharps = []
        line = f"  {sname:22s}"
        all_pos = True
        for plabel, _, _ in BT_PERIODS:
            r = sres.get(plabel, {})
            ret = r.get("total_return", 0) * 100
            sr = r.get("sharpe_ratio", 0)
            line += f" {ret:>5.1f}%/{sr:>5.2f}"
            sharps.append(sr)
            if sr <= 0:
                all_pos = False
        avg_sr = np.mean(sharps) if sharps else 0
        line += f"  {avg_sr:>5.2f}  {'✅' if all_pos else '❌'}"
        print(line)

    print(f"\n{'=' * 90}")
    print(f"  Total time: {time.time() - t_global:.1f}s")
    print(f"  Output: {output_path}")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
