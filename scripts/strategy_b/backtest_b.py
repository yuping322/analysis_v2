#!/usr/bin/env python3
"""
Strategy B — 独立回测脚本

直接从 strategy_b/factors_cache/ 加载数据, 支持多策略 × 多期间回测.

用法:
  uv run python scripts/strategy_a/strategy_b/backtest_b.py --list-strategies
  uv run python scripts/strategy_a/strategy_b/backtest_b.py --strategy S3_XaRisk --rebalance 10d
  uv run python scripts/strategy_a/strategy_b/backtest_b.py --all --json
"""

import warnings

warnings.warn(
    "scripts/strategy_b/backtest_b.py is deprecated. "
    "Use analysis_v2.ml.platform.components.backtest.long_only.LongOnlyBacktest instead.",
    DeprecationWarning,
    stacklevel=2,
)

from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FACTOR_DIR = Path(__file__).resolve().parent / "factors_cache"


# ── Strategies ────────────────────────────────────────────────────────────────

STRATEGIES = {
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
    "S7_CorrOnly": {"corr_c10_only": 1.0},
    "S8_CorrVol60": {"corr_c10_vol60": 1.0},
    "S9_LLR": {"llr_low_corr_amt": 1.0},
    "S10_V34a": {"v34a_simple": 1.0},
}
STRATEGY_NAMES = sorted(STRATEGIES.keys())


# ── Data Loading ──────────────────────────────────────────────────────────────


def load_factors():
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    factor_names = [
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
    for name in factor_names:
        fp = FACTOR_DIR / f"{name}.parquet"
        if fp.exists():
            factors[name] = pd.read_parquet(fp).sort_index()
    return close, factors


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


# ── Backtest Engine ──────────────────────────────────────────────────────────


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


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    mask = pd.Series(False, index=index)
    if freq == "5d":
        mask.iloc[::5] = True
    elif freq == "10d":
        mask.iloc[::10] = True
    elif freq == "20d":
        mask.iloc[::20] = True
    elif freq == "weekly":
        mask = pd.Series(index.weekday == 4, index=index)
        if not mask.any():
            week = pd.Series(index).dt.isocalendar().week.values
            mask = pd.Series(week != np.roll(week, 1), index=index)
    elif freq == "monthly":
        month = pd.Series(index).dt.to_period("M").values
        mask = pd.Series(month != np.roll(month, 1), index=index)
    else:
        mask = pd.Series(True, index=index)
    return mask


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "10d",
    cost_bp: float = 0.8,
) -> BTResult:
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    w = w.shift(1).fillna(0.0)
    mask = _rebalance_mask(w.index, rebalance)
    w = w.where(mask, np.nan, axis=0).ffill().fillna(0.0)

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

    return BTResult(
        total_return=tr,
        annual_return=ar,
        sharpe_ratio=sr,
        max_drawdown=mdd,
        calmar_ratio=cr,
        win_rate=wr,
        total_trades=len(w.index),
        n_days=days,
        total_cost=float(cost.sum()),
    )


def build_composite(factors, weights, close):
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    return comp.reindex(index=close.index)


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Strategy B 独立回测")
    parser.add_argument(
        "--strategy",
        type=str,
        default="S3_XaRisk",
        choices=STRATEGY_NAMES,
        help="策略名称",
    )
    parser.add_argument("--from", dest="start", type=str, default="2024-01-01")
    parser.add_argument("--to", dest="end", type=str, default="2026-06-30")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--rebalance",
        type=str,
        default="10d",
        choices=["5d", "10d", "20d", "weekly", "monthly"],
    )
    parser.add_argument("--cost", type=float, default=0.8)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--list-strategies", action="store_true")
    args = parser.parse_args()

    if args.list_strategies:
        print("Available strategies:")
        for name, weights in sorted(STRATEGIES.items()):
            ws = ", ".join(f"{k}: {v * 100:.0f}%" for k, v in weights.items())
            print(f"  {name:30s} {ws}")
        return 0

    if not FACTOR_DIR.exists():
        print(f"ERROR: Factor cache not found at {FACTOR_DIR}", file=sys.stderr)
        return 1

    t0 = time.time()
    close, factors = load_factors()
    print(
        f"Loaded: close{close.shape}, {len(factors)} factors ({time.time() - t0:.1f}s)"
    )

    if args.all:
        periods = [
            ("2024全年", "2024-01-01", "2024-12-31"),
            ("2025H1", "2025-01-01", "2025-06-30"),
            ("2025H2", "2025-07-01", "2025-12-31"),
            ("2026H1", "2026-01-01", "2026-06-30"),
        ]
        results = {}
        for sname in sorted(STRATEGIES.keys()):
            weights = STRATEGIES[sname]
            comp = build_composite(factors, weights, close)
            row = {}
            for plabel, ps, pe in periods:
                r = run_bt(
                    close.loc[ps:pe],
                    comp.loc[ps:pe],
                    top_k=args.top_k,
                    rebalance=args.rebalance,
                    cost_bp=args.cost,
                )
                row[plabel] = {
                    "ret": f"{r.total_return * 100:.1f}%",
                    "sharpe": f"{r.sharpe_ratio:.2f}",
                    "mdd": f"{r.max_drawdown * 100:.1f}%",
                }
            results[sname] = row

        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            print(
                f"\n{'Strategy':30s} {'2024全年':>18s} {'2025H1':>18s} {'2025H2':>18s} {'2026H1':>18s}"
            )
            print("-" * 102)
            for sname in sorted(STRATEGIES.keys()):
                r = results[sname]
                parts = [
                    f"{r[p]['ret']}/{r[p]['sharpe']}"
                    for p in ["2024全年", "2025H1", "2025H2", "2026H1"]
                ]
                print(f"  {sname:28s} {'  '.join(f'{x:>15s}' for x in parts)}")
    else:
        weights = STRATEGIES[args.strategy]
        comp = build_composite(factors, weights, close)
        r = run_bt(
            close.loc[args.start : args.end],
            comp.loc[args.start : args.end],
            top_k=args.top_k,
            rebalance=args.rebalance,
            cost_bp=args.cost,
        )

        if args.json:
            print(
                json.dumps(
                    {
                        "strategy": args.strategy,
                        "period": f"{args.start}_{args.end}",
                        "total_return": r.total_return,
                        "annual_return": r.annual_return,
                        "sharpe_ratio": r.sharpe_ratio,
                        "max_drawdown": r.max_drawdown,
                        "calmar_ratio": r.calmar_ratio,
                        "win_rate": r.win_rate,
                        "n_days": r.n_days,
                        "total_cost": r.total_cost,
                    },
                    indent=2,
                )
            )
        else:
            print(f"\n=== {args.strategy} Backtest ({args.start} ~ {args.end}) ===\n")
            print(f"  Total Return:    {r.total_return * 100:.2f}%")
            print(f"  Annual Return:   {r.annual_return * 100:.2f}%")
            print(f"  Sharpe Ratio:    {r.sharpe_ratio:.2f}")
            print(f"  Max Drawdown:    {r.max_drawdown * 100:.1f}%")
            print(f"  Calmar Ratio:    {r.calmar_ratio:.2f}")
            print(f"  Win Rate:        {r.win_rate * 100:.1f}%")
            print(f"  Trading Days:    {r.n_days}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
