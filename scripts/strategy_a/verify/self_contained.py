#!/usr/bin/env python3
"""
Self-contained Strategy A verification — no analysis_v2 dependencies.

Computes:
  1. Cross-period IC for all baseline factors
  2. Cross-period backtest for all baseline strategies
  3. Random portfolio bootstrap for statistical significance

This is the independent reference; cross-check against:
  verify/bridge_official.py   (official module cross-validation)
  src/run_comprehensive_official.py  (official pipeline)

Usage:
  uv run python scripts/strategy_a/verify/self_contained.py
  uv run python scripts/strategy_a/verify/self_contained.py --top-k 50
"""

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

_SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))
import src.strategy_definitions as sd
from lib.common import BT_PERIODS, build_composite
from lib.common import load_factors_baseline as load_factors

# ── Simplified backtest result ────────────────────────────────────────────────


@dataclass
class _BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0


def _run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
) -> _BTResult:
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return _BTResult()
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)
    w = w.shift(1).fillna(0.0)
    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (rets * w.shift(1).fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = gross - turnover * 0.0008
    eq = (1.0 + net).cumprod()
    if len(net) < 2:
        return _BTResult()
    yr = len(net) / 252.0
    tr = float(eq.iloc[-1]) - 1.0
    ar = float((1.0 + tr) ** (1.0 / yr) - 1.0) if tr > -1 else -1.0
    dd = float((eq / eq.cummax() - 1.0).min())
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 1e-12 else 0.0
    wr = float((net > 0).mean())
    return _BTResult(
        total_return=tr,
        annual_return=ar,
        sharpe_ratio=sr,
        max_drawdown=dd,
        win_rate=wr,
        total_trades=int((turnover > 1e-12).sum()),
    )


def rank_ic(factor_v: pd.Series, forward_v: pd.Series, min_n: int = 30) -> float | None:
    valid = factor_v.notna() & forward_v.notna()
    if valid.sum() < min_n:
        return None
    return float(factor_v[valid].corr(forward_v[valid], method="spearman"))


def periodic_ic(factors: dict[str, pd.DataFrame], rets: pd.DataFrame) -> None:
    print("\n── IC 分析 ──\n")
    ic_periods = [
        ("2024全年", "2024-01-01", "2024-12-31"),
        ("2025H1", "2025-01-01", "2025-06-30"),
        ("2025H2", "2025-07-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
    ]
    header = f"{'因子':28s}" + "".join(f"{p[0]:>14s}" for p in ic_periods)
    print(header)
    print("-" * 84)
    for fname, fp in factors.items():
        vals = []
        for _, pstart, pend in ic_periods:
            fa = fp.loc[pstart:pend].stack()
            ra = rets.loc[pstart:pend].stack()
            common_idx = fa.index.intersection(ra.index)
            ic_v = rank_ic(fa.reindex(common_idx), ra.reindex(common_idx), min_n=100)
            vals.append(f"{ic_v:+.4f}" if ic_v is not None else "   N/A")
        print(f"{fname:26s}: " + "  ".join(vals))


def periodic_bt(close: pd.DataFrame, factors: dict[str, pd.DataFrame]) -> None:
    strategies = {
        "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
        "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
        "S1_YoyOnly": {"yoy_eps_q": 1.0},
        "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
        "S3_LiqOnly": {"liquidity_amihud": 1.0},
        "S4_DefOnly": {"defense_profitability": 1.0},
        "S5_DimOnly": {"dim_quality": 1.0},
        "S6_FlowOnly": {"flow_net_mom_20": 1.0},
        "S12_StrategyA": {
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        },
    }
    print("\n── 回测结果 (Top-30 周调仓) ──\n")
    header = f"{'策略':28s}" + "".join(f"{p[0]:>14s}" for p in BT_PERIODS)
    print(header)
    print("-" * 80)
    for sname, sweights in strategies.items():
        comp = build_composite(factors, sweights, close)
        rets = []
        for _, pstart, pend in BT_PERIODS:
            r = _run_bt(close.loc[pstart:pend], comp.loc[pstart:pend])
            rets.append(r.total_return)
        ret_str = "".join(f"{v:>+13.1%}" for v in rets)
        print(f"{sname:26s}: {ret_str}")


def random_benchmark(
    close: pd.DataFrame, comp: pd.DataFrame, start: str, end: str, n: int = 30
) -> dict:
    rng = np.random.default_rng(42)
    random_rets = []
    strategy_ret = _run_bt(close.loc[start:end], comp.loc[start:end]).total_return
    n_stocks = min(30, close.loc[start:end].shape[1])
    for _ in range(n):
        rand_cols = rng.choice(close.loc[start:end].columns, n_stocks, replace=False)
        rand_f = pd.DataFrame(0.5, index=comp.loc[start:end].index, columns=rand_cols)
        r = _run_bt(close.loc[start:end], rand_f).total_return
        random_rets.append(r)
    rand_arr = np.array(random_rets)
    mean, std = float(rand_arr.mean()), float(rand_arr.std())
    z = float((strategy_ret - mean) / std) if std > 1e-12 else 0.0
    return {
        "strategy_return": strategy_ret,
        "random_mean": mean,
        "random_std": std,
        "z_score": z,
        "n_bootstrap": n,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Self-contained Strategy A verification"
    )
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()
    t0 = time.time()

    close, factors = load_factors()
    rets = close.pct_change(fill_method=None).fillna(0.0)

    print(f"close: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")
    for fn, fp in factors.items():
        print(f"  {fn}: {fp.shape}")

    periodic_ic(factors, rets)
    periodic_bt(close, factors)
    results_s12 = random_benchmark(
        close,
        build_composite(factors, sd.ALL_STRATEGIES["S12_StrategyA"].weights, close),
        "2026-01-01",
        "2026-06-30",
    )
    print("\n── 随机对照 S12_StrategyA (2026H1) ──")
    print(
        f"  策略: {results_s12['strategy_return']:+.1%}  随机均值: {results_s12['random_mean']:+.1%}  z={results_s12['z_score']:.2f}"
    )

    out = _SCRIPT_DIR.parent / "results" / "verify_v2_results.json"
    with open(out, "w") as f:
        json.dump(results_s12, f, indent=2)

    print(f"\n  Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
