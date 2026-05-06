#!/usr/bin/env python3
"""Ensemble backtest — combines stable low-correlation factors into one signal.

Tests: ensemble vs individual factors vs simple baselines across 3 years.

Usage:
    python scripts/mining/ensemble_backtest.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

output_dir = Path("output/ensemble")
output_dir.mkdir(parents=True, exist_ok=True)

# ── The 4 ensemble members from IC stability analysis ───────────────────
ENSEMBLE_MEMBERS = [
    ("abs(natural_log_of_market_cap)", "abs", "natural_log_of_market_cap"),
    ("abs(ps_ratio)", "abs", "ps_ratio"),
    ("sqrt(macd_dif)", "sqrt", "macd_dif"),
    ("log(ema_12)", "log", "ema_12"),
]

BASELINES = [
    ("ma_5", None, "ma_5", "MA5"),
    ("pe_ratio", None, "pe_ratio", "PE"),
    ("rsi_14", None, "rsi_14", "RSI14"),
]


def build_panel(start: str, end: str, symbols: int = 500) -> pd.DataFrame:
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp
    return bfp(start, end, max_symbols=symbols, return_horizon=1,
               winsorize=True, standardize=True)


def compute_expr(transform: str | None, factor: str, panel: pd.DataFrame) -> pd.Series:
    if transform is None:
        return panel[factor]
    safe = {c: panel[c] for c in panel.columns}
    safe.update({
        "np": np, "pd": pd,
        "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "abs": np.abs,
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
    })
    expr = f"{transform}({factor})"
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        return r.replace([np.inf, -np.inf], np.nan) if isinstance(r, pd.Series) else pd.Series(r, index=panel.index)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def quantile_bt(factor_wide: pd.DataFrame, close_wide: pd.DataFrame) -> dict:
    """Quintile long-short backtest, returns metrics."""
    dr = close_wide.pct_change().shift(-1)
    w = pd.DataFrame(0.0, index=factor_wide.index, columns=factor_wide.columns)
    for date in factor_wide.index:
        row = factor_wide.loc[date].dropna()
        if len(row) < 20:
            continue
        n = max(1, len(row) // 5)
        ranked = row.rank()
        top = ranked.nlargest(n).index
        bottom = ranked.nsmallest(n).index
        w.loc[date, top] = 1.0 / n
        w.loc[date, bottom] = -1.0 / n
    ret = (w * dr).sum(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ret) < 10:
        return {}
    tr = float(ret.sum())
    ar = float((1 + tr) ** (252 / len(ret)) - 1) if tr > -1 else -1.0
    sr = float(ar / (ret.std() * np.sqrt(252) + 1e-10))
    cum = (1 + ret).cumprod()
    md = float(((cum / cum.cummax()) - 1).min())
    cr = float(ar / (abs(md) + 1e-10))
    wr = float((ret > 0).mean() * 100)
    return {"total_return": round(tr * 100, 2), "annual_return": round(ar * 100, 2),
            "sharpe": round(sr, 3), "max_drawdown": round(md * 100, 2),
            "win_rate": round(wr, 1), "calmar": round(cr, 2)}


def build_close(symbols: set, start: str, end: str) -> pd.DataFrame:
    import duckdb
    md_base = Path("data_cache/market_data/daily/stock_daily")
    paths = []
    for d in sorted(md_base.iterdir()):
        ds = d.name.replace("date=", "")
        if start[:10] <= ds <= end[:10]:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))
    conn = duckdb.connect()
    pl = ", ".join(f"'{p}'" for p in paths)
    cdf = conn.execute(
        f"SELECT symbol, date, close FROM read_parquet([{pl}], union_by_name=true) WHERE close IS NOT NULL"
    ).fetchdf()
    conn.close()
    cdf["date"] = pd.to_datetime(cdf["date"])
    cp = cdf.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    cp.index = pd.DatetimeIndex(cp.index.values.astype("datetime64[ns]"))
    cp = cp[[c for c in cp.columns if c in symbols]]
    return cp


def print_table(rows: list[dict], cols: list[str]) -> None:
    print(f"  {'Name':<40} {' '.join(f'{c:>8}' for c in cols)}")
    print(f"  {'─'*40} {'─'*len(cols)*9}")
    for r in sorted(rows, key=lambda x: x.get(cols[0], 0) if cols else 0, reverse=True):
        vals = " ".join(f"{str(r.get(c, '')):>8}" for c in cols)
        print(f"  {r.get('name',''):<40} {vals}")


def main():
    t0 = time.time()

    print("=" * 70)
    print("  ENSEMBLE BACKTEST — 3 years (2023-01 → 2025-12)")
    print("=" * 70)
    print(f"\n  Ensemble members: {len(ENSEMBLE_MEMBERS)} stable low-correlation factors")
    for name, tf, f in ENSEMBLE_MEMBERS:
        print(f"    {name}")
    print()

    panel = build_panel("2023-01-01", "2025-12-31", symbols=500)
    symbols = set(panel.index.get_level_values("symbol").unique())
    close = build_close(symbols, "2023-01-01", "2025-12-31")
    close = close[[c for c in close.columns if c in symbols]]

    print(f"  Panel: {panel.shape[0]} rows, {len(symbols)} symbols, "
          f"{panel.index.get_level_values('date').nunique()} dates")
    print(f"  Close: {close.shape}")

    # ── Compute all factor signals ──────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  Computing signals...")
    print(f"{'─'*70}")

    factor_map = {}
    for name, tf, f in ENSEMBLE_MEMBERS:
        series = compute_expr(tf, f, panel)
        fw = series.unstack(level="symbol")
        factor_map[name] = fw
        n_valid = series.dropna().shape[0]
        print(f"  {name:<40} {n_valid:>7} valid values")

    for name, tf, f, desc in BASELINES:
        if f in panel.columns:
            series = panel[f]
        else:
            print(f"  {desc:<40} SKIP (not available)")
            continue
        fw = series.unstack(level="symbol")
        factor_map[desc] = fw
        print(f"  {desc:<40} {fw.notna().sum().sum():>7} valid values")

    # ── Build ensemble signal ──────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  Building ensemble (average rank across members)...")
    print(f"{'─'*70}")

    # Rank each factor cross-sectionally, then average ranks
    rank_sum = None
    n_ensemble = 0
    for name, tf, f in ENSEMBLE_MEMBERS:
        fw = factor_map[name]
        # Rank each date and normalize to [0, 1]
        ranks = fw.rank(axis=1, pct=True)
        if rank_sum is None:
            rank_sum = ranks.copy()
        else:
            rank_sum = rank_sum.add(ranks, fill_value=0)
        n_ensemble += 1
        print(f"  + {name}: daily rank normalized")

    ensemble_signal = rank_sum / n_ensemble
    factor_map["ENSEMBLE"] = ensemble_signal
    print(f"  = ENSEMBLE: average rank of {n_ensemble} factors")

    # ── Run backtests ──────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  Backtesting all factors across 3 years...")
    print(f"{'─'*70}")

    results = []
    for name, fw in sorted(factor_map.items(), key=lambda x: x[0]):
        idx = fw.index.intersection(close.index)
        cols = [c for c in fw.columns if c in close.columns]
        bt = quantile_bt(fw.loc[idx, cols], close.loc[idx, cols])
        if bt:
            bt["name"] = name
            results.append(bt)
            print(f"  {name:<40} Sharpe={bt['sharpe']:<7.3f} 年化={bt['annual_return']:<7.2f}% "
                  f"回撤={bt['max_drawdown']:<7.2f}%")

    # ── Results ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  RESULTS — Sorted by Sharpe")
    print(f"{'='*70}")
    print_table(results, ["sharpe", "annual_return", "max_drawdown", "win_rate", "calmar"])

    # Ensemble vs best individual
    ensemble_res = next((r for r in results if r["name"] == "ENSEMBLE"), {})
    indiv_res = [r for r in results if r["name"] not in ("ENSEMBLE",)]

    if indiv_res:
        best_indiv = max(indiv_res, key=lambda r: r.get("sharpe", 0))
        print(f"\n  {'─'*70}")
        print(f"  ENSEMBLE vs BEST INDIVIDUAL")
        print(f"  {'─'*70}")
        print(f"  {'':<25} {'Sharpe':<10} {'年化%':<10} {'回撤%':<10}")
        print(f"  {'ENSEMBLE':<25} {ensemble_res.get('sharpe', 0):<10.3f} "
              f"{ensemble_res.get('annual_return', 0):<10.2f} {ensemble_res.get('max_drawdown', 0):<10.2f}")
        print(f"  {best_indiv['name']:<25} {best_indiv.get('sharpe', 0):<10.3f} "
              f"{best_indiv.get('annual_return', 0):<10.2f} {best_indiv.get('max_drawdown', 0):<10.2f}")

    # Yearly breakdown for ensemble
    print(f"\n  {'─'*70}")
    print(f"  ENSEMBLE — Yearly Breakdown")
    print(f"  {'─'*70}")

    es = ensemble_signal
    ec = close
    for year in [2023, 2024, 2025]:
        y_start = f"{year}-01-01"
        y_end = f"{year}-12-31"
        idx = es.index.intersection(ec.loc[y_start:y_end].index)
        cols = [c for c in es.columns if c in ec.columns]
        if len(idx) < 20 or not cols:
            continue
        bt = quantile_bt(es.loc[idx, cols], ec.loc[idx, cols])
        if bt:
            print(f"  {year:<5} Sharpe={bt['sharpe']:<7.3f} 年化={bt['annual_return']:<7.2f}% "
                  f"回撤={bt['max_drawdown']:<7.2f}% Calmar={bt['calmar']:<7.2f}")

    # Save
    out = output_dir / "ensemble_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved → {out}")
    print(f"  Time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
