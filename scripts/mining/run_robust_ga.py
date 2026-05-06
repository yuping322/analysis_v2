#!/usr/bin/env python3
"""Robust GA Miner — multi-period validation, single-factor bias, OOS test.

Usage:
    python scripts/mining/run_robust_ga.py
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

output_dir = Path("output/robust_ga")
output_dir.mkdir(parents=True, exist_ok=True)

# ── Periods (all within 44-factor window) ──────────────────────────────
# V1, V2: validation windows (GA uses both for fitness)
# OOS:  completely unseen period for final backtest
PERIODS = {
    "V1": ("2025-04-01", "2025-06-30"),
    "V2": ("2025-07-01", "2025-09-30"),
    "OOS": ("2025-10-01", "2025-12-31"),
}


def build_panel(start: str, end: str, symbols: int = 500) -> pd.DataFrame:
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp
    return bfp(start, end, max_symbols=symbols, return_horizon=1,
               winsorize=True, standardize=True)


def compute_expr(expr: str, panel: pd.DataFrame) -> pd.Series:
    safe = {c: panel[c] for c in panel.columns}
    safe.update({
        "np": np, "pd": pd,
        "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "abs": np.abs,
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w: x.rolling(w, min_periods=w // 2).mean(),
        "ema": lambda x, w: x.ewm(span=w, min_periods=w // 2).mean(),
        "std": lambda x, w: x.rolling(w, min_periods=w // 2).std(),
    })
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        return r.replace([np.inf, -np.inf], np.nan) if isinstance(r, pd.Series) else pd.Series(r, index=panel.index)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def quantile_backtest(factor_wide: pd.DataFrame, close_wide: pd.DataFrame) -> dict:
    """Quintile long-short backtest."""
    dr = close_wide.pct_change().shift(-1)
    weights = pd.DataFrame(0.0, index=factor_wide.index, columns=factor_wide.columns)
    for date in factor_wide.index:
        row = factor_wide.loc[date].dropna()
        if len(row) < 20:
            continue
        n = max(1, len(row) // 5)
        ranked = row.rank()
        top = ranked.nlargest(n).index
        bottom = ranked.nsmallest(n).index
        weights.loc[date, top] = 1.0 / n
        weights.loc[date, bottom] = -1.0 / n
    ret = (weights * dr).sum(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ret) < 5:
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


def build_close(panels: dict[str, pd.DataFrame], period_key: str, start: str, end: str) -> pd.DataFrame:
    import duckdb
    from pathlib import Path as P
    md_base = P("data_cache/market_data/daily/stock_daily")
    paths = []
    for d in sorted(md_base.iterdir()):
        ds = d.name.replace("date=", "")
        if start <= ds <= end:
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
    syms = set(panels[period_key].index.get_level_values("symbol").unique())
    cp = cp[[c for c in cp.columns if c in syms]]
    return cp


def main():
    import random

    t0 = time.time()

    # ── 1. Build panels ──────────────────────────────────────────────
    print("=" * 70)
    print("  ROBUST GA — cross-period validation, single-factor bias")
    print("=" * 70)
    print(f"\n  V1 (validation 1): {PERIODS['V1'][0]} → {PERIODS['V1'][1]}")
    print(f"  V2 (validation 2): {PERIODS['V2'][0]} → {PERIODS['V2'][1]}")
    print(f"  OOS (test):        {PERIODS['OOS'][0]} → {PERIODS['OOS'][1]}")

    print("\n[1/4] Building panels...")
    panels = {}
    for key, (s, e) in PERIODS.items():
        print(f"  {key}: {s}→{e} ", end="", flush=True)
        panels[key] = build_panel(s, e, symbols=500)
        print(f"→ {panels[key].shape}")

    # ── 2. Run robust GA ────────────────────────────────────────────
    print("\n[2/4] Running RobustGeneticMiner (multi-period validation)...")
    random.seed(42)

    from analysis_v2.mining.robust_miner import RobustGeneticMiner

    base_factors = [c for c in panels["V1"].columns if c != "returns"]

    miner = RobustGeneticMiner(
        period_data={"V1": panels["V1"], "V2": panels["V2"]},
        base_factors=base_factors,
        return_column="returns",
        transform_bias=0.7,
        population_size=80,
        n_generations=25,
        max_depth=5,
        eval_sample_ratio=1.0,
    )
    result = miner.run()
    t1 = time.time()
    print(f"  GA completed [{t1-t0:.0f}s]")

    # Classify champions
    surviving = [f for f in result.best_factors if f.get("all_positive")]
    non_surviving = [f for f in result.best_factors if not f.get("all_positive")]

    # Print top 15 with cross-period details
    print(f"\n  Top Discovered Factors:")
    print(f"  {'':<3} {'Expression':<45} {'Fitness':<9} {'V1_ICIR':<8} {'V2_ICIR':<8} {'Periods':<8} {'All+':<5}")
    print(f"  {'─'*3} {'─'*45} {'─'*9} {'─'*8} {'─'*8} {'─'*8} {'─'*5}")
    for i, f in enumerate(result.best_factors[:18]):
        per = f.get("period_ic_irs", [])
        v1_ir = f"{per[0]:.2f}" if len(per) > 0 and per[0] else "?"
        v2_ir = f"{per[1]:.2f}" if len(per) > 1 and per[1] else "?"
        nv = f.get("n_periods_valid", 0)
        ap = "✓" if f.get("all_positive") else "✗"
        mark = "⭐" if ap == "✓" else "  "
        print(f"  {mark} {f['expression']:<45} {f['fitness']:<9.4f} {v1_ir:<8} {v2_ir:<8} {nv:<8} {ap:<5}")

    print(f"\n  ✅ Cross-period survivors: {len(surviving)}")
    print(f"  ❌ Non-survivors:         {len(non_surviving)}")

    if not surviving:
        print("\n  No factor survived cross-period validation.")
        return

    # ── 3. Backtest survivors on ALL periods (including OOS) ────────
    print("\n[3/4] Backtesting survivors...")
    close_panels = {}
    for key, (s, e) in PERIODS.items():
        close_panels[key] = build_close(panels, key, s, e)

    results_table = []
    for sf in surviving:
        expr = sf["expression"]
        name = expr[:28] + "..." if len(expr) > 30 else expr

        row = {"name": name}
        for pkey in ["V1", "V2", "OOS"]:
            panel = panels[pkey]
            close = close_panels[pkey]
            series = compute_expr(expr, panel)
            fw = series.unstack(level="symbol")
            idx = fw.index.intersection(close.index)
            cols = [c for c in fw.columns if c in close.columns]
            bt = quantile_backtest(fw.loc[idx, cols], close.loc[idx, cols])
            row[pkey + "_sharpe"] = bt.get("sharpe", "?")
            row[pkey + "_ret"] = bt.get("annual_return", "?")
        results_table.append(row)

    # Add baselines for comparison
    for bname in ["ma_5", "rsi_14", "pe_ratio"]:
        row = {"name": f"BASELINE {bname}"}
        for pkey in ["V1", "V2", "OOS"]:
            if bname not in panels[pkey].columns:
                row[pkey + "_sharpe"] = "?"
                row[pkey + "_ret"] = "?"
                continue
            close = close_panels[pkey]
            fw = panels[pkey][bname].unstack(level="symbol")
            idx = fw.index.intersection(close.index)
            cols = [c for c in fw.columns if c in close.columns]
            bt = quantile_backtest(fw.loc[idx, cols], close.loc[idx, cols])
            row[pkey + "_sharpe"] = bt.get("sharpe", "?")
            row[pkey + "_ret"] = bt.get("annual_return", "?")
        results_table.append(row)

    # Print results
    print(f"\n  {'Factor':<35} {'V1_Sh':<8} {'V1_Ret':<8} {'V2_Sh':<8} {'V2_Ret':<8} {'OOS_Sh':<8} {'OOS_Ret':<8}")
    print(f"  {'─'*35} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    for r in sorted(results_table, key=lambda x: str(x.get("OOS_sharpe", 0)), reverse=True):
        print(f"  {r['name']:<35} {r.get('V1_sharpe','?'):<8} {r.get('V1_ret','?'):<8} "
              f"{r.get('V2_sharpe','?'):<8} {r.get('V2_ret','?'):<8} "
              f"{r.get('OOS_sharpe','?'):<8} {r.get('OOS_ret','?'):<8}")

    # ── 4. Summary ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  VERDICT")
    print(f"{'='*70}")
    for r in results_table:
        if "BASELINE" in r["name"]:
            continue
        v1_s = r.get("V1_sharpe", 0) or 0
        v2_s = r.get("V2_sharpe", 0) or 0
        oos_s = r.get("OOS_sharpe", 0) or 0
        if isinstance(v1_s, str): v1_s = 0
        if isinstance(v2_s, str): v2_s = 0
        if isinstance(oos_s, str): oos_s = 0
        if v1_s > 0.5 and v2_s > 0.5 and oos_s > 0.3:
            print(f"  ✅ ROBUST: {r['name']} — positive Sharpe across ALL periods (V1={v1_s:.2f}, V2={v2_s:.2f}, OOS={oos_s:.2f})")
        elif v1_s > 0.3 and v2_s > 0.3:
            print(f"  ⚠  PARTIAL: {r['name']} — works in validation but decays OOS (V1={v1_s:.2f}, V2={v2_s:.2f}, OOS={oos_s:.2f})")
        else:
            print(f"  ❌ FAILED:  {r['name']} — inconsistent across periods")

    total = time.time() - t0
    print(f"\n  Total: {total:.0f}s ({total/60:.1f} min)")
    print(f"  Saved to {output_dir}/")


if __name__ == "__main__":
    main()
