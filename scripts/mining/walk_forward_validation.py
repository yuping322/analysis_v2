#!/usr/bin/env python3
"""Walk-forward validation: discover factors on Train period → test on OOS periods.

Usage:
    python scripts/mining/walk_forward_validation.py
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

# ── Period definitions (3 months each) ─────────────────────────────────
TRAIN = ("2025-04-01", "2025-06-30")
OOS1 = ("2025-07-01", "2025-09-30")
OOS2 = ("2025-10-01", "2025-12-31")

PERIODS = {
    "TRAIN (IS)": TRAIN,
    "OOS-1": OOS1,
    "OOS-2": OOS2,
}

# ── Baseline factors ───────────────────────────────────────────────────
BASELINE_FACTORS = [
    ("ma_5", "ma_5", "5日均线"),
    ("rsi_14", "rsi_14", "RSI14"),
    ("pe_ratio", "pe_ratio", "市盈率"),
    ("market_cap", "market_cap", "市值"),
]


def build_panel(start: str, end: str, symbols: int = 500) -> pd.DataFrame:
    from analysis_v2.mining.factor_panel import build_factor_panel
    return build_factor_panel(start, end, max_symbols=symbols, return_horizon=1,
                               winsorize=True, standardize=True)


def compute_expr(expr: str, panel: pd.DataFrame) -> pd.Series:
    safe_dict = {}
    for col in panel.columns:
        safe_dict[col] = panel[col]
    safe_dict.update({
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
        result = eval(expr, {"__builtins__": {}}, safe_dict)
        return result.replace([np.inf, -np.inf], np.nan) if isinstance(result, pd.Series) else pd.Series(result, index=panel.index)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def run_quantile_backtest(factor_wide: pd.DataFrame, close_wide: pd.DataFrame, direction: str = "both") -> dict:
    """Quintile long-short backtest, returns metrics dict."""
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
        if direction in ("long", "both"):
            weights.loc[date, top] = 1.0 / n
        if direction in ("short", "both"):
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
            "sharpe": round(sr, 3), "max_drawdown": round(md * 100, 2), "win_rate": round(wr, 1), "calmar": round(cr, 2)}


def print_table(rows: list[dict], cols: list[str], caption: str = "") -> None:
    print(f"\n  {caption}")
    header = "  ".join(f"{c:>12}" for c in cols)
    print(f"  {'':>20} {header}")
    print(f"  {'─'*20} {'─'*len(header)}")
    for r in rows:
        vals = "  ".join(f"{str(r.get(c, '')):>12}" for c in cols)
        print(f"  {r.get('name', ''):<20} {vals}")


def main() -> None:
    import random
    from analysis_v2.mining.genetic import GeneticMiner

    output = Path("output/walk_forward")
    output.mkdir(parents=True, exist_ok=True)

    # ── 1. Run GA on TRAIN period ────────────────────────────────────
    print("=" * 80)
    print("  WALK-FORWARD VALIDATION")
    print("  Training:  2025-04~06  →  GA discovers factor expressions")
    print("  OOS-1:    2025-07~09  →  test unseen data")
    print("  OOS-2:    2025-10~12  →  test unseen data")
    print("=" * 80)

    print("\n[1/4] Running GA discovery on TRAIN period...")
    random.seed(42)
    panel_train = build_panel(*TRAIN, symbols=500)
    base_factors = [c for c in panel_train.columns if c != "returns"]
    miner = GeneticMiner(base_factors=base_factors, data=panel_train, return_column="returns",
                         population_size=80, n_generations=25, max_depth=6,
                         eval_sample_ratio=0.3)
    result = miner.run()

    # Pick top 5 novel expressions (skip trivial ones that are just a single factor name)
    champion_exprs = []
    for f in result.best_factors:
        expr = f["expression"]
        # Skip trivial: just a single factor name
        if expr in base_factors:
            continue
        champion_exprs.append(expr)
        if len(champion_exprs) >= 5:
            break

    print(f"  Found {len(champion_exprs)} champion expressions:")
    for i, expr in enumerate(champion_exprs):
        print(f"    {i+1}. {expr}")
    print()

    # ── 2. Build panels for all 3 periods ────────────────────────────
    print("[2/4] Building panels for all periods...")
    panels = {}
    close_panels = {}
    for label, (s, e) in PERIODS.items():
        print(f"  {label}: {s}→{e}")
        panels[label] = build_panel(s, e, symbols=500)

        # Build close price panel
        import duckdb
        from pathlib import Path as P
        md_base = P("data_cache/market_data/daily/stock_daily")
        paths = []
        for d in sorted(md_base.iterdir()):
            ds = d.name.replace("date=", "")
            if s <= ds <= e:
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
        # Align symbols with factor panel
        syms = set(panels[label].index.get_level_values("symbol").unique())
        cp = cp[[c for c in cp.columns if c in syms]]
        close_panels[label] = cp

    # ── 3. Compute factor values + backtest on each period ───────────
    print("\n[3/4] Running backtests...")
    all_rows = []

    for label in ["TRAIN (IS)", "OOS-1", "OOS-2"]:
        panel = panels[label]
        close = close_panels[label]

        # Baselines
        for expr, name, desc in BASELINE_FACTORS:
            if expr not in panel.columns:
                continue
            fw = panel[expr].unstack(level="symbol")
            idx = fw.index.intersection(close.index)
            cols = [c for c in fw.columns if c in close.columns]
            bt = run_quantile_backtest(fw.loc[idx, cols], close.loc[idx, cols])
            all_rows.append({"period": label, "name": desc, "type": "BASELINE", **bt})

        # GA champions
        for ci, expr in enumerate(champion_exprs):
            series = compute_expr(expr, panel)
            fw = series.unstack(level="symbol")
            idx = fw.index.intersection(close.index)
            cols = [c for c in fw.columns if c in close.columns]
            bt = run_quantile_backtest(fw.loc[idx, cols], close.loc[idx, cols])
            short = expr[:25] + "..." if len(expr) > 28 else expr
            all_rows.append({"period": label, "name": f"GA#{ci+1} {short}", "type": "GA", **bt})

    # ── 4. Print results ────────────────────────────────────────────
    print("\n[4/4] Results")
    for label in ["TRAIN (IS)", "OOS-1", "OOS-2"]:
        rows = [r for r in all_rows if r["period"] == label]
        print_table(rows, ["annual_return", "sharpe", "max_drawdown", "calmar"], caption=f"── {label} ──")

    # Compare: IS vs OOS Sharpe
    print(f"\n{'='*80}")
    print(f"  OVERFITTING CHECK — Sharpe Ratio: IS vs OOS")
    print(f"{'='*80}")
    print(f"  {'Factor':<30} {'IS Sharpe':<12} {'OOS-1':<12} {'OOS-2':<12} {'Decay%':<10}")
    print(f"  {'─'*30} {'─'*12} {'─'*12} {'─'*12} {'─'*10}")

    for row in all_rows:
        if row["period"] != "TRAIN (IS)":
            continue
        name = row["name"]
        is_s = row.get("sharpe", 0) or 0

        oos1_row = next((r for r in all_rows if r["period"] == "OOS-1" and r["name"] == name), {})
        oos2_row = next((r for r in all_rows if r["period"] == "OOS-2" and r["name"] == name), {})
        oos1_s = oos1_row.get("sharpe", 0) or 0
        oos2_s = oos2_row.get("sharpe", 0) or 0

        avg_oos = (oos1_s + oos2_s) / 2
        decay = ((avg_oos - is_s) / abs(is_s) * 100) if abs(is_s) > 0.01 else 0
        print(f"  {name:<30} {is_s:<12.3f} {oos1_s:<12.3f} {oos2_s:<12.3f} {decay:<+9.1f}%")

    # Conclusion
    print(f"\n{'─'*80}")
    print(f"  DIAGNOSIS")
    print(f"{'─'*80}")

    ga_decays = []
    for row in all_rows:
        if row["period"] != "TRAIN (IS)" or row["type"] != "GA":
            continue
        name = row["name"]
        is_s = row.get("sharpe", 0) or 0
        oos1_s = next((r.get("sharpe", 0) or 0 for r in all_rows if r["period"] == "OOS-1" and r["name"] == name), 0)
        oos2_s = next((r.get("sharpe", 0) or 0 for r in all_rows if r["period"] == "OOS-2" and r["name"] == name), 0)
        avg_oos = (oos1_s + oos2_s) / 2
        if abs(is_s) > 0.01:
            ga_decays.append((name, is_s, avg_oos))

    bl_decays = []
    for row in all_rows:
        if row["period"] != "TRAIN (IS)" or row["type"] != "BASELINE":
            continue
        name = row["name"]
        is_s = row.get("sharpe", 0) or 0
        oos1_s = next((r.get("sharpe", 0) or 0 for r in all_rows if r["period"] == "OOS-1" and r["name"] == name), 0)
        oos2_s = next((r.get("sharpe", 0) or 0 for r in all_rows if r["period"] == "OOS-2" and r["name"] == name), 0)
        avg_oos = (oos1_s + oos2_s) / 2
        if abs(is_s) > 0.01:
            bl_decays.append((name, is_s, avg_oos))

    if ga_decays:
        avg_ga_decay = np.mean([(s_is - s_oos) / abs(s_is) * 100 for _, s_is, s_oos in ga_decays])
        print(f"\n  GA factors:      avg Sharpe decay = {avg_ga_decay:+.1f}% IS→OOS")
    if bl_decays:
        avg_bl_decay = np.mean([(s_is - s_oos) / abs(s_is) * 100 for _, s_is, s_oos in bl_decays])
        print(f"  Baseline factors: avg Sharpe decay = {avg_bl_decay:+.1f}% IS→OOS")

    if ga_decays and bl_decays:
        diff = avg_ga_decay - avg_bl_decay
        if diff < -20:
            print(f"\n  ⚠ GA factors decay {diff:+.1f}% MORE than baselines → possible overfitting")
        elif diff < 10:
            print(f"\n  ✅ GA factors decay similarly to baselines ({diff:+.1f}%) → likely NOT overfitted")
        else:
            print(f"\n  🏆 GA factors decay LESS than baselines ({diff:+.1f}%) → genuinely robust!")

    # Save
    out_path = output / "walk_forward_results.json"
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2, default=str)
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
