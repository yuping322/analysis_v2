#!/usr/bin/env python3
"""F-Score synthesis: compound financial factors into Piotroski F-Score.
Reads ROA, CFO, leverage, margin, turnover from consolidated_full,
computes F-Score (0-9), runs IC.

Usage: uv run python3 scripts/eval_fscore.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/fscore"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
START, END = "2024-07-01", "2026-07-03"

# F-Score components needed in consolidated_full
FSCORE_COLS = [
    "symbol",
    "date",
    "ROA1",
    "ROA2",  # return on assets (TTM)
    "ocfp",  # operating cash flow per share
    "leverage",  # debt/asset
    "gross_margin",  # gross margin
    "DELTA_MARGIN",  # change in gross margin
    "DELTA_TURN",  # change in asset turnover
    "EQ_OFFSER",  # equity offering indicator
    "yoy_total_assets",  # asset growth rate
    "grossprofit_assets",  # gross profit / total assets
]


def load_fscore_data():
    """Load F-Score component data from consolidated_full."""
    t0 = time.time()
    consol_dir = ROOT / "data_cache/factors/consolidated_full"
    s_dt, e_dt = pd.Timestamp(START), pd.Timestamp(END)
    available = [c for c in FSCORE_COLS]

    rows = []
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = consol_dir / str(yr)
        if not yr_dir.exists():
            continue
        first_file = sorted(yr_dir.glob("*.parquet"))
        if not first_file:
            continue
        # Check which columns exist
        import pyarrow.parquet as pq

        file_cols = pq.read_schema(first_file[0]).names
        avail = [c for c in available if c in file_cols]

        for fp in sorted(yr_dir.glob("*.parquet")):
            try:
                dt = pd.Timestamp(fp.stem)
                if dt < s_dt or dt > e_dt:
                    continue
            except:
                continue
            try:
                df = pd.read_parquet(fp, columns=avail)
            except:
                continue
            df["date"] = fp.stem
            rows.append(df)

    full = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    full["symbol"] = full["symbol"].str.strip().str.lower()
    print(
        f"  F-Score data: {len(full):,} rows ({time.time() - t0:.1f}s)", file=sys.stderr
    )
    return full


def compute_fscore(df):
    """Compute F-Score binary components."""
    t0 = time.time()
    df = df.sort_values(["symbol", "date"]).copy()

    # Binary F-Score components (Piotroski 2000)
    components = {}

    # F1: Positive ROA
    components["F_ROA"] = (df["ROA1"].fillna(0) > 0).astype(float)
    # Also use ROA2 if available
    if "ROA2" in df.columns:
        components["F_ROA"] = (
            components["F_ROA"] + (df["ROA2"].fillna(0) > 0).astype(float)
        ).clip(0, 1)

    # F2: Positive CFO
    if "ocfp" in df.columns:
        components["F_CFO"] = (df["ocfp"].fillna(0) > 0).astype(float)

    # F3: ROA change (YoY)
    if "yoy_total_assets" in df.columns:
        components["F_DROA"] = (df["yoy_total_assets"].fillna(0) > 0).astype(float)

    # F4: CFO > ROA (accrual)
    if "ocfp" in df.columns and "ROA1" in df.columns:
        components["F_ACCRUAL"] = (df["ocfp"].fillna(0) > df["ROA1"].fillna(0)).astype(
            float
        )

    # F5: Decreased leverage
    if "leverage" in df.columns:
        lev_chg = df.groupby("symbol")["leverage"].diff()
        components["D_LEVER"] = (lev_chg.fillna(0) < 0).astype(float)

    # F6: Improved gross margin
    if "DELTA_MARGIN" in df.columns:
        components["D_MARGIN"] = (df["DELTA_MARGIN"].fillna(0) > 0).astype(float)
    elif "gross_margin" in df.columns:
        mg_chg = df.groupby("symbol")["gross_margin"].diff()
        components["D_MARGIN"] = (mg_chg.fillna(0) > 0).astype(float)

    # F7: Improved asset turnover
    if "DELTA_TURN" in df.columns:
        components["D_TURN"] = (df["DELTA_TURN"].fillna(0) > 0).astype(float)

    # F8: No equity offering
    if "EQ_OFFSER" in df.columns:
        components["EQ_OFFER"] = (df["EQ_OFFSER"].fillna(1) == 0).astype(float)

    # Sum to F-Score
    df_fscore = pd.DataFrame(components)
    df["fscore"] = df_fscore.sum(axis=1)

    n_comp = len(components)
    print(
        f"  F-Score computed ({n_comp}/9 components): {df['fscore'].notna().sum():,} rows ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    print("  F-Score distribution:", file=sys.stderr)
    for v in range(int(df["fscore"].min()), int(df["fscore"].max()) + 1):
        pct = (df["fscore"] == v).mean() * 100
        print(f"    {v}: {pct:.1f}%", file=sys.stderr)

    return df


def main():
    t0 = time.time()
    print(f"[1/3] Loading F-Score data {START} → {END}...", file=sys.stderr)
    df = load_fscore_data()
    if df.empty:
        print("FATAL: No F-Score data available", file=sys.stderr)
        return 1

    print("[2/3] Computing F-Score...", file=sys.stderr)
    df = compute_fscore(df)

    print("[3/3] Evaluating IC...", file=sys.stderr)
    from analysis_v2.evaluation.unified import FactorEval

    eval_obj = FactorEval()

    # Pivot to panel
    panel = df.pivot_table(
        index="date", columns="symbol", values="fscore", aggfunc="first"
    )
    print(
        f"  F-Score panel: {panel.shape} ({len(panel)} dates, {panel.shape[1]} stocks)",
        file=sys.stderr,
    )

    # Load close prices for returns
    market_dir = ROOT / "data_cache/market_data/daily/stock_daily"
    dates = sorted(market_dir.glob("date=*"))
    s_dt, e_dt = pd.Timestamp(START), pd.Timestamp(END)
    close_dfs = []
    for dp in dates:
        dt = pd.Timestamp(dp.name.replace("date=", ""))
        if dt < s_dt or dt > e_dt:
            continue
        f = dp / "data.parquet"
        if f.exists():
            try:
                cdf = pd.read_parquet(f, columns=["symbol", "close"])
                cdf["date"] = dt.strftime("%Y-%m-%d")
                cdf["symbol"] = cdf["symbol"].str.strip().str.lower()
                close_dfs.append(cdf)
            except:
                continue
    close_all = pd.concat(close_dfs, ignore_index=True)
    close_panel = close_all.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="last"
    )
    close_panel = close_panel.reindex(columns=panel.columns, index=panel.index).astype(
        float
    )
    returns = close_panel.pct_change().shift(-1)

    # IC
    ic = eval_obj.ic(panel, returns)
    summary = eval_obj.ic_summary(ic)

    print(f"\n{'=' * 50}", file=sys.stderr)
    print("F-SCORE IC RESULTS", file=sys.stderr)
    print(f"{'=' * 50}", file=sys.stderr)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}", file=sys.stderr)
        elif isinstance(v, np.floating):
            print(f"  {k}: {float(v):.4f}", file=sys.stderr)
        else:
            print(f"  {k}: {v}", file=sys.stderr)
    print(f"  Total time: {time.time() - t0:.1f}s", file=sys.stderr)

    output = dict(
        summary,
        n_dates=len(panel),
        start=START,
        end=END,
        elapsed_s=round(time.time() - t0, 1),
    )
    (OUTPUT_DIR / "result.json").write_text(json.dumps(output, indent=2, default=str))
    print(
        json.dumps(
            {
                "status": "ok",
                "mean_ic": float(summary["mean_ic"]),
                "ir": float(summary["ir"]),
                "n_dates": len(panel),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
