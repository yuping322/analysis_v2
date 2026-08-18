#!/usr/bin/env python3
"""
因子 × 市场状态 IC 热力图 — Phase 1a

对每个商业因子，计算其在 QUIET / HIGH_VOL / TRENDING_UP / TRENDING_DOWN
四种市场状态下的条件 IC，与全样本 IC 对比。

方法：
1. CSI300 → 市场状态 (market_regime.py RegimeDetector)
2. 每个交易日加载因子 CSV → 计算所有因子与 future_return_1d 的截面 Spearman IC
3. 按状态分组汇总 → 因子×状态 IC 矩阵

输出: data_cache/temp/research/{run_id}/
  - factor_ic_by_regime.csv  (海量因子×状态矩阵)
  - top_factors_by_regime.csv (每个状态 Top-20 因子)
  - heatmap_summary.json (可机读汇总)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Project paths ─────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

FACTORS_DIR = PROJECT / "data_cache" / "ml_data" / "factors"
INDEX_DIR = PROJECT / "data_cache" / "market_data" / "daily" / "index_daily"
OUTPUT_BASE = PROJECT / "data_cache" / "temp" / "research"

# ── Regime definitions ────────────────────────────────────────
# Map market_regime output + CSI300 direction to Phase 1b system
REGIME_LABELS = ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN", "OTHER"]


def run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"factor_ic_by_regime_{ts}_{suffix}"


# ── Step 1: Load CSI300 & detect regimes ─────────────────────
def load_csi300() -> pd.DataFrame:
    """Load CSI300 daily data from partitioned parquet."""
    con = duckdb.connect()
    try:
        df = con.execute("""
            SELECT date, close, open, high, low
            FROM read_parquet('data_cache/market_data/daily/index_daily/*/data.parquet')
            WHERE index_code = '000300.SH'
            ORDER BY date
        """).df()
    except Exception:
        # Fallback: try reading with explicit glob
        df = con.execute("""
            SELECT date, close, open, high, low
            FROM read_parquet('data_cache/market_data/daily/index_daily/date=*/data.parquet')
            WHERE index_code = '000300.SH'
            ORDER BY date
        """).df()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def compute_market_regimes(csi300: pd.DataFrame) -> pd.Series:
    """Compute daily market regime labels.

    Uses market_regime.py RegimeDetector on CSI300 data.
    Maps to: QUIET, HIGH_VOL, TRENDING_UP, TRENDING_DOWN, OTHER

    TRENDING + positive CSI300 return → TRENDING_UP
    TRENDING + negative CSI300 return → TRENDING_DOWN
    RANGING → OTHER (not used in Phase 1b)
    """
    from analysis_v2.timing_engine.market_regime import Regime, RegimeDetector

    detector = RegimeDetector(adx_window=14, bb_window=20, atr_window=14)

    bars = []
    date_index = []
    regime_labels = {}
    csi300 = csi300.sort_index()

    for idx, row in csi300.iterrows():
        bars.append(
            {
                "close": float(row["close"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
            }
        )
        date_index.append(idx)

        result = detector.detect(bars, window=14)
        base_regime = result.regime

        # Map to Phase 1b labels
        if base_regime == Regime.QUIET:
            regime_labels[idx] = "QUIET"
        elif base_regime in (Regime.VOLATILE,):  # ATR > 4% or BB > 0.3
            regime_labels[idx] = "HIGH_VOL"
        elif base_regime == Regime.TRENDING:
            # Split by direction
            ret_1d = (
                row["close"] / csi300.shift(1).loc[idx, "close"] - 1
                if idx != date_index[0]
                else 0
            )
            if ret_1d >= 0:
                regime_labels[idx] = "TRENDING_UP"
            else:
                regime_labels[idx] = "TRENDING_DOWN"
        else:  # RANGING
            regime_labels[idx] = "OTHER"

    return pd.Series(regime_labels, name="regime")


# ── Step 2: Load factor data & compute IC ────────────────────
def compute_daily_ic(
    factor_df: pd.DataFrame, factor_names: list[str], min_stocks: int = 30
) -> dict[str, float]:
    """Compute Spearman IC for all factors on a single day.

    Filters out suspended/ST/risk stocks (is_suspended=1, is_st=1, risk_flag=1).
    Returns {factor_name: IC_value} for factors with sufficient data.
    """
    # Quality filter
    if "is_suspended" in factor_df.columns:
        factor_df = factor_df[factor_df["is_suspended"] != 1]
    if "is_st" in factor_df.columns:
        factor_df = factor_df[factor_df["is_st"] != 1]
    if "risk_flag" in factor_df.columns:
        factor_df = factor_df[factor_df["risk_flag"] != 1]

    # Need future_return
    if factor_df["future_return_1d"].isna().all():
        return {}

    # Use forward return as label
    y = factor_df["future_return_1d"].values
    y_valid = ~np.isnan(y)
    if y_valid.sum() < min_stocks:
        return {}

    results = {}
    y_vals = y[y_valid]

    for name in factor_names:
        if name not in factor_df.columns:
            continue
        x = factor_df[name].values
        x_valid = ~np.isnan(x)
        valid = y_valid & x_valid

        n_valid = valid.sum()
        if n_valid < min_stocks:
            continue

        xv = x[valid]
        yv = y[valid]

        if np.std(xv) < 1e-15 or np.std(yv) < 1e-15:
            continue

        try:
            r, _ = stats.spearmanr(xv, yv)
            if not np.isnan(r):
                results[name] = r
        except Exception:
            continue

    return results


def load_factor_csv(date_str: str) -> pd.DataFrame:
    """Load a single day's factor CSV."""
    year = date_str[:4]
    path = FACTORS_DIR / year / f"factors_{date_str}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def get_factor_names(year: int = 2024) -> list[str]:
    """Get list of factor names from a sample CSV."""
    path = FACTORS_DIR / str(year)
    csvs = sorted(path.glob("factors_*.csv"))
    if not csvs:
        return []

    df = pd.read_csv(csvs[0])
    meta_cols = {
        "instrument",
        "trade_date",
        "close",
        "open",
        "high",
        "low",
        "amount",
        "volume",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "future_return_1d",
    }
    return [c for c in df.columns if c not in meta_cols]


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="因子×状态 IC 热力图")
    parser.add_argument("--start", default="2020-01-01", help="起始日期")
    parser.add_argument("--end", default="2026-06-30", help="截止日期")
    parser.add_argument("--min-stocks", type=int, default=30, help="最小股票数")
    parser.add_argument(
        "--output-prefix", default="factor_ic_by_regime", help="输出前缀"
    )
    args = parser.parse_args()

    rid = run_id()
    out_dir = OUTPUT_BASE / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run ID: {rid}")
    print(f"Output: {out_dir}")
    t0 = time.time()

    # ── Step 1: Regimes ──
    print("\n[1/4] Loading CSI300 and computing regimes...")
    csi300 = load_csi300()
    print(
        f"  CSI300: {len(csi300)} trading days ({csi300.index[0].date()} to {csi300.index[-1].date()})"
    )

    regimes = compute_market_regimes(csi300)
    print("  Regime distribution:")
    for label, cnt in regimes.value_counts().sort_values(ascending=False).items():
        pct = cnt / len(regimes) * 100
        print(f"    {label:15s}: {cnt:5d} days ({pct:5.1f}%)")

    # ── Step 2: Factor names ──
    print("\n[2/4] Discovering factor names...")
    factor_names = get_factor_names()
    print(f"  Found {len(factor_names)} factors")

    # ── Step 3: Compute daily IC ──
    print("\n[3/4] Computing daily factor ICs...")

    # Generate list of trading days that overlap between factors and regimes
    start_date = pd.to_datetime(args.start)
    end_date = pd.to_datetime(args.end)

    # Find which years to scan
    years_to_scan = list(range(int(args.start[:4]), int(args.end[:4]) + 1))

    # Build date list from available factor files
    all_dates = []
    for year in range(int(start_date.year), int(end_date.year) + 1):
        factor_dir = FACTORS_DIR / str(year)
        if not factor_dir.exists():
            continue
        for csv_path in sorted(factor_dir.glob("factors_*.csv")):
            datestr = csv_path.stem.replace("factors_", "")
            dt = pd.to_datetime(datestr)
            if start_date <= dt <= end_date:
                all_dates.append((datestr, dt))

    print(f"  Scanning {len(all_dates)} trading days for factor data...")

    # Daily IC results: {factor_name: [IC values per day]}
    ic_accumulator: dict[str, list[float]] = {}
    # Track which regime each date belongs to
    date_regimes: dict[str, str] = {}

    processed = 0
    errors = 0
    skip_small = 0

    for datestr, dt in all_dates:
        # Get regime for this date from CSI300
        if dt not in regimes.index:
            skip_small += 1
            continue
        regime = regimes[dt]
        if regime == "OTHER":
            skip_small += 1
            continue

        df = load_factor_csv(datestr)
        if df.empty:
            errors += 1
            continue

        ic_dict = compute_daily_ic(df, factor_names, min_stocks=args.min_stocks)

        if not ic_dict:
            skip_small += 1
            continue

        for fname, ic_val in ic_dict.items():
            if fname not in ic_accumulator:
                ic_accumulator[fname] = []
            ic_accumulator[fname].append(ic_val)

        date_regimes[datestr] = regime
        processed += 1

        if processed % 100 == 0:
            print(
                f"  ... processed {processed} days (errors={errors}, skipped={skip_small})"
            )

    print(f"  Processed: {processed} days, errors: {errors}, skipped: {skip_small}")
    print(f"  Factors with data: {len(ic_accumulator)}")
    elapsed = time.time() - t0
    print(f"  Time so far: {elapsed:.0f}s")

    # ── Step 4: Build factor × regime IC matrix ──
    print("\n[4/4] Building factor × regime IC matrix...")

    # Build date × factor IC matrix for regime grouping
    # First, get the list of trading days with regime labels
    all_dates_with_regime = sorted(date_regimes.keys())
    all_factors_with_data = sorted(ic_accumulator.keys())

    # Build a DataFrame: dates × factors
    ic_matrix_data = {}
    for fname in all_factors_with_data:
        ic_list = ic_accumulator[fname]
        ic_matrix_data[fname] = ic_list

    ic_matrix = pd.DataFrame(ic_matrix_data)
    ic_matrix.index = [pd.to_datetime(d) for d in all_dates_with_regime]

    # Add regime column
    regime_series = pd.Series(
        {pd.to_datetime(d): date_regimes[d] for d in all_dates_with_regime},
        name="regime",
    )
    ic_matrix = ic_matrix.join(regime_series)
    ic_matrix.index.name = "date"

    # Group by regime and compute stats
    regime_groups = ic_matrix.groupby("regime")

    results_rows = []
    for fname in all_factors_with_data:
        # Full-sample stats
        full_ic = ic_matrix[fname].dropna()
        if len(full_ic) < 5:
            continue

        full_mean = full_ic.mean()
        full_std = full_ic.std()
        full_ir = full_mean / full_std if full_std > 1e-10 else 0.0
        full_n = len(full_ic)

        row = {
            "factor": fname,
            "full_ic": round(full_mean, 5),
            "full_ic_std": round(full_std, 5),
            "full_icir": round(full_ir, 5),
            "full_n": full_n,
        }

        # Per-regime stats
        for regime_name in ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]:
            if regime_name not in regime_groups.groups:
                row[f"{regime_name}_ic"] = None
                row[f"{regime_name}_ir"] = None
                row[f"{regime_name}_n"] = 0
                continue

            r_ic = regime_groups[fname].get_group(regime_name).dropna()
            if len(r_ic) < 5:
                row[f"{regime_name}_ic"] = None
                row[f"{regime_name}_ir"] = None
                row[f"{regime_name}_n"] = len(r_ic)
                continue

            r_mean = r_ic.mean()
            r_std = r_ic.std()
            r_ir = r_mean / r_std if r_std > 1e-10 else 0.0

            row[f"{regime_name}_ic"] = round(r_mean, 5)
            row[f"{regime_name}_ir"] = round(r_ir, 5)
            row[f"{regime_name}_n"] = len(r_ic)
            row[f"{regime_name}_ic_diff"] = round(r_mean - full_mean, 5)

        results_rows.append(row)

    results_df = pd.DataFrame(results_rows)
    results_df = results_df.sort_values("full_icir", ascending=False).reset_index(
        drop=True
    )

    # Save full matrix
    csv_path = out_dir / f"{args.output_prefix}_v1.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n  Full heatmap saved: {csv_path} ({len(results_df)} factors)")

    # Top-N per regime
    top_n = 30
    top_rows = []
    for regime_name in ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]:
        ic_col = f"{regime_name}_ic"
        n_col = f"{regime_name}_n"
        icir_col = f"{regime_name}_ir"

        sub = results_df[results_df[n_col] >= 20].copy()
        if icir_col in sub.columns:
            sub = sub.sort_values(icir_col, ascending=False).head(top_n)
        elif ic_col in sub.columns:
            sub = sub.sort_values(ic_col, ascending=False).head(top_n)
        else:
            continue

        for _, r in sub.iterrows():
            top_rows.append(
                {
                    "factor": r["factor"],
                    "regime": regime_name,
                    "ic": r.get(ic_col, None),
                    "icir": r.get(icir_col, None),
                    "n_days": r.get(n_col, 0),
                    "full_ic": r["full_ic"],
                    "full_ir": r["full_icir"],
                }
            )

    top_df = pd.DataFrame(top_rows)
    top_csv = out_dir / f"{args.output_prefix}_top{top_n}.csv"
    top_df.to_csv(top_csv, index=False)
    print(f"  Top-{top_n} per regime: {top_csv}")

    # Summary stats per regime
    summary = {}
    for regime_name in ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]:
        ic_col = f"{regime_name}_ic"
        n_col = f"{regime_name}_n"
        ir_col = f"{regime_name}_ir"

        sub = results_df[results_df[n_col] >= 20]
        ic_vals = sub[ic_col].dropna()

        summary[regime_name] = {
            "n_days": int(regime_series.value_counts().get(regime_name, 0)),
            "n_factors_with_data": len(sub),
            "top5_by_ic": list(
                sub.sort_values(ic_col, ascending=False)
                .head(5)
                .apply(
                    lambda r: {
                        "factor": r["factor"],
                        "ic": r[ic_col],
                        "ir": r.get(ir_col, None),
                    },
                    axis=1,
                )
            ),
            "top5_by_ir": list(
                sub.sort_values(ir_col, ascending=False)
                .head(5)
                .apply(
                    lambda r: {"factor": r["factor"], "ic": r[ic_col], "ir": r[ir_col]},
                    axis=1,
                )
            ),
            "best_sector": "",  # TODO: group by factor family
        }

    json_path = out_dir / f"{args.output_prefix}_summary.json"
    json.dump(summary, json_path, indent=2, ensure_ascii=False, default=str)
    print(f"  Summary: {json_path}")

    # Manifest
    manifest = {
        "run_id": rid,
        "command": f"python3 scripts/research/factor_ic_by_regime.py --start {args.start} --end {args.end}",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "n_days_processed": processed,
        "n_factors": len(factor_names),
        "n_factors_with_data": len(results_df),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str)
    )

    total_elapsed = time.time() - t0
    print(f"\n  Done in {total_elapsed:.0f}s → {out_dir}/")

    # Print regime distribution
    print(f"\n  {'=' * 60}")
    print("  Regime Distribution:")
    for label, cnt in regimes.value_counts().sort_values(ascending=False).items():
        pct = cnt / len(regimes) * 100
        print(f"    {label:15s}: {cnt:5d} days ({pct:5.1f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
