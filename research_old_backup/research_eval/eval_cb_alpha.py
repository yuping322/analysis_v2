#!/usr/bin/env python3
"""CB Alpha — 3 New Factor IC Evaluation (A1)

Evaluates three novel convertible bond alpha factors NOT covered by the
existing 9-factor eval_cb_factors_ic.py:

  cb_rv_skew       — Realized vol skew: CB_vol / underlying_vol - 1
  cb_credit_spread — Credit spread proxy: bond_value / close - 1
  cb_dist_to_conv  — Distance to conversion: underlying_close / convert_price - 1

All computed from existing data/cb/cb_daily.parquet (no new downloads needed).

IS: 2023-01 → 2024-12  |  OOS: 2025-01 → 2025-06
IC method: Cross-sectional Spearman rank, forward CB log returns (5d, 10d, 20d).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[1]
_PROJECT = _ANALYSIS_V2.parent
sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_cb_alpha")

CB_DAILY_PATH = _PROJECT / "data" / "cb" / "cb_daily.parquet"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IS_START, IS_END = "2023-01-01", "2024-12-31"
OOS_START, OOS_END = "2025-01-01", "2025-06-30"
FORWARD_HORIZONS = [5, 10, 20]
MIN_SYMBOLS = 10

FACTOR_DEFS = [
    ("cb_rv_skew", "RV skew: CB_vol(60d)/underlying_vol(60d) - 1"),
    ("cb_credit_spread", "Credit spread: bond_value/close - 1"),
    ("cb_dist_to_conv", "Distance to conversion: underlying_close/convert_price - 1"),
]


def _load_cb_daily() -> pd.DataFrame:
    if not CB_DAILY_PATH.exists():
        logger.error("CB daily not found: %s", CB_DAILY_PATH)
        sys.exit(1)
    df = pd.read_parquet(CB_DAILY_PATH)
    df["date"] = pd.to_datetime(df["date"])
    required = [
        "date",
        "symbol",
        "close",
        "underlying_close",
        "conversion_premium",
        "bond_value",
        "convert_price",
    ]
    missing = set(required) - set(df.columns)
    if missing:
        logger.error("Missing columns: %s", missing)
        sys.exit(1)
    logger.info(
        "CB daily: %d rows, %d symbols, %d dates",
        len(df),
        df["symbol"].nunique(),
        df["date"].nunique(),
    )
    return df


def _to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = df.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _cross_sectional_rank(wide: pd.DataFrame) -> pd.DataFrame:
    return wide.apply(
        lambda row: pd.Series(
            pd.Series(row.values).rank(pct=True, na_option="keep").values,
            index=row.index,
        ),
        axis=1,
    )


def compute_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close_w = _to_wide(df, "close")
    underlying_w = _to_wide(df, "underlying_close")
    bond_val_w = _to_wide(df, "bond_value")
    conv_price_w = _to_wide(df, "convert_price")

    factors: dict[str, pd.DataFrame] = {}

    # 1. cb_rv_skew: CB vol / underlying vol - 1 (60d window)
    cb_ret = close_w.pct_change()
    und_ret = underlying_w.pct_change()
    cb_vol = cb_ret.rolling(60, min_periods=20).std()
    und_vol = und_ret.rolling(60, min_periods=20).std()
    rv_skew_raw = cb_vol / und_vol.replace(0, np.nan) - 1.0
    factors["cb_rv_skew"] = _cross_sectional_rank(rv_skew_raw)

    # 2. cb_credit_spread: bond_value / close - 1
    spread_raw = bond_val_w / close_w.replace(0, np.nan) - 1.0
    factors["cb_credit_spread"] = _cross_sectional_rank(spread_raw)

    # 3. cb_dist_to_conv: underlying_close / convert_price - 1
    # Positive = stock above conversion = in the money
    dist_raw = underlying_w / conv_price_w.replace(0, np.nan) - 1.0
    factors["cb_dist_to_conv"] = _cross_sectional_rank(dist_raw)

    n = sum(1 for v in factors.values() if not v.isna().all().all())
    logger.info("Computed %d/%d alpha factors", n, len(factors))
    return factors


def _compute_forward_returns(
    close_w: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    log_ret = np.log(close_w / close_w.shift(1))
    rows = []
    for h in horizons:
        fwd = log_ret.rolling(h).sum().shift(-h)
        stacked = fwd.stack().reset_index()
        stacked.columns = ["date", "symbol", "forward_return"]
        stacked["horizon"] = h
        rows.append(stacked)
    return pd.concat(rows, ignore_index=True)


def _compute_ic(
    factor_wide: pd.DataFrame,
    fwd: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
    min_sym: int = MIN_SYMBOLS,
) -> dict:
    fwd_h = fwd[fwd["horizon"] == horizon].copy()
    fwd_h["date"] = pd.to_datetime(fwd_h["date"])

    fs = factor_wide.stack().reset_index()
    fs.columns = ["date", "symbol", "fv"]
    fs["date"] = pd.to_datetime(fs["date"])

    merged = fs.merge(fwd_h, on=["date", "symbol"], how="inner")
    if merged.empty:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
        }

    ics = []
    for _, grp in merged.groupby("date"):
        valid = grp[["fv", "forward_return"]].dropna()
        if len(valid) < min_sym:
            continue
        ic, _ = spearmanr(valid["fv"], valid["forward_return"])
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) else np.nan
    ic_std = float(np.nanstd(ics_arr)) if len(ics_arr) else np.nan
    ic_ir = mean_ic / ic_std if ic_std and ic_std > 0 else np.nan
    win_rate = float(np.mean(ics_arr > 0)) if len(ics_arr) else np.nan

    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "win_rate": win_rate,
        "n_dates": len(ics_arr),
    }


def run_period(
    factors: dict[str, pd.DataFrame],
    fwd: pd.DataFrame,
    label: str,
    start: str,
    end: str,
) -> list[dict]:
    sd = pd.Timestamp(start)
    ed = pd.Timestamp(end)
    results = []
    for fname, fwide in factors.items():
        fperiod = fwide.loc[sd:ed]
        if fperiod.empty:
            continue
        for h in FORWARD_HORIZONS:
            r = _compute_ic(fperiod, fwd, h, fname)
            r["period"] = label
            results.append(r)
    return results


def _fmt(v, style="ic"):
    if isinstance(v, float) and np.isnan(v):
        return "-"
    if style == "ic":
        return f"{v:+.4f}"
    if style == "ir":
        return f"{v:+.3f}"
    if style == "wr":
        return f"{v:.0%}"
    if style == "n":
        return f"{int(v)}"
    return str(v)


def main():
    print("=" * 90)
    print("  CB Alpha — 3 Novel Factor IC Evaluation (A1)")
    print(f"  IS: {IS_START} -> {IS_END}  |  OOS: {OOS_START} -> {OOS_END}")
    print(f"  Horizons: {FORWARD_HORIZONS}d forward CB log returns")
    print("=" * 90)

    cb_df = _load_cb_daily()
    factors = compute_factors(cb_df)

    close_w = _to_wide(cb_df, "close")
    fwd_all = _compute_forward_returns(close_w, FORWARD_HORIZONS)

    is_r = run_period(factors, fwd_all, "IS", IS_START, IS_END)
    oos_r = run_period(factors, fwd_all, "OOS", OOS_START, OOS_END)

    df_r = pd.DataFrame(is_r + oos_r)
    if df_r.empty:
        logger.error("No results")
        sys.exit(1)

    # Print
    print(
        f"\n{'Factor':<20s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s}  "
        f"{'10d IC':>8s} {'10d IR':>7s} {'10d W':>7s}  "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'N':>5s}"
    )
    print("-" * 98)

    report_lines = [
        "# CB Alpha — 3 Novel Factor IC Evaluation",
        "",
        f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**IS**: {IS_START} -> {IS_END}  |  **OOS**: {OOS_START} -> {OOS_END}",
        "**Method**: Cross-sectional Spearman rank IC",
        "",
        "## Factor Definitions",
        "",
        "| Factor | Description | Formula |",
        "|--------|-------------|---------|",
        "| `cb_rv_skew` | RV skew | CB 60d vol / underlying 60d vol - 1, cross-sectional rank |",
        "| `cb_credit_spread` | Credit spread | bond_value / close - 1, cross-sectional rank |",
        "| `cb_dist_to_conv` | Distance to conversion | underlying_close / convert_price - 1, cross-sectional rank |",
        "",
        "## Results",
        "",
        "| Factor | Period | 5d IC | 5d IR | 5d Win | 10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |",
        "|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|",
    ]

    for period in ["IS", "OOS"]:
        sub_p = df_r[df_r["period"] == period]
        for fname in sorted(sub_p["factor"].unique()):
            sub = sub_p[sub_p["factor"] == fname]
            parts = []
            for h in FORWARD_HORIZONS:
                r = sub[sub["horizon"] == h]
                if r.empty:
                    parts.extend(["-", "-", "-"])
                    continue
                row = r.iloc[0]
                parts.extend(
                    [
                        _fmt(row["mean_ic"], "ic"),
                        _fmt(row["ic_ir"], "ir"),
                        _fmt(row["win_rate"], "wr"),
                    ]
                )
            n_val = (
                sub[sub["horizon"] == 5].iloc[0]["n_dates"]
                if len(sub[sub["horizon"] == 5])
                else 0
            )
            n_str = _fmt(n_val, "n")
            print(
                f"{fname:<20s} {period:<4s} "
                f"{parts[0]:>8s} {parts[1]:>7s} {parts[2]:>7s}  "
                f"{parts[3]:>8s} {parts[4]:>7s} {parts[5]:>7s}  "
                f"{parts[6]:>8s} {parts[7]:>7s} {parts[8]:>7s} {n_str:>5s}"
            )
            report_lines.append(
                f"| `{fname}` | {period} | {' | '.join(parts)} | {n_str} |"
            )

    # Decay analysis
    report_lines.append("")
    report_lines.append("## IS→OOS Decay Analysis")
    report_lines.append("")
    report_lines.append("| Factor | Horizon | IS IC | OOS IC | Decay | Verdict |")
    report_lines.append("|--------|---------|-------|--------|-------|---------|")
    for fname in sorted(df_r["factor"].unique()):
        for h in FORWARD_HORIZONS:
            is_row = df_r[
                (df_r["factor"] == fname)
                & (df_r["period"] == "IS")
                & (df_r["horizon"] == h)
            ]
            oos_row = df_r[
                (df_r["factor"] == fname)
                & (df_r["period"] == "OOS")
                & (df_r["horizon"] == h)
            ]
            if is_row.empty or oos_row.empty:
                continue
            is_ic = is_row.iloc[0]["mean_ic"]
            oos_ic = oos_row.iloc[0]["mean_ic"]
            if np.isnan(is_ic) or np.isnan(oos_ic):
                continue
            decay = (is_ic - oos_ic) / abs(is_ic) if abs(is_ic) > 0.001 else 0
            v = (
                "PASS"
                if abs(oos_ic) >= 0.01 and abs(decay) < 1.5
                else "WEAK"
                if abs(oos_ic) < 0.01
                else "OVERFIT"
            )
            report_lines.append(
                f"| `{fname}` | {h}d | `{is_ic:+.4f}` | `{oos_ic:+.4f}` | "
                f"{decay:+.0%} | {v} |"
            )

    # Save
    md_path = REPORT_DIR / "cb_alpha_ic.md"
    md_path.write_text("\n".join(report_lines), encoding="utf-8")
    csv_path = REPORT_DIR / "cb_alpha_ic.csv"
    df_r.to_csv(csv_path, index=False)
    print(f"\nReport: {md_path}")
    print(f"CSV:    {csv_path}")


if __name__ == "__main__":
    main()
