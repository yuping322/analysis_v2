#!/usr/bin/env python3
"""Convertible Bond (CB) Factor IC Evaluation — Cross-sectional Spearman Rank

9-factor evaluation across 2 stock-type factors (underlying_momentum/reversal)
and 7 CB-specific factors (premium, premium_5d, delta, double_low, ytm, convexity,
liquidity).

Data: data/cb/cb_daily.parquet (CB daily, 2023-01→2026-07, ~600 bonds/day)

IS:  2023-01 → 2025-06
OOS: 2025-07 → 2026-06
Forward horizons: 5d, 10d, 20d (CB close log returns)

Known pitfalls (from prior research):
  cb_double_low IS ICIR=+0.72 → OOS=+0.004  (overfit)
  cb_ytm       IS ICIR=+0.53 → OOS=-0.003  (overfit)

Includes rolling IS (year-by-year) to catch overfitting patterns.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[1]
_PROJECT = _ANALYSIS_V2.parent
sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_cb")

# ── Paths ──
CB_DAILY_PATH = _PROJECT / "data" / "cb" / "cb_daily.parquet"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ──
IS_START, IS_END = "2023-01-01", "2025-06-30"
OOS_START, OOS_END = "2025-07-01", "2026-06-30"
FORWARD_HORIZONS = [5, 10, 20]
MIN_SYMBOLS_PER_DATE = 10  # skip dates with fewer active bonds

# ── Factor definitions (name, description, compute_key, category) ──
FACTOR_DEFS = [
    (
        "cb_underlying_momentum",
        "Underlying momentum 20d",
        "underlying_momentum",
        "stock",
    ),
    (
        "cb_underlying_reversal",
        "Underlying reversal 5d",
        "underlying_reversal",
        "stock",
    ),
    ("cb_premium", "Conversion premium (negated)", "premium", "cb"),
    ("cb_premium_5d", "Premium 5d change (negated)", "premium_5d", "cb"),
    ("cb_delta", "Delta (conv_value/(conv_value+bond_value))", "delta", "cb"),
    ("cb_double_low", "Double-low rank (price + premium)", "double_low", "cb"),
    ("cb_ytm", "YTM proxy (-bond_premium)", "ytm", "cb"),
    ("cb_convexity", "Delta change over 20d", "convexity", "cb"),
    ("cb_liquidity", "Liquidity (20d avg amount)", "liquidity", "cb"),
]


# ═════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════


def _load_cb_daily() -> pd.DataFrame:
    """Load CB daily data from parquet. Returns long-format DataFrame."""
    if not CB_DAILY_PATH.exists():
        logger.error("CB daily parquet not found: %s", CB_DAILY_PATH)
        sys.exit(1)
    df = pd.read_parquet(CB_DAILY_PATH)
    df["date"] = pd.to_datetime(df["date"])
    required = [
        "date",
        "symbol",
        "close",
        "underlying_close",
        "conversion_premium",
        "bond_premium",
        "conversion_value",
        "bond_value",
    ]
    missing = set(required) - set(df.columns)
    if missing:
        logger.error("Missing columns in CB daily: %s", missing)
        sys.exit(1)
    logger.info(
        "Loaded CB daily: %d rows, %d symbols, %d dates",
        len(df),
        df["symbol"].nunique(),
        df["date"].nunique(),
    )
    return df


def _to_wide(
    df: pd.DataFrame, value_col: str, date_col: str = "date", symbol_col: str = "symbol"
) -> pd.DataFrame:
    """Pivot long-format to wide (date x symbol)."""
    wide = df.pivot_table(
        index=date_col, columns=symbol_col, values=value_col, aggfunc="first"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


# ═════════════════════════════════════════════════════════════════════════
# Forward returns
# ═════════════════════════════════════════════════════════════════════════


def _compute_forward_returns(
    close_wide: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    """Compute forward log returns from wide close DataFrame.

    Returns long-format: date, symbol, forward_return, horizon.
    """
    log_ret = np.log(close_wide / close_wide.shift(1))
    rows = []
    for h in horizons:
        fwd = log_ret.rolling(h).sum().shift(-h)
        stacked = fwd.stack().reset_index()
        stacked.columns = ["date", "symbol", "forward_return"]
        stacked["horizon"] = h
        rows.append(stacked)
    return pd.concat(rows, ignore_index=True)


# ═════════════════════════════════════════════════════════════════════════
# Factor computation
# ═════════════════════════════════════════════════════════════════════════


def _cross_sectional_rank(wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank per date (average method, NaN-safe)."""
    return wide.apply(
        lambda row: pd.Series(
            rankdata(row.values, method="average", nan_policy="omit"),
            index=row.index,
        ),
        axis=1,
    )


def compute_all_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute all 9 factors. Returns dict factor_name → wide DataFrame.

    cb_liquidity is flagged 'data pending' — CB parquet lacks amount/volume.
    """
    # Pivot key columns to wide
    close_wide = _to_wide(df, "close")
    underlying_wide = _to_wide(df, "underlying_close")
    premium_wide = _to_wide(df, "conversion_premium")
    bond_premium_wide = _to_wide(df, "bond_premium")
    conv_value_wide = _to_wide(df, "conversion_value")
    bond_value_wide = _to_wide(df, "bond_value")

    factors: dict[str, pd.DataFrame] = {}

    # ── Stock-type factors ──
    # cb_underlying_momentum: rank(close / close_shift(20) - 1)
    mom = underlying_wide / underlying_wide.shift(20) - 1.0
    factors["cb_underlying_momentum"] = _cross_sectional_rank(mom)

    # cb_underlying_reversal: rank(-(close / close_shift(5) - 1))
    rev = underlying_wide / underlying_wide.shift(5) - 1.0
    factors["cb_underlying_reversal"] = _cross_sectional_rank(-rev)

    # ── CB-specific factors ──
    # cb_premium: rank(-conversion_premium)
    factors["cb_premium"] = _cross_sectional_rank(-premium_wide)

    # cb_premium_5d: rank(-(premium - premium_shift(5)))
    prem_delta = premium_wide.diff(5)
    factors["cb_premium_5d"] = _cross_sectional_rank(-prem_delta)

    # cb_delta: conv_value / (conv_value + bond_value), then rank
    delta_raw = conv_value_wide / (conv_value_wide + bond_value_wide.replace(0, np.nan))
    factors["cb_delta"] = _cross_sectional_rank(delta_raw)

    # cb_double_low: -rank(close_percentile + premium_percentile)
    # Percentile per date: 0 = cheapest/lowest premium
    close_pct = close_wide.rank(axis=1, pct=True, na_option="keep")
    prem_pct = premium_wide.rank(axis=1, pct=True, na_option="keep")
    double_low_raw = close_pct + prem_pct
    factors["cb_double_low"] = _cross_sectional_rank(-double_low_raw)

    # cb_ytm: rank(-bond_premium) — lower bond premium ≈ higher YTM
    factors["cb_ytm"] = _cross_sectional_rank(-bond_premium_wide)

    # cb_convexity: rank(delta(t) - delta(t-20))
    delta_convex = delta_raw.diff(20)
    factors["cb_convexity"] = _cross_sectional_rank(delta_convex)

    # cb_liquidity: DATA PENDING
    liq_frame = close_wide * np.nan
    factors["cb_liquidity"] = liq_frame

    n_computed = sum(1 for v in factors.values() if not v.isna().all().all())
    logger.info(
        "Computed %d/%d factors (1 marked data pending)", n_computed, len(factors)
    )
    return factors


# ═════════════════════════════════════════════════════════════════════════
# IC computation
# ═════════════════════════════════════════════════════════════════════════


def _compute_ic_dates(
    factor_wide: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
) -> dict:
    """Cross-sectional Spearman rank IC per date for one horizon."""
    fwd = fwd_returns[fwd_returns["horizon"] == horizon].copy()
    fwd["date"] = pd.to_datetime(fwd["date"])

    factor_stack = factor_wide.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])

    merged = factor_stack.merge(fwd, on=["date", "symbol"], how="inner")
    if merged.empty:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
            "period": "",
            "category": "",
        }

    ics = []
    for _, grp in merged.groupby("date"):
        valid = grp[["fv", "forward_return"]].dropna()
        if len(valid) < MIN_SYMBOLS_PER_DATE:
            continue
        ic, _ = spearmanr(valid["fv"], valid["forward_return"])
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_std = float(np.nanstd(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_ir = mean_ic / ic_std if ic_std and ic_std > 0 else np.nan
    win_rate = float(np.mean(ics_arr > 0)) if len(ics_arr) > 0 else np.nan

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
    fwd_returns: pd.DataFrame,
    label: str,
    start: str,
    end: str,
) -> list[dict]:
    """Run IC evaluation for all factors over one period."""
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    results = []
    for fname, fwide in factors.items():
        fperiod = fwide.loc[start_dt:end_dt]
        cat = next((fd[3] for fd in FACTOR_DEFS if fd[0] == fname), "cb")

        if fperiod.empty or fperiod.isna().all().all():
            for h in FORWARD_HORIZONS:
                results.append(
                    {
                        "factor": fname,
                        "horizon": h,
                        "mean_ic": np.nan,
                        "ic_ir": np.nan,
                        "win_rate": np.nan,
                        "n_dates": 0,
                        "period": label,
                        "category": cat,
                        "status": "data_pending",
                    }
                )
            continue

        for h in FORWARD_HORIZONS:
            ic = _compute_ic_dates(fperiod, fwd_returns, h, fname)
            ic["period"] = label
            ic["category"] = cat
            ic["status"] = "ok"
            results.append(ic)

    return results


def run_rolling_is(
    factors: dict[str, pd.DataFrame], fwd_returns: pd.DataFrame
) -> list[dict]:
    """Rolling IS: year-by-year IS to detect overfitting."""
    years = [
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025-H1", "2025-01-01", "2025-06-30"),
    ]
    all_rolling = []
    for label, s, e in years:
        results = run_period(factors, fwd_returns, label, s, e)
        all_rolling.extend(results)
    return all_rolling


# ═════════════════════════════════════════════════════════════════════════
# Report formatting
# ═════════════════════════════════════════════════════════════════════════


def _fmt(val, style="ic"):
    """Format a single value for display."""
    if isinstance(val, float) and np.isnan(val):
        return "-"
    if style == "ic":
        return f"{val:+.4f}"
    if style == "ir":
        return f"{val:+.3f}"
    if style == "wr":
        return f"{val:.0%}"
    if style == "n":
        return f"{int(val)}"
    return str(val)


def _val_from_row(sub, horizon, col):
    """Extract a value from a subset for a given horizon."""
    r = sub[sub["horizon"] == horizon]
    if r.empty:
        return np.nan
    return r.iloc[0][col]


def print_results(df_r: pd.DataFrame, title: str) -> None:
    """Print formatted IC table for a DataFrame."""
    for period in sorted(df_r["period"].unique()):
        sub_all = df_r[df_r["period"] == period]
        if sub_all.empty:
            continue
        print(f"\n{'─' * 100}")
        print(f"  {title} — {period}")
        print(f"{'─' * 100}")
        header = (
            f"{'Factor':<28s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s}"
            f"  {'10d IC':>8s} {'10d IR':>7s} {'10d W':>7s}"
            f"  {'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'N':>5s}"
        )
        print(header)
        print("-" * len(header))

        for fname in sorted(sub_all["factor"].unique()):
            sub = sub_all[sub_all["factor"] == fname]
            status = sub["status"].iloc[0] if "status" in sub.columns else "ok"
            if status == "data_pending":
                print(
                    f"{fname:<28s} {'[data pending - no amount/volume in CB parquet]'}"
                )
                continue

            vals = {}
            for h in [5, 10, 20]:
                for col, st_ in [
                    ("mean_ic", "ic"),
                    ("ic_ir", "ir"),
                    ("win_rate", "wr"),
                ]:
                    v = _val_from_row(sub, h, col)
                    vals[f"{col}_{h}"] = v if not np.isnan(v) else np.nan

            def _s(key, style):
                v = vals.get(key, np.nan)
                if isinstance(v, float) and np.isnan(v):
                    return "-"
                return _fmt(v, style)

            print(
                f"{fname:<28s} "
                f"{_s('mean_ic_5', 'ic'):>8s} {_s('ic_ir_5', 'ir'):>7s} "
                f"{_s('win_rate_5', 'wr'):>7s}  "
                f"{_s('mean_ic_10', 'ic'):>8s} {_s('ic_ir_10', 'ir'):>7s} "
                f"{_s('win_rate_10', 'wr'):>7s}  "
                f"{_s('mean_ic_20', 'ic'):>8s} {_s('ic_ir_20', 'ir'):>7s} "
                f"{_s('win_rate_20', 'wr'):>7s} "
                f"{_fmt(_val_from_row(sub, 5, 'n_dates'), 'n'):>5s}"
            )


def build_md_report(df_is_oos: pd.DataFrame, df_rolling: pd.DataFrame) -> str:
    """Build Markdown report string."""
    report_date = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Convertible Bond Factors — IC Evaluation Report",
        "",
        f"**Generated**: {report_date}",
        "**Data**: `data/cb/cb_daily.parquet`",
        f"**IS**: {IS_START} → {IS_END} | **OOS**: {OOS_START} → {OOS_END}",
        "**Horizons**: 5d / 10d / 20d forward CB log returns",
        "**IC method**: Cross-sectional Spearman rank IC per date",
        "",
        "## Factor Definitions",
        "",
        "| Factor | Description | Data Source |",
        "|--------|-------------|-------------|",
    ]
    for fname, desc, _, cat in FACTOR_DEFS:
        src = "CB underlying_close" if cat == "stock" else "CB daily"
        lines.append(f"| `{fname}` | {desc} | {src} |")

    lines += [
        "",
        "## Primary Results: IS vs OOS",
        "",
        (
            "| Factor | Period | 5d IC | 5d IR | 5d Win | "
            "10d IC | 10d IR | 10d Win | 20d IC | 20d IR | 20d Win | N |"
        ),
        (
            "|--------|--------|-------|-------|--------|"
            "--------|--------|---------|--------|--------|---------|---|"
        ),
    ]

    for period in ["IS", "OOS"]:
        sub_all = df_is_oos[df_is_oos["period"] == period]
        for fname in sorted(sub_all["factor"].unique()):
            sub = sub_all[sub_all["factor"] == fname]
            status = sub["status"].iloc[0] if "status" in sub.columns else "ok"

            if status == "data_pending":
                n_str = "0 (pending)"
                row = f"| `{fname}` | {period} | - | - | - | - | - | - | - | - | - | {n_str} |"
            else:
                parts = []
                for h in [5, 10, 20]:
                    for col, st_ in [
                        ("mean_ic", "ic"),
                        ("ic_ir", "ir"),
                        ("win_rate", "wr"),
                    ]:
                        v = _val_from_row(sub, h, col)
                        parts.append(_fmt(v if not np.isnan(v) else np.nan, st_))
                n_str = _fmt(_val_from_row(sub, 5, "n_dates"), "n")
                row = f"| `{fname}` | {period} | {' | '.join(parts)} | {n_str} |"
            lines.append(row)

    # Rolling IS section
    if not df_rolling.empty:
        lines += [
            "",
            "## Rolling IS Evaluation (Year by Year)",
            "",
            "> Purpose: detect overfitting by comparing each year's IS IC "
            "to the final OOS period.",
            "",
            (
                "| Factor | Period | 5d IC | 5d IR | 5d Win | "
                "20d IC | 20d IR | 20d Win | N |"
            ),
            (
                "|--------|--------|-------|-------|--------|"
                "--------|--------|---------|---|"
            ),
        ]
        for period in sorted(df_rolling["period"].unique()):
            sub_p = df_rolling[df_rolling["period"] == period]
            for fname in sorted(sub_p["factor"].unique()):
                sub = sub_p[sub_p["factor"] == fname]
                st = sub["status"].iloc[0] if "status" in sub.columns else "ok"
                if st == "data_pending":
                    row = f"| `{fname}` | {period} | - | - | - | - | - | - | - |"
                else:
                    parts = []
                    for h in [5, 20]:
                        for col, st_ in [
                            ("mean_ic", "ic"),
                            ("ic_ir", "ir"),
                            ("win_rate", "wr"),
                        ]:
                            v = _val_from_row(sub, h, col)
                            parts.append(_fmt(v if not np.isnan(v) else np.nan, st_))
                    n_v = _val_from_row(sub, 5, "n_dates")
                    n_str = _fmt(n_v if not np.isnan(n_v) else np.nan, "n")
                    row = f"| `{fname}` | {period} | {' | '.join(parts)} | {n_str} |"
                lines.append(row)

    lines += [
        "",
        "## Known Pitfalls (from prior research)",
        "",
        "- **cb_double_low**: IS ICIR=+0.72 → OOS=+0.004 — classic overfit.",
        "  Rolling IS should show declining IC by year.",
        "- **cb_ytm**: IS ICIR=+0.53 → OOS=-0.003 — classic overfit.",
        "  Any positive rolling IS IC may degrade in the next year.",
        "- **cb_underlying_momentum**: prior IS ICIR=-0.13 → "
        "OOS=-0.41 — OOS stronger. Negative sign is unusual; "
        "verify direction.",
        "",
        "## Data Caveats",
        "",
        f"- CB daily data: `{CB_DAILY_PATH}`",
        "- **cb_liquidity**: `data_pending` — CB daily parquet lacks "
        "`amount`/`volume` columns.",
        "  Requires alternate data source (AKShare bond_cb_jsl or "
        "Tushare cb_daily with turnover).",
        "- Stock-type factors use `underlying_close` from CB data "
        "(not from separate stock parquet).",
        "",
    ]

    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 100)
    print("  Convertible Bond Factor IC Evaluation")
    print(f"  Data: {CB_DAILY_PATH}")
    print(f"  IS: {IS_START} → {IS_END}  |  OOS: {OOS_START} → {OOS_END}")
    print(f"  Horizons: {FORWARD_HORIZONS}-day forward CB returns")
    print("  Method: Cross-sectional Spearman rank IC")
    print("=" * 100)

    # Load data
    cb_df = _load_cb_daily()

    # Forward returns from CB close
    close_wide = _to_wide(cb_df, "close")
    logger.info("Close wide: %d dates x %d symbols", *close_wide.shape)
    fwd_returns = _compute_forward_returns(close_wide, FORWARD_HORIZONS)
    logger.info("Forward returns: %d rows", len(fwd_returns))

    # Compute all factors
    factors = compute_all_factors(cb_df)

    # IS evaluation
    logger.info("IS evaluation (%s → %s)...", IS_START, IS_END)
    is_results = run_period(factors, fwd_returns, "IS", IS_START, IS_END)

    # OOS evaluation
    logger.info("OOS evaluation (%s → %s)...", OOS_START, OOS_END)
    oos_results = run_period(factors, fwd_returns, "OOS", OOS_START, OOS_END)

    # Rolling IS evaluation
    logger.info("Rolling IS evaluation...")
    rolling_results = run_rolling_is(factors, fwd_returns)

    # Combine
    df_r = pd.DataFrame(is_results + oos_results + rolling_results)
    df_is_oos = df_r[df_r["period"].isin(["IS", "OOS"])].copy()
    df_rolling = df_r[~df_r["period"].isin(["IS", "OOS"])].copy()

    # Print
    print_results(df_is_oos, "CB Factors IC Evaluation")

    if not df_rolling.empty:
        print("\n" + "=" * 100)
        print("  Rolling IS Evaluation (Year by Year)")
        print("  Purpose: detect overfitting — declining IC across years = warning")
        print("=" * 100)
        print_results(df_rolling, "Rolling IS")

    # Write reports
    md_report = build_md_report(df_is_oos, df_rolling)
    md_path = REPORT_DIR / "cb_factors_ic.md"
    md_path.write_text(md_report, encoding="utf-8")
    logger.info("Markdown report: %s", md_path)

    csv_path = REPORT_DIR / "cb_factors_ic.csv"
    df_r.to_csv(csv_path, index=False)
    logger.info("CSV: %s", csv_path)

    # Summary counts
    ok_count = (df_r["status"] == "ok").sum()
    pending_count = (df_r.get("status", "") == "data_pending").sum()
    print(f"\nResults: {ok_count} rows computed, {pending_count} data_pending")
    print(f"Report: {md_path}")
    print(f"CSV:    {csv_path}")


if __name__ == "__main__":
    main()
