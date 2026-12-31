#!/usr/bin/env python3
"""B+1: 筹码分布 Daily-Level Cost Distribution — VWAP-based IC Evaluation

Original B+1 target: tick-level cost distribution → blocked (no tick/intraday data).
Practical alternative: daily-level cost estimation using VWAP and volume profile.

4 factors:
  chip_vwap_gap_20d  — (close - vwap_sma20) / vwap_sma20 : distance from avg cost
  chip_vwap_gap_60d  — same with 60d window
  chip_turnover_z    — turnover 20d z-score : volume intensity signal
  chip_cost_depth    — (vwap - min_20d) / (max_20d - min_20d) : cost position in range

IS: 2024-01 → 2025-12  |  OOS: 2026-01 → 2026-06
IC: Cross-sectional Spearman rank, 5d/10d/20d forward returns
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
logger = logging.getLogger("eval_chip_vwap")

STOCKS_DIR = _PROJECT / "data" / "stocks"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 10, 20]
MAX_STOCKS = 500
MIN_SYMBOLS = 10

FACTOR_DEFS = [
    ("chip_vwap_gap_20d", "VWAP gap 20d: (close - vwap_sma20) / vwap_sma20"),
    ("chip_vwap_gap_60d", "VWAP gap 60d: (close - vwap_sma60) / vwap_sma60"),
    ("chip_turnover_z", "Turnover z-score: (turnover - sma20) / std20"),
    ("chip_cost_depth", "Cost depth: (vwap - min20d) / (max20d - min20d)"),
]


def _load_stocks(
    start: str, end: str, max_stocks: int = MAX_STOCKS
) -> pd.DataFrame | None:
    paths = (
        sorted(STOCKS_DIR.glob("sh_*.parquet"))[: max_stocks // 2]
        + sorted(STOCKS_DIR.glob("sz_*.parquet"))[: max_stocks // 2]
    )
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(
                p,
                columns=[
                    "trade_date",
                    "stock_code",
                    "close",
                    "vwap",
                    "turnover",
                    "volume",
                ],
            )
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty or df["vwap"].dropna().empty:
            continue
        df["stock_code"] = df["stock_code"].apply(lambda s: str(s).replace(".", "_"))
        dfs.append(df)
    if not dfs:
        return None
    all_df = pd.concat(dfs, ignore_index=True)
    logger.info(
        "Loaded %d stocks, %d rows", all_df["stock_code"].nunique(), len(all_df)
    )
    return all_df


def _to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = df.pivot_table(
        index="trade_date", columns="stock_code", values=col, aggfunc="last"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _cs_rank(wide: pd.DataFrame) -> pd.DataFrame:
    return wide.apply(
        lambda row: pd.Series(
            pd.Series(row.values).rank(pct=True, na_option="keep").values,
            index=row.index,
        ),
        axis=1,
    )


def compute_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close_w = _to_wide(df, "close")
    vwap_w = _to_wide(df, "vwap")
    turnover_w = _to_wide(df, "turnover")

    factors: dict[str, pd.DataFrame] = {}

    # 1. chip_vwap_gap_20d: (close - vwap_sma20) / vwap_sma20
    vwap_sma20 = vwap_w.rolling(20, min_periods=5).mean()
    gap20 = (close_w - vwap_sma20) / vwap_sma20.replace(0, np.nan)
    factors["chip_vwap_gap_20d"] = _cs_rank(
        -gap20
    )  # reversal: price below VWAP = buy signal

    # 2. chip_vwap_gap_60d
    vwap_sma60 = vwap_w.rolling(60, min_periods=20).mean()
    gap60 = (close_w - vwap_sma60) / vwap_sma60.replace(0, np.nan)
    factors["chip_vwap_gap_60d"] = _cs_rank(-gap60)

    # 3. chip_turnover_z: (turnover - sma20) / std20
    t_sma = turnover_w.rolling(20, min_periods=10).mean()
    t_std = turnover_w.rolling(20, min_periods=10).std()
    t_z = (turnover_w - t_sma) / t_std.replace(0, np.nan)
    factors["chip_turnover_z"] = _cs_rank(t_z)  # high turnover = attention signal

    # 4. chip_cost_depth: (vwap - min20) / (max20 - min20)
    c_min = close_w.rolling(20, min_periods=10).min()
    c_max = close_w.rolling(20, min_periods=10).max()
    depth = (vwap_w - c_min) / (c_max - c_min).replace(0, np.nan)
    factors["chip_cost_depth"] = _cs_rank(depth)  # VWAP position in range

    n = sum(1 for v in factors.values() if not v.isna().all().all())
    logger.info("Computed %d/%d chip factors", n, len(factors))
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
    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": mean_ic / ic_std if ic_std and ic_std > 0 else np.nan,
        "win_rate": float(np.mean(ics_arr > 0)) if len(ics_arr) else np.nan,
        "n_dates": len(ics_arr),
    }


def run_period(
    factors: dict[str, pd.DataFrame],
    fwd: pd.DataFrame,
    label: str,
    start: str,
    end: str,
) -> list[dict]:
    sd, ed = pd.Timestamp(start), pd.Timestamp(end)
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
    print("=" * 95)
    print("  B+1: Chip Distribution — Daily VWAP Cost IC Evaluation")
    print(
        "  Note: tick-level blocked; using daily VWAP+turnover as practical alternative"
    )
    print(f"  IS: {IS_START} -> {IS_END}  |  OOS: {OOS_START} -> {OOS_END}")
    print("=" * 95)

    df_all = _load_stocks("2024-01-01", "2026-06-30")
    if df_all is None:
        logger.error("No stock data")
        sys.exit(1)

    factors = compute_factors(df_all)
    close_w = _to_wide(df_all, "close")
    fwd_all = _compute_forward_returns(close_w, FORWARD_HORIZONS)

    is_r = run_period(factors, fwd_all, "IS", IS_START, IS_END)
    oos_r = run_period(factors, fwd_all, "OOS", OOS_START, OOS_END)

    df_r = pd.DataFrame(is_r + oos_r)
    if df_r.empty:
        logger.error("No results")
        sys.exit(1)

    print(
        f"\n{'Factor':<22s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>6s}  "
        f"{'10d IC':>8s} {'10d IR':>7s} {'10d W':>6s}  "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d W':>6s} {'N':>5s}"
    )
    print("-" * 98)

    report_lines = [
        "# B+1: Chip Distribution — Daily VWAP Cost IC Evaluation",
        "",
        f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**IS**: {IS_START} -> {IS_END} | **OOS**: {OOS_START} -> {OOS_END}",
        f"**Stocks**: up to {MAX_STOCKS} | **Method**: Cross-sectional Spearman rank IC",
        "",
        "> ⚠️ Original B+1 target (tick-level CPV) blocked: no tick/intraday data on disk.",
        "> This is the practical daily-level alternative using VWAP and turnover.",
        "",
        "## Factor Definitions",
        "",
        "| Factor | Description |",
        "|--------|-------------|",
        "| `chip_vwap_gap_20d` | (close - vwap_sma20) / vwap_sma20, ranked |",
        "| `chip_vwap_gap_60d` | (close - vwap_sma60) / vwap_sma60, ranked |",
        "| `chip_turnover_z` | (turnover - sma20) / std20, ranked |",
        "| `chip_cost_depth` | (vwap - min20d) / (max20d - min20d), ranked |",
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
            n_v = (
                sub[sub["horizon"] == 5].iloc[0]["n_dates"]
                if len(sub[sub["horizon"] == 5])
                else 0
            )
            n_str = _fmt(n_v, "n")
            print(
                f"{fname:<22s} {period:<4s} "
                f"{parts[0]:>8s} {parts[1]:>7s} {parts[2]:>6s}  "
                f"{parts[3]:>8s} {parts[4]:>7s} {parts[5]:>6s}  "
                f"{parts[6]:>8s} {parts[7]:>7s} {parts[8]:>6s} {n_str:>5s}"
            )
            report_lines.append(
                f"| `{fname}` | {period} | {' | '.join(parts)} | {n_str} |"
            )

    # Decay analysis
    report_lines.append("")
    report_lines.append("## IS->OOS Decay")
    report_lines.append("")
    report_lines.append("| Factor | Horizon | IS IC | OOS IC | Decay | Verdict |")
    report_lines.append("|--------|---------|-------|--------|-------|---------|")
    for fname in sorted(df_r["factor"].unique()):
        for h in FORWARD_HORIZONS:
            is_r2 = df_r[
                (df_r["factor"] == fname)
                & (df_r["period"] == "IS")
                & (df_r["horizon"] == h)
            ]
            oos_r2 = df_r[
                (df_r["factor"] == fname)
                & (df_r["period"] == "OOS")
                & (df_r["horizon"] == h)
            ]
            if is_r2.empty or oos_r2.empty:
                continue
            is_ic = is_r2.iloc[0]["mean_ic"]
            oos_ic = oos_r2.iloc[0]["mean_ic"]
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
                f"| `{fname}` | {h}d | `{is_ic:+.4f}` | `{oos_ic:+.4f}` | {decay:+.0%} | {v} |"
            )

    report_lines += [
        "",
        "## Comparison with PRP/CYQK_C proxy",
        "",
        "- PRP: IS -0.079 -> OOS +0.031 (sign flip). Already in AV2 `chip_distribution`.",
        "- CYQK_C: OOS IC +0.014 (-75% decay). Weak.",
        "- chip_vwap_gap: daily VWAP alternative. Check whether decay < PRP.",
        "",
        "## Next Steps",
        "",
        "- If chip_vwap_gap OOS IC > 0.02, register as `chip_vwap` in AV2 FactorRegistry.",
        "- True tick-level cost distribution still needs tick data pipeline.",
    ]

    md_path = REPORT_DIR / "chip_daily_vwap_ic.md"
    md_path.write_text("\n".join(report_lines), encoding="utf-8")
    csv_path = REPORT_DIR / "chip_daily_vwap_ic.csv"
    df_r.to_csv(csv_path, index=False)
    print(f"\nReport: {md_path}")
    print(f"CSV:    {csv_path}")


if __name__ == "__main__":
    main()
