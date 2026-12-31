#!/usr/bin/env python3
"""CTA Cross-Asset Futures Basis Factor IC Evaluation (A2)

Evaluates three basis/term-structure factors using existing futures_cta data:
  cta_roll_proxy  — Roll yield proxy: (settle - close) / settle (daily basis)
  cta_oi_signal   — Open interest momentum: oi 20d % change
  cta_basis_z     — Basis z-score: (close/settle - 1) normalized over 60d

Commodities: I, CU, HC, FG, EB, SP, BU, AL, AG, SM, SF, PK, RM, A, PB
(all from analysis_v2/data_cache/futures_cta/)

IC method: Cross-sectional Spearman rank across commodities.
IS: 2022-01 → 2024-12  |  OOS: 2025-01 → 2026-06

Note: True roll_yield = log(F1/F2)/days_to_expiry requires multi-contract data.
      This evaluation uses single-contract proxies as a feasibility check.
      Multi-contract download from AKShare is the next step.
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
logger = logging.getLogger("eval_cta_basis")

FUTURES_DIR = _ANALYSIS_V2 / "data_cache" / "futures_cta"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IS_START, IS_END = "2022-01-01", "2024-12-31"
OOS_START, OOS_END = "2025-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 10, 20]
MIN_COMMODITIES = 5  # min number of commodities per date for cross-sectional IC

# Commodities to include (symbol: name)
COMMODITIES = {
    "I": "铁矿石",
    "CU": "沪铜",
    "HC": "热轧卷板",
    "FG": "玻璃",
    "EB": "苯乙烯",
    "SP": "纸浆",
    "BU": "沥青",
    "AL": "沪铝",
    "AG": "沪银",
    "SM": "硅锰",
    "SF": "硅铁",
    "PK": "花生",
    "RM": "菜粕",
    "A": "豆一",
    "PB": "铅",
}

FACTOR_DEFS = [
    ("cta_roll_proxy", "Roll proxy: (settle - close) / settle (daily)", "roll"),
    ("cta_oi_signal", "OI momentum: open_interest 20d pct change", "oi"),
    ("cta_basis_z", "Basis z-score: (close/settle-1) 60d zscore", "basis"),
]


def _load_all_futures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load close and settle wide panels for all commodities. Returns close_w, settle_w."""
    close_dict: dict[str, pd.Series] = {}
    settle_dict: dict[str, pd.Series] = {}
    oi_dict: dict[str, pd.Series] = {}

    for sym, name in COMMODITIES.items():
        fp = FUTURES_DIR / f"{sym}.parquet"
        if not fp.exists():
            logger.warning("%s (%s): file not found, skipped", sym, name)
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception as e:
            logger.warning("%s: read error %s", sym, e)
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        if "close" in df.columns:
            close_dict[sym] = df.set_index("date")["close"]
        if "settle" in df.columns:
            settle_dict[sym] = df.set_index("date")["settle"]
        if "open_interest" in df.columns:
            oi_dict[sym] = df.set_index("date")["open_interest"]

    close_w = pd.DataFrame(close_dict).sort_index()
    settle_w = pd.DataFrame(settle_dict).sort_index()
    oi_w = pd.DataFrame(oi_dict).sort_index()

    logger.info(
        "Loaded %d commodities: %d dates (%s to %s)",
        len(close_dict),
        len(close_w),
        str(close_w.index[0])[:10],
        str(close_w.index[-1])[:10],
    )
    return close_w, settle_w, oi_w


def compute_factors(
    close_w: pd.DataFrame, settle_w: pd.DataFrame, oi_w: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    factors: dict[str, pd.DataFrame] = {}

    # 1. cta_roll_proxy: (settle - close) / settle — daily basis
    # Positive settle > close = backwardation (bullish for long-only roll)
    roll_raw = (settle_w - close_w) / settle_w.replace(0, np.nan)
    factors["cta_roll_proxy"] = roll_raw

    # 2. cta_oi_signal: open_interest 20d pct change
    oi_chg = oi_w.pct_change(20)
    factors["cta_oi_signal"] = oi_chg

    # 3. cta_basis_z: (close/settle - 1) normalized in 60d rolling window
    basis_raw = close_w / settle_w.replace(0, np.nan) - 1.0
    basis_mean = basis_raw.rolling(60, min_periods=20).mean()
    basis_std = basis_raw.rolling(60, min_periods=20).std()
    basis_z = (basis_raw - basis_mean) / basis_std.replace(0, np.nan)
    factors["cta_basis_z"] = basis_z

    n = sum(1 for v in factors.values() if not v.isna().all().all())
    logger.info("Computed %d/%d CTA basis factors", n, len(factors))
    return factors


def _compute_forward_returns(close_w: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Forward log returns for each commodity."""
    log_ret = np.log(close_w / close_w.shift(1))
    return {h: log_ret.rolling(h).sum().shift(-h) for h in FORWARD_HORIZONS}


def _cross_sectional_rank(wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank (percentile) per date."""
    return wide.apply(
        lambda row: pd.Series(
            pd.Series(row.values).rank(pct=True, na_option="keep").values,
            index=row.index,
        ),
        axis=1,
    )


def _compute_ic(
    factor_wide: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
    min_sym: int = MIN_COMMODITIES,
) -> dict:
    common = factor_wide.index.intersection(fwd_ret.index)
    ics = []
    for dt in common:
        fv = factor_wide.loc[dt].dropna()
        fr = fwd_ret.loc[dt].dropna()
        both = fv.index.intersection(fr.index)
        if len(both) < min_sym:
            continue
        x = fv[both].values.astype(float)
        y = fr[both].values.astype(float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        ic, _ = spearmanr(x, y)
        if not np.isnan(ic):
            ics.append(ic)

    ics_arr = np.array(ics)
    if len(ics_arr) == 0:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
        }

    mean_ic = float(np.nanmean(ics_arr))
    ic_std = float(np.nanstd(ics_arr))
    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": mean_ic / ic_std if ic_std > 1e-12 else 0.0,
        "win_rate": float(np.mean(ics_arr > 0)),
        "n_dates": len(ics_arr),
    }


def run_period(
    factors: dict[str, pd.DataFrame],
    fwd: dict[int, pd.DataFrame],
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
            r = _compute_ic(fperiod, fwd[h], h, fname)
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


def _commodity_summary(close_w: pd.DataFrame, settle_w: pd.DataFrame) -> str:
    lines = [
        "| Symbol | Name | Rows | Avg Basis (settle-close)/settle | Direction |",
        "|--------|------|------|-------------------------------|-----------|",
    ]
    for sym, name in COMMODITIES.items():
        if sym not in close_w.columns:
            continue
        n = close_w[sym].dropna().shape[0]
        if sym in settle_w.columns:
            basis = (settle_w[sym] - close_w[sym]) / settle_w[sym].replace(0, np.nan)
            avg_b = basis.mean()
            direction = "backwardation" if avg_b > 0 else "contango"
            lines.append(f"| {sym} | {name} | {n} | {avg_b:+.4f} | {direction} |")
        else:
            lines.append(f"| {sym} | {name} | {n} | - | no settle data |")
    return "\n".join(lines)


def main():
    print("=" * 90)
    print("  CTA Cross-Asset Futures Basis Factor IC Evaluation (A2)")
    print(f"  Commodities: {len(COMMODITIES)} ({', '.join(COMMODITIES)})")
    print(f"  IS: {IS_START} -> {IS_END}  |  OOS: {OOS_START} -> {OOS_END}")
    print("  NOTE: single-contract proxy (true roll_yield needs multi-contract data)")
    print("=" * 90)

    close_w, settle_w, oi_w = _load_all_futures()
    if close_w.empty:
        logger.error("No futures data loaded")
        sys.exit(1)

    factors = compute_factors(close_w, settle_w, oi_w)
    fwd = _compute_forward_returns(close_w)

    is_r = run_period(factors, fwd, "IS", IS_START, IS_END)
    oos_r = run_period(factors, fwd, "OOS", OOS_START, OOS_END)

    df_r = pd.DataFrame(is_r + oos_r)
    if df_r.empty:
        logger.error("No results")
        sys.exit(1)

    # Print cross-sectional rank IC
    print("\n[Cross-sectional rank IC — commodity level]")
    print(
        f"\n{'Factor':<18s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>6s}  "
        f"{'10d IC':>8s} {'10d IR':>7s} {'10d W':>6s}  "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d W':>6s} {'N':>5s}"
    )
    print("-" * 98)

    report_lines = [
        "# CTA Cross-Asset Futures Basis — IC Evaluation (A2)",
        "",
        f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**IS**: {IS_START} -> {IS_END}  |  **OOS**: {OOS_START} -> {OOS_END}",
        f"**Commodities**: {len([c for c in COMMODITIES if c in close_w.columns])}",
        "**Method**: Cross-sectional Spearman rank IC across commodities",
        "",
        "> ⚠️ Single-contract proxy evaluation. True roll_yield requires F1/F2 multi-contract data.",
        "",
        "## Commodity Universe",
        "",
        _commodity_summary(close_w, settle_w),
        "",
        "## Factor Definitions",
        "",
        "| Factor | Description | Formula |",
        "|--------|-------------|---------|",
        "| `cta_roll_proxy` | Roll yield proxy | (settle - close) / settle daily |",
        "| `cta_oi_signal` | OI momentum | open_interest 20d % change |",
        "| `cta_basis_z` | Basis z-score | (close/settle-1), 60d z-score |",
        "",
        "## IC Results (commodity-level cross-section)",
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
                f"{fname:<18s} {period:<4s} "
                f"{parts[0]:>8s} {parts[1]:>7s} {parts[2]:>6s}  "
                f"{parts[3]:>8s} {parts[4]:>7s} {parts[5]:>6s}  "
                f"{parts[6]:>8s} {parts[7]:>7s} {parts[8]:>6s} {n_str:>5s}"
            )
            report_lines.append(
                f"| `{fname}` | {period} | {' | '.join(parts)} | {n_str} |"
            )

    # Also test raw (non-ranked) factor IC
    print("\n[Raw factor IC — non-ranked]")
    print(
        f"{'Factor':<18s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>6s}  "
        f"{'10d IC':>8s} {'10d IR':>7s} {'10d W':>6s}  "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d W':>6s} {'N':>5s}"
    )
    print("-" * 98)

    for fname in sorted(factors):
        for period, start, end in [
            ("IS", IS_START, IS_END),
            ("OOS", OOS_START, OOS_END),
        ]:
            fperiod = factors[fname].loc[pd.Timestamp(start) : pd.Timestamp(end)]
            if fperiod.empty:
                continue
            parts = []
            n_vals = []
            for h in FORWARD_HORIZONS:
                r = _compute_ic(fperiod, fwd[h], h, fname)
                parts.extend(
                    [
                        _fmt(r["mean_ic"], "ic"),
                        _fmt(r["ic_ir"], "ir"),
                        _fmt(r["win_rate"], "wr"),
                    ]
                )
                n_vals.append(r["n_dates"])
            print(
                f"{fname:<18s} {period:<4s} "
                f"{parts[0]:>8s} {parts[1]:>7s} {parts[2]:>6s}  "
                f"{parts[3]:>8s} {parts[4]:>7s} {parts[5]:>6s}  "
                f"{parts[6]:>8s} {parts[7]:>7s} {parts[8]:>6s} {_fmt(max(n_vals), 'n'):>5s}"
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
                else "UNSTABLE"
            )
            report_lines.append(
                f"| `{fname}` | {h}d | `{is_ic:+.4f}` | `{oos_ic:+.4f}` | "
                f"{decay:+.0%} | {v} |"
            )

    report_lines += [
        "",
        "## Next Steps",
        "",
        "- Download multi-contract futures data from AKShare for true roll_yield = log(F1/F2)/dte",
        "- Map commodity signals to stock sector ETFs for cross-market prediction",
        "- Evaluate with larger commodity universe (incl. RB=螺纹钢, SC=原油, TA=PTA, MA=甲醇)",
    ]

    md_path = REPORT_DIR / "cta_basis_ic.md"
    md_path.write_text("\n".join(report_lines), encoding="utf-8")
    csv_path = REPORT_DIR / "cta_basis_ic.csv"
    df_r.to_csv(csv_path, index=False)
    print(f"\nReport: {md_path}")
    print(f"CSV:    {csv_path}")


if __name__ == "__main__":
    main()
