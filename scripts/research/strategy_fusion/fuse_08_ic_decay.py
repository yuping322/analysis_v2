from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table, subheader

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

START, END = "2024-01-01", "2026-06-01"

FACTORS = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "str_salience",
]

PERIODS = [1, 5, 10, 20]


def compute_str_scale(
    close: pd.DataFrame, window: int = 20, delta: float = 1.0
) -> pd.DataFrame:
    ret = close.pct_change()
    ret = ret.iloc[1:]
    abs_r = ret.abs() ** delta
    num = (abs_r * np.sign(ret)).rolling(window, min_periods=window).sum()
    den = abs_r.rolling(window, min_periods=window).sum()
    val = num / den.replace(0, np.nan)
    return val.replace([np.inf, -np.inf], np.nan)


def half_life(row: pd.Series) -> float:
    vals = row.dropna().values
    if len(vals) < 3:
        return np.nan
    first = abs(vals[0])
    if first < 1e-10:
        return np.nan
    half = first / 2
    for i in range(1, len(vals)):
        if abs(vals[i]) <= half:
            return float(i)
    return float(len(vals))


def main():
    header("IC Decay Analysis")

    cache = FactorCache()
    eval_ = FactorEval()

    header("Loading close and returns", "-", 40)
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("  No close data")
        return
    logger = logging.getLogger(__name__)
    logger.info("Close panel: %d dates, %d symbols", len(close), len(close.columns))

    header("Loading factors", "-", 40)
    factor_panels: dict[str, pd.DataFrame] = {}
    for name in FACTORS:
        panel = cache.get(name, START, END, ffill_days=0, ohlcv_fallback=False)
        if panel is not None and not panel.empty:
            factor_panels[name] = panel
            logger.info(
                "  %s: %d dates, %d symbols", name, len(panel), len(panel.columns)
            )
        else:
            logger.warning("  %s: NOT FOUND", name)

    header("Computing STR salience", "-", 40)
    str_val = compute_str_scale(close, window=20, delta=1.0)
    str_panel = (
        cross_section_rank(str_val)
        if "str_salience" not in factor_panels
        else factor_panels["str_salience"]
    )
    if "str_salience" not in factor_panels:
        factor_panels["str_salience"] = str_panel
    logger.info(
        "  str_salience: %d dates, %d symbols", len(str_panel), len(str_panel.columns)
    )

    # ── IC Decay for each factor ────────────────────────────────────
    header("IC Decay Curves")
    all_decay: dict[str, pd.DataFrame] = {}
    for name in FACTORS:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        decay_df = eval_.ic_decay(panel, close, max_lag=20)
        all_decay[name] = decay_df

    # Build summary table: IC at each horizon + half-life
    rows = []
    for name in FACTORS:
        d = all_decay.get(name)
        if d is None or d.empty:
            continue
        row = {"factor": name}
        for p in PERIODS:
            if p in d.index:
                row[f"ic_{p}d"] = round(float(d.loc[p, "ic_mean"]), 6)
            else:
                row[f"ic_{p}d"] = np.nan
        row["half_life"] = round(half_life(d["ic_mean"]), 1)
        row["ic_1d"] = row.get("ic_1d", np.nan)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("half_life", ascending=False)
        summary_df = summary_df.set_index("factor")

    print_table(summary_df, title="IC by horizon & half-life (ranked by half-life ↓)")

    # ── Decay curve detail (for report) ─────────────────────────────
    subheader("Decay curves (lag → IC)")
    for name in FACTORS:
        d = all_decay.get(name)
        if d is None or d.empty:
            continue
        print(f"\n  {name}:")
        display = d[["ic_mean", "ic_ir", "ic_pos_pct"]].copy()
        display.columns = ["IC", "IR", "Pos%"]
        print_table(
            display.map(lambda x: f"{x:.6f}" if pd.notna(x) else "N/A"), title=None
        )

    # ── Half-life ranking ───────────────────────────────────────────
    header("Half-life Ranking")
    hl_rank = summary_df["half_life"].dropna().sort_values(ascending=False)
    hl_df = hl_rank.to_frame("half_life_days")
    hl_df.index.name = "factor"
    print_table(hl_df, title="How many days until IC halves (higher = more persistent)")

    # ── Decay rate: IC_1d → IC_20d ratio ────────────────────────────
    subheader("Decay rate (IC_20d / IC_1d)")
    for name in FACTORS:
        d = all_decay.get(name)
        if d is None or d.empty:
            continue
        ic1 = abs(d.loc[1, "ic_mean"]) if 1 in d.index else np.nan
        ic20 = abs(d.loc[20, "ic_mean"]) if 20 in d.index else np.nan
        if pd.notna(ic1) and ic1 > 1e-10:
            ratio = ic20 / ic1
            print(
                f"  {name:20s}: IC_1d={ic1:+.6f}  IC_20d={ic20:+.6f}  ratio={ratio:.2%}"
            )
        else:
            print(f"  {name:20s}: IC_1d={ic1}  IC_20d={ic20}  —")

    # ── STR vs Traditional: average persistence ──────────────────────
    header("STR vs Traditional")
    str_name = "str_salience"
    trad_names = [n for n in FACTORS if n != str_name]

    str_hl = hl_rank.get(str_name, np.nan)
    trad_hl = (
        hl_rank[trad_names].dropna().mean()
        if any(n in hl_rank.index for n in trad_names)
        else np.nan
    )
    print(f"  STR salience half-life:  {str_hl:.1f} days")
    print(f"  Traditional avg half-life: {trad_hl:.1f} days")
    if pd.notna(str_hl) and pd.notna(trad_hl):
        diff = str_hl - trad_hl
        print(
            f"  Difference: {'+' if diff > 0 else ''}{diff:.1f} days "
            f"({'STR more persistent' if diff > 0 else 'Traditional more persistent'})"
        )

    # ── All lags CSV-style summary ──────────────────────────────────
    subheader("Full lag detail (for plotting)")
    for name in FACTORS:
        d = all_decay.get(name)
        if d is None or d.empty:
            continue
        ic_vals = ", ".join(
            f"{d.loc[lag, 'ic_mean']:.6f}" if lag in d.index else "N/A"
            for lag in range(1, 21)
        )
        print(f"  {name:20s}: {ic_vals}")

    done()


def cross_section_rank(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


if __name__ == "__main__":
    main()
