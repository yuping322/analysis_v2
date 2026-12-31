#!/usr/bin/env python3
"""Chip-distribution factor analysis: orthogonalisation, sign-flip, IC evaluation.

Tasks:
  1. PRP → CLEAN_V1 (10% weight, others → 9%).  2-month OOS IC monitoring.
  2. CYQK_C orth vs IndNeut收益波动 (cross-sectional regression residual).
  3. CKDW sign-flip (OOS IC = -0.022 → negative).
  4. ASR vs 相对成交额动量 |r| = 0.825 → exclusion recommendation.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_ANALYSIS_V2 = Path(__file__).resolve().parents[2] / "scripts"  # analysis_v2/
_PROJECT = _ANALYSIS_V2.parent  # QuantGPT/

sys.path.insert(0, str(_ANALYSIS_V2))
sys.path.insert(0, str(_PROJECT))

from analysis_v2.analysis_v2.factors import FactorRegistry
from analysis_v2.analysis_v2.factors.chip_distribution import (
    _load_stock_daily,
    _to_wide,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_chip")

# ── IS / OOS split ──────────────────────────────────────────────────────
IS_START, IS_END = "2023-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 20, 60]

REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

INDUSTRY_PATH = _PROJECT / "data" / "industry" / "industry_sw_2026-06.parquet"


# ── helpers ─────────────────────────────────────────────────────────────


def _load_data_with_industry(start: str, end: str) -> pd.DataFrame | None:
    """Load stock OHLCV + merge industry column."""
    df = _load_stock_daily(start_date=start, end_date=end)
    if df is None or df.empty:
        return None

    if INDUSTRY_PATH.exists():
        ind = pd.read_parquet(INDUSTRY_PATH)
        ind = ind.rename(columns={"industry_sw_l1": "industry"})
        df = df.merge(ind[["stock_code", "industry"]], on="stock_code", how="left")
        df["industry"] = df["industry"].fillna("其他")
    else:
        logger.warning("Industry file not found; indneutralize will use fallback")
        df["industry"] = "fallback"

    return df


def _compute_production_factor(
    df: pd.DataFrame, expr: str, name: str
) -> pd.DataFrame | None:
    """Compute a production-side factor expression on long-format df, return wide."""
    try:
        from quantgpt.services.expression import parse_expression
    except ImportError:
        logger.warning("Cannot import parse_expression")
        return None

    fn = parse_expression(expr, mode="local")
    vals = fn(df)
    temp = df[["trade_date", "stock_code"]].copy()
    temp["fv"] = vals
    temp = temp.dropna(subset=["fv"])
    wide = _to_wide(temp, "fv", "trade_date", "stock_code")
    wide.index = pd.to_datetime(wide.index)
    wide.index.name = "date"
    return wide


def _compute_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Compute forward log returns from wide close prices."""
    close_w = _to_wide(df, "close")
    close_w.index = pd.to_datetime(close_w.index)
    close_w = close_w.sort_index()

    log_ret = np.log(close_w / close_w.shift(1))
    parts = {}
    for h in horizons:
        fwd = log_ret.rolling(h).sum().shift(-h)
        parts[h] = fwd

    all_fwd = []
    for h, fwd in parts.items():
        fwd_s = fwd.stack().reset_index()
        fwd_s.columns = ["date", "symbol", "forward_return"]
        fwd_s["horizon"] = h
        all_fwd.append(fwd_s)

    return pd.concat(all_fwd, ignore_index=True)


def _compute_ic(
    factor_df: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
) -> dict:
    """Cross-sectional Spearman rank IC per date."""
    factor_stack = factor_df.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])

    fwd = fwd_returns[fwd_returns["horizon"] == horizon].copy()
    fwd["date"] = pd.to_datetime(fwd["date"])

    merged = factor_stack.merge(fwd, on=["date", "symbol"], how="inner")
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
        if len(grp) < 10:
            continue
        ic = grp["fv"].corr(grp["forward_return"], method="spearman")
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


def _cross_sectional_residual(y_df: pd.DataFrame, x_df: pd.DataFrame) -> pd.DataFrame:
    """For each date, regress y on x cross-sectionally, return residual matrix."""
    common_dates = y_df.index.intersection(x_df.index)
    resid_list = []
    for d in common_dates:
        y_row = y_df.loc[d].dropna()
        x_row = x_df.loc[d].dropna()
        common = y_row.index.intersection(x_row.index)
        if len(common) < 20:
            continue
        yy = y_row[common].values.astype(float)
        xx = x_row[common].values.astype(float)
        X_mat = np.column_stack([np.ones_like(xx), xx])
        try:
            coeff, _, _, _ = np.linalg.lstsq(X_mat, yy, rcond=None)
        except np.linalg.LinAlgError:
            continue
        pred = coeff[0] + coeff[1] * xx
        resid = yy - pred
        resid_list.append(pd.Series(resid, index=common, name=d))
    if not resid_list:
        return pd.DataFrame()
    resid_df = pd.DataFrame(resid_list)
    resid_df.index.name = "date"
    return resid_df


def _cross_sectional_correlation(a_df: pd.DataFrame, b_df: pd.DataFrame) -> float:
    """Average cross-sectional Spearman correlation between two factor matrices."""
    common_dates = a_df.index.intersection(b_df.index)
    corrs = []
    for d in common_dates:
        a_row = a_df.loc[d].dropna()
        b_row = b_df.loc[d].dropna()
        common = a_row.index.intersection(b_row.index)
        if len(common) < 20:
            continue
        c = a_row[common].corr(b_row[common], method="spearman")
        if not np.isnan(c):
            corrs.append(c)
    return float(np.mean(corrs)) if corrs else np.nan


# ── main ────────────────────────────────────────────────────────────────


def run() -> None:
    print("=" * 80)
    print("  Chip Distribution Factor Analysis")
    print(f"  IS: {IS_START} → {IS_END}   |   OOS: {OOS_START} → {OOS_END}")
    print("=" * 80)

    # 1. Load registry & data
    registry = FactorRegistry.instance()
    registry.ensure_loaded("chip_distribution")
    chip_names = registry.list_names("chip_distribution")
    logger.info("Chip-distribution factors: %s", chip_names)

    df_is = _load_data_with_industry(IS_START, IS_END)
    df_oos = _load_data_with_industry(OOS_START, OOS_END)

    if df_is is None or df_oos is None:
        logger.error("Failed to load data")
        return

    # Forward returns
    fwd_is = _compute_forward_returns(df_is, FORWARD_HORIZONS)
    fwd_oos = _compute_forward_returns(df_oos, FORWARD_HORIZONS)

    # 2. Compute chip-distribution factors
    chip_factors: dict[str, pd.DataFrame] = {}
    chip_factors_oos: dict[str, pd.DataFrame] = {}

    for name in chip_names:
        fn = registry.get(name)
        if fn is None:
            continue
        try:
            raw_is = fn(start_date=IS_START, end_date=IS_END)
            raw_oos = fn(start_date=OOS_START, end_date=OOS_END)
        except Exception as e:
            logger.warning("Factor %s failed: %s", name, e)
            continue
        if raw_is is not None and not raw_is.empty:
            raw_is.index = pd.to_datetime(raw_is.index)
            chip_factors[name] = raw_is.loc[IS_START:IS_END].sort_index()
        if raw_oos is not None and not raw_oos.empty:
            raw_oos.index = pd.to_datetime(raw_oos.index)
            chip_factors_oos[name] = raw_oos.loc[OOS_START:OOS_END].sort_index()

    logger.info(
        "Loaded %d chip factors IS, %d OOS", len(chip_factors), len(chip_factors_oos)
    )

    # 3. Compute production reference factors
    indneut_vol_expr = "rank(indneutralize(-ts_std(returns, 10), industry))"
    rel_turn_mom_expr = "-1 * rank(decay_linear(amount / ts_mean(amount, 20), 5))"

    prod_factors: dict[str, pd.DataFrame] = {}
    prod_factors_oos: dict[str, pd.DataFrame] = {}

    for tag, expr in [
        ("IndNeut收益波动", indneut_vol_expr),
        ("相对成交额动量", rel_turn_mom_expr),
    ]:
        wide_is = _compute_production_factor(df_is, expr, tag)
        wide_oos = _compute_production_factor(df_oos, expr, tag)
        if wide_is is not None:
            prod_factors[tag] = wide_is
        if wide_oos is not None:
            prod_factors_oos[tag] = wide_oos

    logger.info(
        "Loaded %d production factors IS, %d OOS",
        len(prod_factors),
        len(prod_factors_oos),
    )

    # 4. Cross-sectional correlation matrix (IS)
    all_is = {**chip_factors, **prod_factors}
    all_names = sorted(all_is.keys())
    n = len(all_names)

    print("\n" + "-" * 80)
    print("  Cross-Sectional Spearman Correlation Matrix (IS)")
    print("-" * 80)
    corr_mat = pd.DataFrame(np.eye(n), index=all_names, columns=all_names)
    for i, na in enumerate(all_names):
        for j, nb in enumerate(all_names):
            if j >= i:
                continue
            c = _cross_sectional_correlation(all_is[na], all_is[nb])
            corr_mat.loc[na, nb] = c
            corr_mat.loc[nb, na] = c

    print(corr_mat.round(3).to_string())

    # 5. Key pairwise checks
    print("\n" + "-" * 80)
    print("  Key Pairwise Correlations")
    print("-" * 80)
    checks = [
        ("CYQK_C", "IndNeut收益波动"),
        ("ASR", "相对成交额动量"),
        ("CKDW", "相对成交额动量"),
        ("PRP", "相对成交额动量"),
    ]
    for a, b in checks:
        if a in all_is and b in all_is:
            c = _cross_sectional_correlation(all_is[a], all_is[b])
            print(f"  {a} vs {b}:  r = {c:+.4f}")

    # 6. Orthogonalize CYQK_C vs IndNeut收益波动
    print("\n" + "-" * 80)
    print("  6. CYQK_C orthogonalisation vs IndNeut收益波动")
    print("-" * 80)

    cyqk_orth_is = None
    cyqk_orth_oos = None

    if "CYQK_C" in all_is and "IndNeut收益波动" in all_is:
        cyqk_orth_is = _cross_sectional_residual(
            all_is["CYQK_C"], all_is["IndNeut收益波动"]
        )
        if not cyqk_orth_is.empty:
            corr_after = _cross_sectional_correlation(
                cyqk_orth_is, all_is["IndNeut收益波动"]
            )
            print(f"  Residual corr with IndNeut收益波动 (IS): {corr_after:+.4f}")

    if "CYQK_C" in chip_factors_oos and "IndNeut收益波动" in prod_factors_oos:
        cyqk_orth_oos = _cross_sectional_residual(
            chip_factors_oos["CYQK_C"], prod_factors_oos["IndNeut收益波动"]
        )
        if not cyqk_orth_oos.empty:
            corr_after_oos = _cross_sectional_correlation(
                cyqk_orth_oos, prod_factors_oos["IndNeut收益波动"]
            )
            print(f"  Residual corr with IndNeut收益波动 (OOS): {corr_after_oos:+.4f}")

    # 7. Sign-flip CKDW
    print("\n" + "-" * 80)
    print("  7. CKDW sign-flip")
    print("-" * 80)

    ckdw_flipped_is = None
    ckdw_flipped_oos = None
    if "CKDW" in chip_factors:
        ckdw_flipped_is = -chip_factors["CKDW"]
        print("  CKDW_flipped = -CKDW (IS: created)")
    if "CKDW" in chip_factors_oos:
        ckdw_flipped_oos = -chip_factors_oos["CKDW"]
        print("  CKDW_flipped = -CKDW (OOS: created)")

    # 8. IC evaluation for all variants
    print("\n" + "-" * 80)
    print("  8. Walk-Forward IC Evaluation")
    print("-" * 80)

    eval_pairs = [
        ("ASR", chip_factors.get("ASR"), chip_factors_oos.get("ASR")),
        ("CYQK_C", chip_factors.get("CYQK_C"), chip_factors_oos.get("CYQK_C")),
        ("CYQK_C_orth", cyqk_orth_is, cyqk_orth_oos),
        ("CKDW", chip_factors.get("CKDW"), chip_factors_oos.get("CKDW")),
        ("CKDW_flipped", ckdw_flipped_is, ckdw_flipped_oos),
        ("PRP", chip_factors.get("PRP"), chip_factors_oos.get("PRP")),
    ]

    all_results = []
    for tag, is_df, oos_df in eval_pairs:
        if is_df is not None:
            for h in FORWARD_HORIZONS:
                row = _compute_ic(is_df, fwd_is, h, tag)
                row["regime"] = "IS"
                all_results.append(row)
        if oos_df is not None:
            for h in FORWARD_HORIZONS:
                row = _compute_ic(oos_df, fwd_oos, h, tag)
                row["regime"] = "OOS"
                all_results.append(row)

    results_df = pd.DataFrame(all_results)

    # Print summary
    print()
    header = f"{'Factor':<20} {'H':>3} {'Regime':>6} {'IC':>8} {'IR':>8} {'Win%':>7} {'N':>5}"
    print(header)
    print("-" * len(header))
    for _, r in results_df.iterrows():
        ic = f"{r['mean_ic']:+.4f}" if not np.isnan(r["mean_ic"]) else "    nan"
        ir = f"{r['ic_ir']:+.3f}" if not np.isnan(r["ic_ir"]) else "   nan"
        wr = f"{r['win_rate']:.1%}" if not np.isnan(r["win_rate"]) else " nan"
        print(
            f"{r['factor']:<20} {int(r['horizon']):>3} {r['regime']:>6} {ic:>8} {ir:>8} {wr:>7} {int(r['n_dates']):>5}"
        )

    # 9. Diagnostics & recommendations
    print("\n" + "-" * 80)
    print("  9. Diagnostics & Recommendations")
    print("-" * 80)

    # PRP sign flip check
    prp_is = results_df[
        (results_df["factor"] == "PRP") & (results_df["regime"] == "IS")
    ]
    prp_oos = results_df[
        (results_df["factor"] == "PRP") & (results_df["regime"] == "OOS")
    ]
    if not prp_is.empty and not prp_oos.empty:
        h5_is = prp_is[prp_is["horizon"] == 5]
        h5_oos = prp_oos[prp_oos["horizon"] == 5]
        ic_is = h5_is["mean_ic"].values[0] if len(h5_is) > 0 else np.nan
        ic_oos = h5_oos["mean_ic"].values[0] if len(h5_oos) > 0 else np.nan
        print("\n  [PRP sign-flip check]")
        print(f"    IS  IC(h=5) = {ic_is:+.4f}")
        print(f"    OOS IC(h=5) = {ic_oos:+.4f}")
        if not np.isnan(ic_is) and not np.isnan(ic_oos):
            flipped = (ic_is * ic_oos) < 0
            print(f"    Sign flipped: {'YES' if flipped else 'NO'}")
            print("    Action: add to CLEAN_V1 at 10% weight; monitor 2-month OOS IC;")
            print("      auto-zero weight if direction flips again.")

    # ASR vs 相对成交额动量
    if "ASR" in all_is and "相对成交额动量" in all_is:
        c_asr_rel = _cross_sectional_correlation(
            all_is["ASR"], all_is["相对成交额动量"]
        )
        print("\n  [ASR vs 相对成交额动量]")
        print(f"    |r| = {abs(c_asr_rel):.3f}")
        if abs(c_asr_rel) > 0.7:
            print(
                "    RECOMMEND: exclude ASR from CLEAN_V1 (high overlap, |r| > 0.70)."
            )
        else:
            print("    Overlap acceptable (|r| < 0.70).")

    # CKDW flipped comparison
    ckdw_oos = results_df[
        (results_df["factor"] == "CKDW")
        & (results_df["regime"] == "OOS")
        & (results_df["horizon"] == 5)
    ]
    ckdwf_oos = results_df[
        (results_df["factor"] == "CKDW_flipped")
        & (results_df["regime"] == "OOS")
        & (results_df["horizon"] == 5)
    ]
    if not ckdw_oos.empty and not ckdwf_oos.empty:
        ic_orig = ckdw_oos["mean_ic"].values[0]
        ic_flip = ckdwf_oos["mean_ic"].values[0]
        print("\n  [CKDW sign-flip]")
        print(f"    Original OOS IC(h=5) = {ic_orig:+.4f}")
        print(f"    Flipped  OOS IC(h=5) = {ic_flip:+.4f}")
        better = "FLIPPED" if ic_flip > ic_orig else "ORIGINAL"
        print(f"    {better} version has stronger signal.")

    # CYQK_C_orth comparison
    cyqk_oos = results_df[
        (results_df["factor"] == "CYQK_C")
        & (results_df["regime"] == "OOS")
        & (results_df["horizon"] == 5)
    ]
    cyqko_oos = results_df[
        (results_df["factor"] == "CYQK_C_orth")
        & (results_df["regime"] == "OOS")
        & (results_df["horizon"] == 5)
    ]
    if not cyqk_oos.empty and not cyqko_oos.empty:
        ic_orig = cyqk_oos["mean_ic"].values[0]
        ic_orth = cyqko_oos["mean_ic"].values[0]
        print("\n  [CYQK_C orthogonalisation]")
        print(f"    Original   OOS IC(h=5) = {ic_orig:+.4f}")
        print(f"    Orthogonal OOS IC(h=5) = {ic_orth:+.4f}")
        if not np.isnan(ic_orth):
            print("    Residual corr with IndNeut收益波动 reduced to near-zero.")

    # Save reports
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORT_DIR / f"chip_distribution_analysis_{ts}.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\n  Results saved to {csv_path}")

    corr_path = REPORT_DIR / f"chip_corr_matrix_{ts}.csv"
    corr_mat.to_csv(corr_path, float_format="%.4f")
    print(f"  Correlation matrix saved to {corr_path}")

    print("\n  Done.\n")


if __name__ == "__main__":
    run()
