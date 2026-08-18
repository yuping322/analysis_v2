"""Compute 5 migrated_jq factors cache then evaluate with FactorEval.

Steps:
  1. Load OHLCV from market_data panels (via FactorCache.load_market_panel)
  2. For each factor, apply formula to wide panel (same order of operations as migrated_jq.py)
  3. Write each factor panel to parquet in data_cache/factors/consolidated/{year}/
  4. Run FactorEval IC/IR/group returns
  5. Report metrics for 1d, 3d, 1w, 1m, 3m lookback windows
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "computed_rev5",
    "computed_davol",
    "meta_value",
    "neg_amount_ratio",
    "raw_money_flow_large_net_inflow_lag0",
]

# ── 1. Load market data panels from FactorCache ──────────────────────────


def load_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load OHLCV + valuation + large_net_inflow panels via FactorCache."""
    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    panels: dict[str, pd.DataFrame] = dict(
        ohlcv
    )  # close, open, high, low, volume, amount

    # Also try loading pb from consolidated factor cache
    try:
        pb = cache.get("pb_ratio", start, end)
        if pb is not None and not pb.empty:
            panels["pb"] = pb.astype(float)
    except Exception:
        pass

    # large_net_inflow — try from consolidated factor cache
    try:
        lni = cache.get("large_net_inflow", start, end)
        if lni is not None and not lni.empty:
            panels["large_net_inflow"] = lni.astype(float)
    except Exception:
        pass

    return panels


# ── 2. Compute each factor from panels ───────────────────────────────────


def compute_computed_rev5(panels: dict) -> pd.DataFrame:
    close = panels.get("close")
    if close is None or close.empty:
        return pd.DataFrame()
    return -close.pct_change(5)


def compute_computed_davol(panels: dict) -> pd.DataFrame:
    volume = panels.get("volume")
    if volume is None or volume.empty:
        return pd.DataFrame()
    vol_ma20 = volume.rolling(20).mean()
    return volume / vol_ma20


def compute_meta_value(panels: dict) -> pd.DataFrame:
    pb = panels.get("pb")
    if pb is None or pb.empty:
        return pd.DataFrame()
    return -pb.rank(axis=1, pct=True, ascending=True)


def compute_neg_amount_ratio(panels: dict) -> pd.DataFrame:
    amount = panels.get("amount") or panels.get("volume")
    if amount is None or amount.empty:
        return pd.DataFrame()
    amt_ma5 = amount.rolling(5).mean()
    ratio = amount / amt_ma5
    return -ratio


def compute_raw_money_flow_large_net_inflow_lag0(panels: dict) -> pd.DataFrame:
    lni = panels.get("large_net_inflow")
    if lni is None or lni.empty:
        return pd.DataFrame()
    return lni.shift(1)


COMPUTE_FN = {
    "computed_rev5": compute_computed_rev5,
    "computed_davol": compute_computed_davol,
    "meta_value": compute_meta_value,
    "neg_amount_ratio": compute_neg_amount_ratio,
    "raw_money_flow_large_net_inflow_lag0": compute_raw_money_flow_large_net_inflow_lag0,
}


def compute_factors(panels: dict) -> dict[str, pd.DataFrame]:
    results = {}
    for name in FACTOR_NAMES:
        fn = COMPUTE_FN[name]
        try:
            fp = fn(panels)
            if fp is not None and not fp.empty:
                results[name] = fp
                logger.info("  %s: %s × %s", name, *fp.shape)
            else:
                logger.warning("  %s: empty result", name)
        except Exception as e:
            logger.error("  %s: FAILED — %s", name, e)
    return results


# ── 3. Write to parquet (consolidated format) ────────────────────────────


def ensure_factor_dir(year: int | str) -> Path:
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    p = FACTOR_CACHE_DIR / "consolidated" / str(year)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_factor_to_cache(name: str, panel: pd.DataFrame):
    """Write a single factor DataFrame to the factor cache."""
    from analysis_v2.factor_batch._phase_write import _write_factor_result

    dates = panel.index
    years = set(pd.DatetimeIndex(dates).year)
    for yr in years:
        out_dir = ensure_factor_dir(yr)
        mask = panel.index.year == yr
        yr_panel = panel.loc[mask]
        if yr_panel.empty:
            continue
        _write_factor_result(yr_panel, name, str(out_dir))
    logger.info("  Wrote %s to factor cache (%d years)", name, len(years))


# ── 4. Evaluate with FactorEval ────────────────────────────────────────


def compute_returns(close: pd.DataFrame, periods: list[int]) -> dict[int, pd.DataFrame]:
    """Compute forward returns for each horizon."""
    rets = {}
    for p in periods:
        rets[p] = close.shift(-p) / close - 1
    return rets


def evaluate(name: str, factor: pd.DataFrame, close: pd.DataFrame, periods: list[int]):
    """Run IC + group returns evaluation for multiple horizons."""
    from analysis_v2.evaluation.unified import FactorEval

    eval = FactorEval()

    rows = []
    for p in periods:
        ret = close.shift(-p) / close - 1
        # Align
        common_idx = factor.index.intersection(ret.index)
        common_cols = factor.columns.intersection(ret.columns)
        fp = factor.loc[common_idx, common_cols]
        rp = ret.loc[common_idx, common_cols]

        if fp.empty or rp.empty:
            continue

        ic_series = eval.ic(fp, rp)
        ic_summary = eval.ic_summary(ic_series)
        ic_decay = eval.ic_decay(fp, rp, nlags=5)

        grp = eval.group_returns(fp, rp, n_groups=5)
        grp_metrics = eval.group_metrics(grp)

        ls = eval.long_short(fp, rp)
        sig = eval.significance(ls)

        row = {
            "factor": name,
            "horizon": f"{p}d",
            "mean_ic": ic_summary.get("mean_ic", None),
            "std_ic": ic_summary.get("std_ic", None),
            "ir": ic_summary.get("ir", None),
            "t_stat": ic_summary.get("t_stat", None),
            "p_value": ic_summary.get("p_value", None),
            "ic_pos_ratio": ic_summary.get("pos_ratio", None),
            "ic_decay_lag1": float(ic_decay.get("decay_slope", [None])[0])
            if isinstance(ic_decay.get("decay_slope"), (list, np.ndarray))
            and len(ic_decay["decay_slope"]) > 0
            else None,
            "long_short_ann_ret": float(ls.mean() * 252) if not ls.empty else None,
            "long_short_sharpe": float(ls.mean() / ls.std() * np.sqrt(252))
            if (not ls.empty and ls.std() > 0)
            else None,
            "long_short_t_stat": sig.get("t_statistic", None),
            "long_short_p_value": sig.get("p_value", None),
            "group_1_mean": float(grp.iloc[0].mean()) if not grp.empty else None,
            "group_5_mean": float(grp.iloc[-1].mean()) if not grp.empty else None,
            "monotonicity": grp_metrics.get("monotonicity", None),
        }
        rows.append(row)

    return rows


# ── 5. Filter metrics by lookback ──────────────────────────────────────


def filter_by_lookback(
    ic_series: pd.Series,
    rets: pd.DataFrame,
    factor: pd.DataFrame,
    close: pd.DataFrame,
    lb_days: int,
):
    """Filter evaluation data to the last `lb_days` trading days."""
    if len(ic_series.index) == 0:
        return pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame()

    ic_dates = pd.DatetimeIndex(ic_series.index)
    if len(ic_dates) == 0:
        return ic_series, rets, factor

    cut_date = ic_dates[-1] - pd.Timedelta(days=lb_days * 2)  # buffer for weekends
    actual_dates = ic_dates[ic_dates >= cut_date]

    if len(actual_dates) < 2:
        # fallback: take last N points
        actual_dates = ic_dates[-max(2, lb_days // 2) :]

    ic_slice = ic_series.loc[actual_dates]
    ret_slice = (
        rets.loc[actual_dates[0] : actual_dates[-1]] if not actual_dates.empty else rets
    )
    factor_slice = (
        factor.loc[actual_dates[0] : actual_dates[-1]]
        if not actual_dates.empty
        else factor
    )
    return ic_slice, ret_slice, factor_slice


def evaluate_lookback(
    name: str, factor: pd.DataFrame, close: pd.DataFrame, period: int, lb_days: int
):
    """Evaluate factor for a specific lookback window."""
    from analysis_v2.evaluation.unified import FactorEval

    eval = FactorEval()
    ret = close.shift(-period) / close - 1

    common_idx = factor.index.intersection(ret.index)
    common_cols = factor.columns.intersection(ret.columns)
    fp = factor.loc[common_idx, common_cols]
    rp = ret.loc[common_idx, common_cols]

    if fp.empty or rp.empty:
        return None

    ic_series = eval.ic(fp, rp)
    ic_slice, rp_slice, fp_slice = filter_by_lookback(ic_series, rp, fp, close, lb_days)

    if len(ic_slice) < 2:
        return None

    ic_summary = eval.ic_summary(ic_slice)

    try:
        grp = eval.group_returns(fp_slice, rp_slice, n_groups=5)
    except Exception:
        grp = pd.DataFrame()
    try:
        grp_metrics = eval.group_metrics(grp) if not grp.empty else {}
    except Exception:
        grp_metrics = {}

    try:
        ls = eval.long_short(fp_slice, rp_slice)
    except Exception:
        ls = pd.Series(dtype=float)

    try:
        sig = eval.significance(ls) if not ls.empty else {}
    except Exception:
        sig = {}

    return {
        "mean_ic": ic_summary.get("mean_ic"),
        "std_ic": ic_summary.get("std_ic"),
        "ir": ic_summary.get("ir"),
        "ic_pos_ratio": ic_summary.get("pos_ratio"),
        "t_stat": ic_summary.get("t_stat"),
        "p_value": ic_summary.get("p_value"),
        "n_periods": len(ic_slice),
        "ls_ann_ret": float(ls.mean() * 252) if not ls.empty else None,
        "ls_sharpe": float(ls.mean() / ls.std() * np.sqrt(252))
        if (not ls.empty and ls.std() > 0)
        else None,
        "ls_t_stat": sig.get("t_statistic"),
        "ls_p_value": sig.get("p_value"),
        "g1": float(grp.iloc[0].mean()) if not grp.empty else None,
        "g5": float(grp.iloc[-1].mean()) if not grp.empty else None,
        "monotonicity": grp_metrics.get("monotonicity"),
        "g1_g5_spread": float(grp.iloc[-1].mean() - grp.iloc[0].mean())
        if not grp.empty and len(grp) >= 2
        else None,
    }


def run():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("=" * 80)
    print("Migrated JQ Factor Evaluation")
    print("=" * 80)

    start = "2024-01-01"
    end = "2026-07-06"

    # Step 1: Load panels
    print("\n[1/4] Loading market data panels...")
    t0 = time.time()
    panels = load_panels(start, end)
    close = panels.get("close")
    if close is None or close.empty:
        logger.error("No close data loaded")
        sys.exit(1)
    logger.info("  close: %s × %s — %.1fs", *close.shape, time.time() - t0)
    logger.info("  panels loaded: %s", list(panels.keys()))

    # Step 2: Compute factors
    print("\n[2/4] Computing factors...")
    t0 = time.time()
    factors = compute_factors(panels)
    logger.info("  Done in %.1fs", time.time() - t0)

    if not factors:
        logger.error("No factors computed")
        sys.exit(1)

    # Step 3: Write to cache
    print("\n[3/4] Writing to factor cache...")
    t0 = time.time()
    from analysis_v2.factor_batch._phase_write import _write_factor_result

    for name, fp in factors.items():
        dates = fp.index
        years = set(pd.DatetimeIndex(dates).year)
        for yr in years:
            from analysis_v2.core.config import FACTOR_CACHE_DIR

            out_dir = FACTOR_CACHE_DIR / "consolidated" / str(yr)
            out_dir.mkdir(parents=True, exist_ok=True)
            yr_panel = fp.loc[fp.index.year == yr]
            if yr_panel.empty:
                continue
            _write_factor_result(yr_panel, name, str(out_dir))
        logger.info("  Wrote %s", name)
    logger.info("  Done in %.1fs", time.time() - t0)

    # Step 4: Evaluate
    print("\n[4/4] Evaluating factors...")
    lookbacks = {
        "1d": 3,
        "3d": 5,
        "1w": 7,
        "1m": 21,
        "3m": 63,
    }
    horizon = 5  # 5d forward return as primary horizon

    all_rows = []
    for name in FACTOR_NAMES:
        fp = factors.get(name)
        if fp is None or fp.empty:
            continue
        print(f"\n  Evaluating {name}...")
        for lb_label, lb_days in lookbacks.items():
            result = evaluate_lookback(name, fp, close, horizon, lb_days)
            if result is None:
                continue
            result["factor"] = name
            result["lookback"] = lb_label
            result["horizon"] = f"{horizon}d"
            all_rows.append(result)

    # Print report
    df = pd.DataFrame(all_rows)
    if df.empty:
        print("\nNo evaluation results.")
        return

    print("\n" + "=" * 120)
    print("EVALUATION RESULTS")
    print("=" * 120)

    # Reorder columns
    cols = [
        "factor",
        "lookback",
        "horizon",
        "n_periods",
        "mean_ic",
        "std_ic",
        "ir",
        "ic_pos_ratio",
        "t_stat",
        "p_value",
        "ls_ann_ret",
        "ls_sharpe",
        "ls_t_stat",
        "ls_p_value",
        "g1",
        "g5",
        "g1_g5_spread",
        "monotonicity",
    ]
    cols = [c for c in cols if c in df.columns]
    df_out = df[cols].round(4)

    # Print separate tables per factor
    for fname in FACTOR_NAMES:
        sub = df_out[df_out["factor"] == fname]
        if sub.empty:
            continue
        print(f"\n{'─' * 100}")
        print(f"  {fname}")
        print(f"{'─' * 100}")
        print(sub.drop(columns=["factor"]).to_string(index=False))

    # Summary by lookback (averaged across factors)
    print(f"\n{'=' * 120}")
    print("SUMMARY — Mean IC across factors by lookback")
    print(f"{'=' * 120}")
    summary = (
        df_out.groupby("lookback")
        .agg(
            {
                "mean_ic": "mean",
                "ir": "mean",
                "ic_pos_ratio": "mean",
                "ls_sharpe": "mean",
                "monotonicity": "mean",
                "n_periods": "sum",
            }
        )
        .round(4)
    )
    print(summary.to_string())

    # JSON output to stdout (for agent consumption)
    import json

    json_data = {}
    for _, row in df_out.iterrows():
        f = row["factor"]
        lb = row["lookback"]
        if f not in json_data:
            json_data[f] = {}
        json_data[f][lb] = {
            k: (None if pd.isna(v) else v)
            for k, v in row.drop(["factor", "lookback"]).items()
        }
    print(f"\n\nJSON:\n{json.dumps(json_data, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    run()
