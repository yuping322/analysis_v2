#!/usr/bin/env python3
"""
eval_salience_stability.py — Salience STR 4-variant stability comparison

Compares 4 variants of salience_str across 3 pools (csi1000, csi500, hs300):
  v0: original = rank(-1 * ts_max(returns,20) / (ts_std(returns,60) + 0.001))
  v1: industry-neutralized rank (SW L1)
  v2: ts_rank(returns, 20)  — pure time-series rank, no extreme-value issues
  v3: rank(-ts_max(returns,20)) / (rank(ts_std(returns,60)) + 0.1)  — rank denominator

Data: QG data/stocks/*.parquet
Pools: loaded from data/universe/{pool}_*.txt (most recent)
Horizon: 20d
IC: cross-sectional Spearman rank per pool x date
IS=2023-01->2025-12, OOS=2026-01->2026-06
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_EVAL_DIR = _THIS.parent
_PROJECT = _EVAL_DIR.parents[1]

sys.path.insert(0, str(_EVAL_DIR.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_salience_stability")

# --- Paths ---
STOCKS_DIR = _PROJECT / "data" / "stocks"
UNIVERSE_DIR = _PROJECT / "data" / "universe"
INDUSTRY_PATH = _PROJECT / "data" / "industry" / "industry_sw_2026-06.parquet"
REPORT_DIR = _EVAL_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --- Configuration ---
POOLS = ["csi1000", "csi500", "hs300"]
HORIZON = 20
IS_START, IS_END = "2023-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
DATA_START = "2022-06-01"  # sufficient lookback for 60d std + 20d max
DATA_END = "2026-06-30"
CSV_PATH = REPORT_DIR / "salience_stability_ic.csv"


# ============================================================================
#  Data loading
# ============================================================================


def _load_pool_members(pool: str) -> list[str]:
    """Load pool members from the most recent universe file."""
    files = sorted(UNIVERSE_DIR.glob(f"{pool}_*.txt"), reverse=True)
    if not files:
        logger.warning("No universe files for %s", pool)
        return []
    with open(files[0]) as f:
        return [line.strip() for line in f if line.strip()]


def _normalize_code(code: str) -> str:
    """Normalize stock code to sh_XXXXXX / sz_XXXXXX format."""
    return str(code).replace(".", "_")


def load_price_data(pool: str) -> pd.DataFrame:
    """Load close, pct_change for all members of a pool.

    Returns DataFrame with columns: trade_date, stock_code, close, pct_change.
    stock_code is normalized to 'sh_XXXXXX' format.
    """
    codes = _load_pool_members(pool)
    if not codes:
        raise RuntimeError(f"No members for pool {pool}")

    logger.info("Loading %s: %d pool members", pool, len(codes))
    start_ts = pd.Timestamp(DATA_START)
    end_ts = pd.Timestamp(DATA_END)

    dfs = []
    for code in codes:
        fpath = STOCKS_DIR / f"{code}.parquet"
        if not fpath.exists():
            continue
        try:
            df = pd.read_parquet(
                fpath, columns=["trade_date", "stock_code", "close", "pct_change"]
            )
        except Exception:
            continue

        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start_ts) & (df["trade_date"] <= end_ts)]
        if df.empty:
            continue

        df["stock_code"] = df["stock_code"].apply(_normalize_code)
        df = df.sort_values("trade_date")
        dfs.append(df)

    if not dfs:
        raise RuntimeError(f"No data loaded for {pool}")

    all_df = pd.concat(dfs, ignore_index=True)
    logger.info("  Loaded %d stocks, %d rows for %s", len(dfs), len(all_df), pool)
    return all_df


def load_industry_map() -> dict[str, str]:
    """Return {stock_code: industry_sw_l1} mapping."""
    if not INDUSTRY_PATH.exists():
        logger.warning("No industry file at %s; v1 will fall back to v0", INDUSTRY_PATH)
        return {}
    df = pd.read_parquet(INDUSTRY_PATH)
    df["stock_code"] = df["stock_code"].apply(_normalize_code)
    return dict(zip(df["stock_code"], df["industry_sw_l1"], strict=False))


# ============================================================================
#  Wide-format conversion
# ============================================================================


def _to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot long DataFrame to wide (date x stock_code)."""
    wide = df.pivot_table(
        index="trade_date", columns="stock_code", values=col, aggfunc="last"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


# ============================================================================
#  Factor variants
# ============================================================================


def compute_returns_from_close(close_wide: pd.DataFrame) -> pd.DataFrame:
    """Daily returns from close price changes."""
    return close_wide.pct_change(fill_method=None)


def _cs_rank(wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank per date, scaled to [-1, 1], ties averaged."""
    ranked = wide.rank(axis=1, pct=True, method="average")
    return ranked * 2 - 1


def _ts_rank(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    """Time-series rank within each stock: percentile rank of value(t)
    among [value(t-window+1), ..., value(t)]. Returns 0-1."""
    result = pd.DataFrame(np.nan, index=wide.index, columns=wide.columns)
    for col in wide.columns:
        series = wide[col].dropna()
        if len(series) < window // 2:
            continue
        rolled = series.rolling(window, min_periods=max(window // 2, 5))
        result[col] = rolled.apply(
            lambda x: (
                x.rank(pct=True, method="average").iloc[-1]
                if len(x) >= max(window // 2, 5)
                else np.nan
            ),
            raw=False,
        )
    return result


def _ts_max(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    return wide.rolling(window, min_periods=max(window // 2, 5)).max()


def _ts_std(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    return wide.rolling(window, min_periods=max(window // 2, 5)).std()


# --- v0: original ---


def compute_v0(returns_wide: pd.DataFrame) -> pd.DataFrame:
    """v0 = rank(-1 * ts_max(returns,20) / (ts_std(returns,60) + 0.001))"""
    numerator = -_ts_max(returns_wide, 20)
    denominator = _ts_std(returns_wide, 60) + 0.001
    raw = numerator / denominator
    return _cs_rank(raw)


# --- v1: industry-neutralized ---


def compute_v1(
    returns_wide: pd.DataFrame, industry_map: dict[str, str]
) -> pd.DataFrame:
    """v1 = industry-neutralized v0 raw signal, then cs_rank.

    For each date, regress v0_raw on SW-L1 industry dummies, rank the residuals.
    Falls back to v0 if no industry data.
    """
    numerator = -_ts_max(returns_wide, 20)
    denominator = _ts_std(returns_wide, 60) + 0.001
    raw = numerator / denominator

    if not industry_map:
        logger.warning("v1: no industry data, falling back to v0")
        return compute_v0(returns_wide)

    cols = raw.columns.tolist()
    industries = pd.Series({c: industry_map.get(c, "Unknown") for c in cols})
    residuals = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns)

    for date in raw.index:
        row = raw.loc[date]
        valid = row.dropna()
        if len(valid) < 20:
            continue
        ind_series = industries[valid.index]
        counts = ind_series.value_counts()
        valid_inds = counts[counts >= 2].index
        if len(valid_inds) < 2:
            continue
        mask = ind_series.isin(valid_inds)
        if mask.sum() < 20:
            continue

        y = valid[mask].values.astype(float)
        X = pd.get_dummies(ind_series[mask], drop_first=True).astype(float)
        if X.shape[1] == 0:
            continue
        try:
            beta = np.linalg.lstsq(X.values, y, rcond=None)[0]
            resid = y - X.values @ beta
            residuals.loc[date, valid[mask].index] = resid
        except np.linalg.LinAlgError:
            continue

    return _cs_rank(residuals)


# --- v2: ts_rank ---


def compute_v2(returns_wide: pd.DataFrame) -> pd.DataFrame:
    """v2 = ts_rank(returns, 20) — pure time-series rank, no cs_rank."""
    return _ts_rank(returns_wide, 20)


# --- v3: rank denominator ---


def compute_v3(returns_wide: pd.DataFrame) -> pd.DataFrame:
    """v3 = rank(-ts_max(returns,20)) / (rank(ts_std(returns,60)) + 0.1)"""
    numerator = _cs_rank(-_ts_max(returns_wide, 20))
    denominator = _cs_rank(_ts_std(returns_wide, 60)) + 0.1
    return numerator / denominator


# ============================================================================
#  Forward returns & IC
# ============================================================================


def compute_forward_returns(close_wide: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward log return: ln(close_{t+horizon} / close_t)."""
    return np.log(close_wide.shift(-horizon) / close_wide)


def compute_ic(factor_wide: pd.DataFrame, fwd_wide: pd.DataFrame) -> list[dict]:
    """Cross-sectional Spearman rank IC per date.

    Returns list of {"date": dt, "ic": float}.
    """
    common_idx = factor_wide.index.intersection(fwd_wide.index)
    common_cols = factor_wide.columns.intersection(fwd_wide.columns)
    fv = factor_wide.loc[common_idx, common_cols]
    fr = fwd_wide.loc[common_idx, common_cols]

    ic_records = []
    for dt in fv.index:
        fv_row = fv.loc[dt].dropna()
        fr_row = fr.loc[dt].dropna()
        common = fv_row.index.intersection(fr_row.index)
        if len(common) < 10:
            continue
        ic, _ = spearmanr(fv_row[common], fr_row[common])
        if np.isnan(ic):
            continue
        ic_records.append({"date": dt, "ic": float(ic)})
    return ic_records


def split_ic(ic_records: list[dict]) -> tuple[list[float], list[float]]:
    """Split IC records into IS and OOS lists."""
    is_ic, oos_ic = [], []
    is_start, is_end = pd.Timestamp(IS_START), pd.Timestamp(IS_END)
    oos_start, oos_end = pd.Timestamp(OOS_START), pd.Timestamp(OOS_END)

    for rec in ic_records:
        dt = rec["date"]
        if is_start <= dt <= is_end:
            is_ic.append(rec["ic"])
        elif oos_start <= dt <= oos_end:
            oos_ic.append(rec["ic"])
    return is_ic, oos_ic


def ic_summary(ic_list: list[float]) -> dict:
    """Compute summary stats for a list of IC values."""
    if not ic_list:
        return {"mean_ic": 0.0, "ic_ir": 0.0, "win_rate": 0.0, "n_dates": 0}
    arr = np.array(ic_list)
    mean_ic = float(np.mean(arr))
    ic_std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.01
    ic_ir = mean_ic / max(ic_std, 0.001)
    win_rate = float(np.mean(arr > 0))
    return {
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "win_rate": win_rate,
        "n_dates": len(ic_list),
    }


# ============================================================================
#  Main evaluation
# ============================================================================


def evaluate_pool(pool: str, industry_map: dict[str, str]) -> list[dict]:
    """Evaluate all 4 factor variants for one pool."""
    df = load_price_data(pool)
    close_wide = _to_wide(df, "close")
    returns_wide = compute_returns_from_close(close_wide)
    fwd_wide = compute_forward_returns(close_wide, HORIZON)

    variants = [
        ("v0", "original", lambda rw: compute_v0(rw)),
        ("v1", "ind-neutralized", lambda rw: compute_v1(rw, industry_map)),
        ("v2", "ts_rank", lambda rw: compute_v2(rw)),
        ("v3", "rank-denom", lambda rw: compute_v3(rw)),
    ]

    results = []
    for vname, vlabel, compute_fn in variants:
        logger.info("[%s] Computing %s ...", pool, vname)
        factor_wide = compute_fn(returns_wide)

        ic_records = compute_ic(factor_wide, fwd_wide)
        is_ics, oos_ics = split_ic(ic_records)
        is_sum = ic_summary(is_ics)
        oos_sum = ic_summary(oos_ics)

        if abs(is_sum["mean_ic"]) > 0.001:
            decay = (
                (oos_sum["mean_ic"] - is_sum["mean_ic"]) / abs(is_sum["mean_ic"]) * 100
            )
        else:
            decay = 0.0

        results.append(
            {
                "variant": vname,
                "label": vlabel,
                "pool": pool,
                "is_mean_ic": is_sum["mean_ic"],
                "is_ic_ir": is_sum["ic_ir"],
                "is_win_rate": is_sum["win_rate"],
                "is_n_dates": is_sum["n_dates"],
                "oos_mean_ic": oos_sum["mean_ic"],
                "oos_ic_ir": oos_sum["ic_ir"],
                "oos_win_rate": oos_sum["win_rate"],
                "oos_n_dates": oos_sum["n_dates"],
                "decay_pct": decay,
                "horizon": HORIZON,
            }
        )

        logger.info(
            "  %s: IS_IC=%+.4f (IR=%.2f)  OOS_IC=%+.4f (IR=%.2f)  decay=%+.1f%%",
            vname,
            is_sum["mean_ic"],
            is_sum["ic_ir"],
            oos_sum["mean_ic"],
            oos_sum["ic_ir"],
            decay,
        )

    return results


def format_table(all_results: list[dict]) -> str:
    """Format a tabular comparison string."""
    header = (
        f"{'Variant':<8s} {'Pool':<10s} "
        f"{'IS IC':>8s} {'IS IR':>7s} {'IS Win':>8s} {'IS N':>6s}  "
        f"{'OOS IC':>8s} {'OOS IR':>7s} {'OOS Win':>8s} {'OOS N':>6s}  "
        f"{'Decay%':>8s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    for r in all_results:
        lines.append(
            f"{r['variant']:<8s} {r['pool']:<10s} "
            f"{r['is_mean_ic']:>+8.4f} {r['is_ic_ir']:>+7.3f} "
            f"{r['is_win_rate']:>7.1%} {r['is_n_dates']:>6d}  "
            f"{r['oos_mean_ic']:>+8.4f} {r['oos_ic_ir']:>+7.3f} "
            f"{r['oos_win_rate']:>7.1%} {r['oos_n_dates']:>6d}  "
            f"{r['decay_pct']:>+7.1f}%"
        )
    return "\n".join(lines)


def main():
    print("=" * 90)
    print("  Salience STR --- 4-Variant Stability Comparison")
    print(f"  Pools: {POOLS}  |  Horizon: {HORIZON}d")
    print(f"  IS: {IS_START} -> {IS_END}  |  OOS: {OOS_START} -> {OOS_END}")
    print("=" * 90)

    industry_map = load_industry_map()
    logger.info("Loaded industry map: %d stocks mapped", len(industry_map))

    all_results = []
    for pool in POOLS:
        print(f"\n{'---' * 20}")
        pool_results = evaluate_pool(pool, industry_map)
        all_results.extend(pool_results)

    # --- Print table ---
    print(f"\n{'=' * 90}")
    print("  RESULTS: Salience STR Variants --- Cross-sectional Spearman Rank IC")
    print("=" * 90)
    print(format_table(all_results))

    # --- Write CSV ---
    df_r = pd.DataFrame(all_results)
    df_r.to_csv(CSV_PATH, index=False)
    print(f"\n  CSV: {CSV_PATH}")

    # --- Highlight best per pool ---
    print(f"\n{'-' * 70}")
    print("  Best variant per pool (by OOS IC magnitude):")
    for pool in POOLS:
        sub = df_r[df_r["pool"] == pool]
        if sub.empty:
            continue
        best = sub.loc[sub["oos_mean_ic"].abs().idxmax()]
        print(
            f"    {pool}: {best['variant']}  OOS IC={best['oos_mean_ic']:+.4f}  "
            f"IR={best['oos_ic_ir']:+.3f}  decay={best['decay_pct']:+.1f}%"
        )


if __name__ == "__main__":
    main()
