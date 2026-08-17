#!/usr/bin/env python3
"""A1: growth_score composite factor validation.

Answer: Can growth_score (rank(np_parent_growth) + rank(revenue_growth) + rank(PEG))
        produce meaningful alpha independent from existing prod_* factors?

Requirements:
  1. Compute growth_score as cross-sectional composite
  2. IC test vs prod_* factors
  3. Correlation with P6 factors
  4. Simple top-K strategy test
  5. Handle missing data gracefully

Periods:
  - Train/Warm:     2018-01 ~ 2020-12
  - OOS-1:          2021-01 ~ 2023-12
  - OOS-2:          2024-01 ~ 2026-07

Targets:
  - Sharpe > 1.0  |  DD < -25%  |  corr(P6) < 0.5
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

PERIODS = [
    ("train", "2018-01-01", "2020-12-31"),
    ("oos1", "2021-01-01", "2023-12-31"),
    ("oos2", "2024-01-01", "2026-07-01"),
]

PROD_FACTORS = [
    "prod_amt_std",
    "prod_indneut_ret_amt_std",
    "prod_volume_amplitude",
    "prod_market_cap_inv",
    "prod_pb_inv",
    "prod_reversal_5d",
    "prod_ret_amt_std",
    "prod_vwap_price_std",
    "prod_close_std",
    "prod_delta_pv_neg_corr",
    "prod_vwap_deviation_decay",
]

TOP_K = 50
REBALANCE_DAYS = 20

# ── Core compute ──────────────────────────────────────────────────────────────


def compute_growth_score(
    cache: FactorCache, start: str, end: str
) -> pd.DataFrame | None:
    npg = cache.get("np_parent_growth", start, end)
    revenue = cache.get("revenue_growth", start, end)
    peg = cache.get("PEG", start, end)
    if any(df is None or df.empty for df in [npg, revenue, peg]):
        return None
    common_dates = npg.index.intersection(revenue.index).intersection(peg.index)
    if len(common_dates) == 0:
        return None
    npg = npg.loc[common_dates]
    revenue = revenue.loc[common_dates]
    peg = peg.loc[common_dates]
    gs = (
        npg.rank(axis=1, pct=True)
        + revenue.rank(axis=1, pct=True)
        + peg.rank(axis=1, pct=True)
    )
    gs.columns = pd.MultiIndex.from_product([["growth_score"], gs.columns])
    return gs


def compute_ic_ir(
    eval_obj: FactorEval,
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    label: str,
) -> dict:
    """Compute IC / IR / t-stat for a single factor panel."""
    if panel.empty or returns.empty:
        return {
            "factor": label,
            "mean_ic": None,
            "ir": None,
            "t_stat": None,
            "p_value": None,
            "positive_pct": None,
        }
    ic = eval_obj.ic(panel, returns)
    if ic is None or ic.empty:
        return {
            "factor": label,
            "mean_ic": None,
            "ir": None,
            "t_stat": None,
            "p_value": None,
            "positive_pct": None,
        }
    summary = eval_obj.ic_summary(ic)
    return {
        "factor": label,
        "mean_ic": summary.get("mean_ic"),
        "ir": summary.get("ir"),
        "t_stat": summary.get("t_stat"),
        "p_value": summary.get("p_value"),
        "positive_pct": (ic > 0).mean() if hasattr(ic, "__iter__") else None,
    }


def cross_sectional_correlation(
    gs_panel: pd.DataFrame,
    target_panel: pd.DataFrame,
) -> float:
    """Average daily cross-sectional Spearman correlation between two panels."""
    common = gs_panel.index.intersection(target_panel.index)
    if len(common) < 5:
        return np.nan
    daily_corrs = []
    for dt in common:
        a = gs_panel.loc[dt].dropna()
        b = target_panel.loc[dt].dropna()
        shared = a.index.intersection(b.index)
        if len(shared) < 30:
            continue
        daily_corrs.append(a[shared].corr(b[shared], method="spearman"))
    return np.nanmean(daily_corrs) if daily_corrs else np.nan


def top_k_strategy_returns(
    gs_panel: pd.DataFrame,
    close: pd.DataFrame,
    top_k: int = 50,
    rebalance_days: int = 20,
) -> pd.Series:
    """Simple top-K equal-weight strategy — daily returns.

    Rebalance every `rebalance_days` trading days.
    """
    dates = gs_panel.index.sort_values()
    rebalance_dates = dates[::rebalance_days]
    daily_rets = close.pct_change()
    port_rets = []
    for i, rb_date in enumerate(rebalance_dates):
        if rb_date not in gs_panel.index:
            continue
        scores = gs_panel.loc[rb_date].dropna()
        if len(scores) < top_k:
            selected = scores.index.tolist()
        else:
            selected = scores.nlargest(top_k).index.tolist()
        next_rb = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else dates[-1]
        period_dates = daily_rets.loc[rb_date:next_rb].index
        if rb_date in period_dates:
            period_dates = period_dates[period_dates != rb_date]
        for dt in period_dates:
            if dt not in daily_rets.index:
                continue
            r = daily_rets.loc[dt, daily_rets.columns.intersection(selected)]
            port_rets.append(r.mean())
    return pd.Series(port_rets, name="strategy_ret")


def strategy_metrics(returns: pd.Series) -> dict:
    """Compute strategy performance metrics."""
    if returns.empty or returns.isna().all():
        return {
            "ann_ret": None,
            "ann_vol": None,
            "sharpe": None,
            "max_dd": None,
            "calmar": None,
            "pos_month_pct": None,
        }
    ret = returns.dropna()
    ann_factor = 252
    ann_ret = ret.mean() * ann_factor
    ann_vol = ret.std() * np.sqrt(ann_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = ret.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    pos_month_pct = (monthly > 0).mean()
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "pos_month_pct": pos_month_pct,
    }


def print_table(rows: list[dict], keys: list[str] | None = None) -> None:
    if not rows:
        return
    if keys is None:
        keys = list(rows[0].keys())
    header = "  " + " | ".join(k for k in keys)
    sep = "  " + "-".join("-" * len(k) for k in keys)
    print(header)
    print(sep)
    for row in rows:
        vals = []
        for k in keys:
            v = row.get(k, "")
            if isinstance(v, float):
                vals.append(f"{v:>8.4f}" if abs(v) < 100 else f"{v:>8.0f}")
            elif v is None:
                vals.append("     NA")
            else:
                vals.append(f"{v!s:>8s}")
        print("  " + " | ".join(vals))


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    cache = FactorCache()
    eval_obj = FactorEval()

    all_ic_results: list[dict] = []
    all_corr_results: list[dict] = []
    all_strategy_results: list[dict] = []

    for label, start, end in PERIODS:
        print(f"\n{'=' * 64}")
        print(f"  PERIOD: {label}  ({start} ~ {end})")
        print(f"{'=' * 64}")

        gs = compute_growth_score(cache, start, end)
        if gs is None or gs.empty:
            print("  [SKIP] growth_score not computable — data missing")
            continue

        # ── 1. Returns panel ──
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv.get("close")
        if close is None or close.empty:
            print("  [SKIP] no market data")
            continue
        returns = close.pct_change(5).shift(-5)

        # ── 2. IC test: growth_score ──
        ic_row = compute_ic_ir(eval_obj, gs, returns, "growth_score")
        ic_row["period"] = label
        all_ic_results.append(ic_row)

        # ── 3. IC comparison vs prod_* factors ──
        for pf in PROD_FACTORS:
            try:
                pf_panel = cache.get(pf, start, end)
                if pf_panel is not None and not pf_panel.empty:
                    r = compute_ic_ir(eval_obj, pf_panel, returns, pf)
                    r["period"] = label
                    all_ic_results.append(r)
            except Exception as e:
                logger.warning("Could not load %s: %s", pf, e)

        # ── 4. Cross-sectional correlation with prod_* ──
        print("\n  --- Cross-sectional correlation with prod_* ---")
        corr_rows = []
        for pf in PROD_FACTORS:
            try:
                pf_panel = cache.get(pf, start, end)
                if pf_panel is not None and not pf_panel.empty:
                    c = cross_sectional_correlation(gs, pf_panel)
                    if not np.isnan(c):
                        corr_rows.append({"factor": pf, f"corr_{label}": c})
            except Exception:
                pass
        print_table(corr_rows, ["factor", f"corr_{label}"])
        all_corr_results.append((label, corr_rows))

        # ── 5. Top-K strategy ──
        print(f"\n  --- Top-{TOP_K} equal-weight strategy ---")
        strat_rets = top_k_strategy_returns(
            gs, close, top_k=TOP_K, rebalance_days=REBALANCE_DAYS
        )
        if label == "train":
            bench_rets = close.pct_change().mean(axis=1)
            # Align bench to strat periods
            bench_rets = bench_rets.reindex(strat_rets.index).dropna()
            strat_rets_aligned = strat_rets.reindex(bench_rets.index).dropna()
            sm = strategy_metrics(strat_rets_aligned)
            bm = strategy_metrics(bench_rets)
        else:
            sm = strategy_metrics(strat_rets)
            bm = strategy_metrics(close.pct_change().mean(axis=1))

        sr = {"period": label, "type": "strategy", **sm}
        br = {"period": label, "type": "benchmark", **bm}
        all_strategy_results.append(sr)
        all_strategy_results.append(br)

        print(
            f"  Strategy:  AnnRet={sm.get('ann_ret', 'NA'):>+8.4f}  "
            f"Sharpe={sm.get('sharpe', 'NA'):>8.4f}  "
            f"MaxDD={sm.get('max_dd', 'NA'):>8.4f}  "
            f"Calmar={sm.get('calmar', 'NA'):>8.4f}  "
            f"PosM%={sm.get('pos_month_pct', 'NA'):>8.2%}"
        )
        print(
            f"  Benchmark: AnnRet={bm.get('ann_ret', 'NA'):>+8.4f}  "
            f"Sharpe={bm.get('sharpe', 'NA'):>8.4f}  "
            f"MaxDD={bm.get('max_dd', 'NA'):>8.4f}"
        )

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 64}")
    print("  SUMMARY: IC COMPARISON (growth_score vs prod_*)")
    print(f"{'=' * 64}")
    ic_df = pd.DataFrame(all_ic_results)
    if not ic_df.empty:
        for period in ic_df["period"].unique():
            sub = ic_df[ic_df["period"] == period]
            print(f"\n  [{period}]")
            print_table(
                sub.to_dict("records"), ["factor", "mean_ic", "ir", "t_stat", "p_value"]
            )

    print(f"\n{'=' * 64}")
    print(f"  SUMMARY: STRATEGY PERFORMANCE (Top-{TOP_K}, rebal={REBALANCE_DAYS}d)")
    print(f"{'=' * 64}")
    for sr in all_strategy_results:
        print(
            f"  [{sr['period']}] {sr['type']:>9s}:  "
            f"AnnRet={sr.get('ann_ret', 'NA'):>+8.4f}  "
            f"Sharpe={sr.get('sharpe', 'NA'):>8.4f}  "
            f"MaxDD={sr.get('max_dd', 'NA'):>8.4f}  "
            f"Calmar={sr.get('calmar', 'NA'):>8.4f}"
        )

    # ── Verdict ──
    print(f"\n{'=' * 64}")
    print("  VERDICT")
    print(f"{'=' * 64}")

    targets = [
        ("Sharpe > 1.0", "sharpe", 1.0, "strat"),
        ("Max DD < -25%", "max_dd", -0.25, "strat"),
    ]
    for label, key, threshold, src in targets:
        vals = []
        for sr in all_strategy_results:
            if sr.get("type") == src:
                v = sr.get(key)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    vals.append(v)
        if vals:
            avg = np.mean(vals)
            passed = (avg > threshold) if ">" in label else (avg < threshold)
            status = "✅ PASS" if passed else "❌ FAIL"
            print(
                f"  {status}  {label}  (avg={avg:.4f}, vals={[round(v, 4) for v in vals]})"
            )

    corr_vals = []
    for label, rows in all_corr_results:
        for r in rows:
            if "prod_amt_std" in r.get("factor", ""):
                v = r.get(f"corr_{label}")
                if v is not None and not np.isnan(v):
                    corr_vals.append(v)
    if corr_vals:
        avg_corr = np.mean(corr_vals)
        passed = abs(avg_corr) < 0.5
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}  corr(P6) < 0.5  (avg={avg_corr:.4f})")
    else:
        print("  ⚠️  corr(P6) could not be computed")

    print("\n  Legend: train=2018-2020  oos1=2021-2023  oos2=2024-2026")


if __name__ == "__main__":
    main()
