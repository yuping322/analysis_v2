"""Targeted novelty analysis for batch4 templates (11 untapped DSL functions).
Reads the new_batch4 scan CSV, filters to batch4 templates only,
computes max_corr_existing for every passing candidate.
"""

from __future__ import annotations

import glob
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

logger = logging.getLogger("batch4_analysis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation"
SCAN_CSV = OUT_DIR / "factor_synthesis_new_batch4.csv"

BATCH4_TPL = [
    "abs_dev_20",
    "ts_shift_1",
    "ts_product_5",
    "autocorr_5",
    "autocorr_20",
    "humpdecay_5",
    "vec_max_rank",
    "vec_min_rank",
    "vec_sum_rank",
    "sign_power_cube",
    "bucket_5",
]

RAW_FACTORS = [
    "momentum_20",
    "momentum_10",
    "rsi_14",
    "ma_5",
    "ma_20",
    "ma_60",
    "market_cap",
    "volatility_20",
    "volatility_60",
    "beta",
    "size",
    "pe_ratio",
    "pb_ratio",
    "earnings_yield",
    "book_to_price",
    "roe_ttm",
    "roa_ttm",
    "gross_profit_margin",
    "amount_ma_5",
    "amount_ma_20",
    "turnover_ratio",
    "inc_revenue_yoy",
    "inc_net_profit_yoy",
    "close",
    "returns",
]


def load_panel(start, end, n_stocks=300, min_coverage=0.5):
    all_files = sorted(
        glob.glob("data_cache/factors/2025/2025-*-*/factors.parquet")
    ) + sorted(glob.glob("data_cache/factors/2026/2026-*-*/factors.parquet"))
    files = [f for f in all_files if start <= f.split("/")[-2] <= end]
    parts = []
    for f in files:
        try:
            schema = pd.read_parquet(f, columns=None).columns.tolist()
            usecols = [c for c in ["date", "symbol", *RAW_FACTORS] if c in schema]
            df = pd.read_parquet(f, columns=usecols)
            df = df.loc[:, ~df.columns.duplicated()]
            df = df[
                df["symbol"].astype(str).str.contains(r"\.S[ZH]$", regex=True, na=False)
            ]
            parts.append(df)
        except:
            pass
    raw = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "symbol"])
    raw = raw.sort_values(["symbol", "date"])
    raw["returns"] = raw.groupby("symbol")["close"].pct_change()

    non_nan = raw.groupby("symbol")[RAW_FACTORS[0]].apply(lambda s: s.notna().sum())
    cov = raw.groupby("symbol")[RAW_FACTORS[0]].apply(lambda s: s.notna().mean())
    eligible = non_nan[(non_nan >= 30) & (cov >= min_coverage)]
    good = eligible.sort_values(ascending=False).index.tolist()
    if n_stocks and len(good) > n_stocks:
        good = good[:n_stocks]
    raw = raw[raw["symbol"].isin(good)]
    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]

    dates = sorted(raw["date"].unique())
    syms = sorted(raw["symbol"].unique())
    panel = pd.DataFrame(0.0, index=dates, columns=syms)
    panel.index.name = "date"

    raw_columns = {}
    for col in [*RAW_FACTORS, "returns"]:
        if col not in raw.columns:
            raw_columns[col] = pd.DataFrame(
                np.nan, index=panel.index, columns=panel.columns
            )
            continue
        pv = raw.pivot(index="date", columns="symbol", values=col)
        raw_columns[col] = pv.reindex(index=panel.index, columns=panel.columns)
    return panel, raw_columns, raw_columns["returns"]


def candidate_panel(expr, panel, raw_columns):
    try:
        result = evaluate_panel_expression(expr, panel, raw_columns=raw_columns)
    except:
        return None
    if not isinstance(result, pd.Series) or result.notna().sum() < 50:
        return None
    if not isinstance(result.index, pd.MultiIndex):
        return None
    try:
        return result.unstack("symbol")
    except:
        return None


def rank_corr(cand, existing):
    common_d, common_s = cand.index, cand.columns
    result = {}
    for name, exp in existing.items():
        e = exp.reindex(index=common_d, columns=common_s)
        if e is None or e.empty:
            continue
        corrs = []
        for dt in common_d:
            if dt not in cand.index or dt not in e.index:
                continue
            c, e_s = cand.loc[dt].rank(), e.loc[dt].rank()
            mask = c.notna() & e_s.notna()
            if mask.sum() > 30:
                corrs.append(c[mask].corr(e_s[mask]))
        if corrs:
            result[name] = np.nanmean(corrs)
    return result


def main():
    df = pd.read_csv(SCAN_CSV)
    sub = df[df["template"].isin(BATCH4_TPL)].copy()
    logger.info("Loaded %d/%d batch4 candidates", len(sub), len(df))

    panel, raw_columns, _returns = load_panel("2025-08-01", "2025-12-31", n_stocks=300)
    existing = {
        c: raw_columns[c]
        for c in RAW_FACTORS
        if c in raw_columns and raw_columns[c] is not None
    }
    logger.info("Built %d existing factor panels", len(existing))

    pass_ic = sub[(sub["ic_mean"].abs() > 0.02) & (sub["ic_ir"].abs() > 0.3)].copy()
    logger.info("Pass IC/ICIR: %d/%d", len(pass_ic), len(sub))

    results = []
    t0 = time.time()
    for i, (_, row) in enumerate(pass_ic.iterrows()):
        cp = candidate_panel(row["expression"], panel, raw_columns)
        if cp is None:
            continue
        corrs = rank_corr(cp, existing)
        if not corrs:
            continue
        max_c = max(abs(v) for v in corrs.values())
        most = max(corrs, key=lambda k: abs(corrs[k]))
        results.append(
            {
                "template": row["template"],
                "seed_factor": row["seed_factor"],
                "expression": row["expression"],
                "ic_mean": row["ic_mean"],
                "ic_ir": row["ic_ir"],
                "max_corr_existing": round(max_c, 4),
                "most_similar_factor": most,
                "most_similar_corr": round(corrs[most], 4),
                "novel": max_c < 0.7,
            }
        )
        if (i + 1) % 20 == 0:
            logger.info(
                "  [%d/%d] %.1f/s",
                i + 1,
                len(pass_ic),
                (i + 1) / (time.time() - t0 + 1e-6),
            )

    rdf = pd.DataFrame(results)
    logger.info("Done: %d candidates, %d novel", len(rdf), rdf["novel"].sum())

    print(f"\n{'=' * 70}")
    print("BATCH4 NOVELTY ANALYSIS RESULTS")
    print(f"{'=' * 70}")
    for tpl in BATCH4_TPL:
        tdf = rdf[rdf["template"] == tpl]
        if len(tdf) == 0:
            print(f"\n{tpl:20s}: 0 candidates analyzed (all failed IC/ICIR or no data)")
            continue
        n_novel = tdf["novel"].sum()
        print(
            f"\n{tpl:20s}: {n_novel}/{len(tdf)} novel (mean max_corr={tdf['max_corr_existing'].mean():.3f})"
        )
        for _, r2 in tdf.iterrows():
            print(
                f"  {r2['seed_factor']:20s} IC={r2['ic_mean']:+.4f} ICIR={r2['ic_ir']:+.2f} max_corr={r2['max_corr_existing']:.3f} novel={r2['novel']}"
            )

    out_path = OUT_DIR / "factor_synthesis_new_batch4_analysis_full.csv"
    rdf.to_csv(out_path, index=False)
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()
