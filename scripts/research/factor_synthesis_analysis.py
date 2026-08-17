"""Factor Synthesis Analysis — identify truly useful synthetic factors.

Reads scan CSV + cached factor panels, re-evaluates each candidate,
computes correlation with all existing factors, and applies the full
4-gate filter from the plan:

  1. |IC| > 0.02
  2. |ICIR| > 0.3
  3. max_corr_with_existing < 0.7  (← this is what the scan doesn't check)
  4. n_stocks > 30

Output: ranked list of novel synthetic factors + per-category summary.

Usage:
  uv run python scripts/research/factor_synthesis_analysis.py

This is a PURE RESEARCH script. Results are printed to stdout and saved to CSV.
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

logger = logging.getLogger("factor_synthesis_analysis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation"
SCAN_CSV = OUT_DIR / "factor_synthesis_scan.csv"

# ═══════════════════════════════════════════════════════════════════
# Data loading (same as scan script)
# ═══════════════════════════════════════════════════════════════════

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


def load_panel(
    start: str,
    end: str,
    n_stocks: int | None = 300,
    min_coverage: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, pd.Series]:
    """Build the (date × symbol) skeleton + raw_columns + returns panel."""
    all_files = sorted(
        glob.glob("data_cache/factors/2025/2025-*-*/factors.parquet")
    ) + sorted(glob.glob("data_cache/factors/2026/2026-*-*/factors.parquet"))
    files = [f for f in all_files if start <= f.split("/")[-2] <= end]
    if not files:
        raise SystemExit(f"No factor files in [{start}, {end}]")
    logger.info("Loading %d files in [%s, %s]", len(files), start, end)

    base_cols = ["date", "symbol", "close"]
    wanted = list(dict.fromkeys(base_cols + list(RAW_FACTORS)))
    parts = []
    for f in files:
        try:
            schema = pd.read_parquet(f, columns=None).columns.tolist()
            usecols = [c for c in wanted if c in schema]
            df = pd.read_parquet(f, columns=usecols)
            if df.columns.duplicated().any():
                df = df.loc[:, ~df.columns.duplicated()]
            df = df[
                df["symbol"].astype(str).str.contains(r"\.S[ZH]$", regex=True, na=False)
            ]
            parts.append(df)
        except Exception as e:
            logger.debug("skip %s: %s", f, e)
    if not parts:
        msg = "No files loaded successfully"
        raise SystemExit(msg)
    raw = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "symbol"])
    raw = raw.sort_values(["symbol", "date"])
    raw["returns"] = raw.groupby("symbol")["close"].pct_change()

    ind_path = (
        PROJECT_ROOT
        / "data_cache/market_data/meta/industry/fetch_date=2026-06-29/data.parquet"
    )
    if ind_path.exists():
        ind = pd.read_parquet(ind_path, columns=["symbol", "industry_l1"])
        ind["symbol"] = ind["symbol"].str.upper()
        ind = ind.rename(columns={"industry_l1": "industry"})
        raw = raw.merge(ind, on="symbol", how="left")
    else:
        raw["industry"] = np.nan

    MIN_DAYS_FOR_KEEP = 30
    non_nan_counts = raw.groupby("symbol")[RAW_FACTORS[0]].apply(
        lambda s: s.notna().sum()
    )
    coverage = raw.groupby("symbol")[RAW_FACTORS[0]].apply(lambda s: s.notna().mean())
    eligible = non_nan_counts[
        (non_nan_counts >= MIN_DAYS_FOR_KEEP) & (coverage >= min_coverage)
    ]
    good_syms = eligible.sort_values(ascending=False).index.tolist()
    if n_stocks and len(good_syms) > n_stocks:
        good_syms = good_syms[:n_stocks]
    raw = raw[raw["symbol"].isin(good_syms)]
    logger.info(
        "Stocks kept: %d (min coverage %.0f%%)", len(good_syms), min_coverage * 100
    )

    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    dates = sorted(raw["date"].unique())
    syms = sorted(raw["symbol"].unique())
    panel = pd.DataFrame(0.0, index=dates, columns=syms)
    panel.index.name = "date"

    raw_columns: dict[str, pd.DataFrame] = {}
    for col in [*list(RAW_FACTORS), "returns", "industry"]:
        if col not in raw.columns:
            raw_columns[col] = pd.DataFrame(
                np.nan, index=panel.index, columns=panel.columns
            )
            continue
        pv = raw.pivot(index="date", columns="symbol", values=col)
        raw_columns[col] = pv.reindex(index=panel.index, columns=panel.columns)

    returns = raw_columns["returns"]
    return panel, raw_columns, returns


def compute_candidate_panel(
    expression: str,
    panel: pd.DataFrame,
    raw_columns: dict[str, pd.DataFrame],
) -> pd.DataFrame | None:
    """Evaluate a candidate expression and return the wide (date × symbol) panel."""
    try:
        result = evaluate_panel_expression(expression, panel, raw_columns=raw_columns)
    except Exception:
        return None
    if not isinstance(result, pd.Series) or result.notna().sum() < 50:
        return None
    if not isinstance(result.index, pd.MultiIndex):
        return None
    try:
        return result.unstack("symbol")
    except Exception:
        return None


def compute_rank_corr(
    cand_panel: pd.DataFrame,
    existing_panels: dict[str, pd.DataFrame],
    n_jobs: int = 1,
) -> dict[str, float]:
    """Compute Spearman rank correlation between candidate and each existing factor."""
    # Align date/symbol
    common_d = cand_panel.index
    common_s = cand_panel.columns

    result = {}
    for name, exp in existing_panels.items():
        exp_aligned = exp.reindex(index=common_d, columns=common_s)
        if exp_aligned is None or exp_aligned.empty:
            continue
        # Time-series average of cross-sectional rank correlations
        corr_vals = []
        for dt in common_d:
            if dt in cand_panel.index and dt in exp_aligned.index:
                c = cand_panel.loc[dt].rank()
                e = exp_aligned.loc[dt].rank()
                mask = c.notna() & e.notna()
                if mask.sum() > 30:
                    corr_vals.append(c[mask].corr(e[mask]))
        if corr_vals:
            result[name] = np.nanmean(corr_vals)
    return result


# ═══════════════════════════════════════════════════════════════════
# Main analysis
# ═══════════════════════════════════════════════════════════════════


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Factor synthesis analysis")
    parser.add_argument("--start", default="2025-08-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--n-stocks", type=int, default=300)
    parser.add_argument("--icir-threshold", type=float, default=0.3)
    parser.add_argument("--ic-threshold", type=float, default=0.02)
    parser.add_argument("--corr-threshold", type=float, default=0.7)
    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Number of top candidates to analyze for correlation",
    )
    parser.add_argument("--out", default=str(OUT_DIR / "factor_synthesis_analysis.csv"))
    args = parser.parse_args()

    # 1. Load scan results
    if not SCAN_CSV.exists():
        raise SystemExit(f"Run 'factor_synthesis_scan.py' first — {SCAN_CSV} not found")
    scan_df = pd.read_csv(SCAN_CSV)
    logger.info("Loaded %d candidates from scan", len(scan_df))

    # 2. Load factor data for panel construction
    panel, raw_columns, _returns_panel = load_panel(
        args.start,
        args.end,
        n_stocks=args.n_stocks,
    )

    # 3. Build existing factor panels (the raw factors that seed the scan)
    logger.info("Building existing factor panels for correlation analysis...")
    existing_panels: dict[str, pd.DataFrame] = {}
    for col in RAW_FACTORS:
        if col in raw_columns and raw_columns[col] is not None:
            existing_panels[col] = raw_columns[col]
    logger.info("Built %d existing factor panels", len(existing_panels))

    # 4. Focus on candidates that pass IC/ICIR gates
    pass_ic = scan_df[
        (scan_df["ic_mean"].abs() > args.ic_threshold)
        & (scan_df["ic_ir"].abs() > args.icir_threshold)
    ].copy()
    logger.info("Candidates passing IC/ICIR gates: %d / %d", len(pass_ic), len(scan_df))

    # 5. Pick top candidates for correlation analysis
    pass_ic = pass_ic.sort_values("abs_icir", ascending=False)
    to_check = pass_ic.head(args.top_n)
    logger.info(
        "Analyzing top %d candidates for correlation with existing factors...",
        len(to_check),
    )

    # 6. For each candidate, compute correlation with existing factors
    results = []
    t0 = time.time()
    for i, (_, row) in enumerate(to_check.iterrows()):
        cand_panel = compute_candidate_panel(row["expression"], panel, raw_columns)
        if cand_panel is None:
            continue

        correlations = compute_rank_corr(cand_panel, existing_panels)
        if not correlations:
            continue

        max_corr = max(abs(v) for v in correlations.values())
        most_similar = max(correlations, key=lambda k: abs(correlations[k]))

        results.append(
            {
                "category": row["category"],
                "template": row["template"],
                "seed_factor": row["seed_factor"],
                "expression": row["expression"],
                "ic_mean": row["ic_mean"],
                "ic_ir": row["ic_ir"],
                "max_corr_existing": round(max_corr, 4),
                "most_similar_factor": most_similar,
                "most_similar_corr": round(correlations[most_similar], 4),
                "novel": max_corr < args.corr_threshold,
            }
        )

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            logger.info("  [%d/%d] %.1f/s", i + 1, len(to_check), rate)

    logger.info("Done. %d candidates analyzed in %.1fs", len(results), time.time() - t0)

    # 7. Build results DataFrame
    rdf = pd.DataFrame(results)

    # 8. Print summary
    print(f"\n{'=' * 80}")
    print("FACTOR SYNTHESIS ANALYSIS RESULTS")
    print(f"{'=' * 80}")
    print(f"Period: {args.start} ~ {args.end}, {args.n_stocks} stocks")
    print(f"IC/ICIR gate: |IC|>{args.ic_threshold}, |ICIR|>{args.icir_threshold}")
    print(f"Correlation gate: max_corr < {args.corr_threshold}")
    print()

    novel = rdf[rdf["novel"]]
    redundant = rdf[~rdf["novel"]]
    print(f"Truly novel (pass all 4 gates):  {len(novel)} / {len(rdf)}")
    print(
        f"Redundant (max_corr >= {args.corr_threshold}): {len(redundant)} / {len(rdf)}"
    )
    print()

    if len(novel) > 0:
        print("=== TRULY NOVEL SYNTHETIC FACTORS (ranked by ICIR) ===")
        novel_sorted = novel.sort_values("ic_ir", ascending=False)
        cols = [
            "category",
            "template",
            "seed_factor",
            "expression",
            "ic_mean",
            "ic_ir",
            "max_corr_existing",
        ]
        for _, r in novel_sorted.iterrows():
            print(
                f"  [{r['category']:16s}] {r['template']:18s} × {r['seed_factor']:20s}"
            )
            print(
                f"    IC={r['ic_mean']:+.4f}  ICIR={r['ic_ir']:+.2f}  max_corr_with_existing={r['max_corr_existing']:.3f}"
            )
            print(
                f"    Most similar: {r['most_similar_factor']} (|corr|={r['most_similar_corr']:.3f})"
            )
            print(f"    Expression: {r['expression']}")
            print()

    if len(redundant) > 0:
        print("=== REDUNDANT CANDIDATES (high corr with existing) ===")
        redundant_sorted = redundant.sort_values("max_corr_existing", ascending=False)
        for _, r in redundant_sorted.head(10).iterrows():
            print(
                f"  [{r['category']:16s}] {r['template']:18s} × {r['seed_factor']:20s}"
            )
            print(
                f"    ICIR={r['ic_ir']:+.2f}  max_corr={r['max_corr_existing']:.3f}  →  {r['most_similar_factor']}"
            )
            print()

    # 9. Per-category summary
    print("=== PER-CATEGORY SUMMARY ===")
    for cat in rdf["category"].unique():
        sub = rdf[rdf["category"] == cat]
        n_novel = sub["novel"].sum()
        n_total = len(sub)
        if n_total > 0:
            print(
                f"  [{cat:16s}] {n_novel}/{n_total} novel  "
                f"(best ICIR: {sub['ic_ir'].max():+.2f}, "
                f"mean max_corr: {sub['max_corr_existing'].mean():.3f})"
            )

    # 10. Key findings: which templates consistently produce novel factors?
    print("\n=== TEMPLATE EFFECTIVENESS ===")
    for tpl in rdf["template"].unique():
        sub = rdf[rdf["template"] == tpl]
        n_novel = sub["novel"].sum()
        n_total = len(sub)
        mean_corr = sub["max_corr_existing"].mean()
        mean_icir = sub["ic_ir"].mean()
        if n_total > 0:
            print(
                f"  {tpl:20s}: {n_novel}/{n_total} novel  "
                f"(avg max_corr={mean_corr:.3f}, avg ICIR={mean_icir:+.2f})"
            )

    # 11. Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(out_path, index=False)
    logger.info("Saved %d rows to %s", len(rdf), out_path)

    # 12. Recommendations
    print(f"\n{'=' * 80}")
    print("RECOMMENDATIONS")
    print(f"{'=' * 80}")
    novel_by_cat = (
        novel.groupby("category")
        .agg(
            n=("expression", "count"),
            avg_icir=("ic_ir", "mean"),
        )
        .sort_values("avg_icir", ascending=False)
    )
    print("Categories with most novel candidates:")
    for cat, row_n in novel_by_cat.iterrows():
        print(f"  {cat:16s}: {row_n['n']} novel, avg ICIR={row_n['avg_icir']:+.2f}")

    if len(novel) > 0:
        print(f"\nTop {min(5, len(novel))} candidates to register as formal factors:")
        for _, r in novel_sorted.head(5).iterrows():
            print(f"  '{r['expression']}'")
            print(
                f"    → IC={r['ic_mean']:.4f}, ICIR={r['ic_ir']:.2f}, max_corr={r['max_corr_existing']:.3f}"
            )


if __name__ == "__main__":
    main()
