"""
弱因子合成强因子 — 基于已有 CSV 因子数据，通过聚类去冗余 + IC_IR 加权合成。

策略:
  1. 过滤: 保留 |IC| > 0 的因子
  2. 反转: 负 IC_IR 因子取反
  3. 聚类: 层次聚类 (Spearman |corr| >= 0.5 归为一簇)
  4. 选代表: 每簇选 |IC_IR| 最大
  5. Z-score: 截面标准化
  6. 合成: IC_IR 加权组合
  7. 评估: 对比原始因子

用法:
    python scripts/build_composite_factor.py
    python scripts/build_composite_factor.py --years 2026 --corr-threshold 0.4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import average, fcluster
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.evaluation.statistics.factor_returns import compute_factor_returns

from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics

logger = logging.getLogger(__name__)

META_COLS = [
    "instrument",
    "trade_date",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "price_no_fq",
    "is_suspended",
    "is_st",
    "risk_flag",
    "is_limit",
    "future_return_1d",
]

DATA_ROOT = (
    Path(__file__).resolve().parent.parent / "data_cache" / "ml_data" / "factors_all"
)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output" / "composite_factor"


def load_data(years: list[str]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load CSV data and build factor panels + close panel."""
    all_dfs = []
    for year in years:
        year_dir = DATA_ROOT / year
        if not year_dir.exists():
            continue
        for f in sorted(year_dir.glob("factors_*.csv")):
            try:
                df = pd.read_csv(f)
                if len(df) > 0:
                    all_dfs.append(df)
            except Exception:
                pass

    full = pd.concat(all_dfs, ignore_index=True)
    full["trade_date"] = pd.to_datetime(full["trade_date"])
    full = full.set_index(["trade_date", "instrument"]).sort_index()

    factor_cols = [c for c in full.columns if c not in META_COLS]
    close_panel = full["close"].unstack("instrument")

    factor_panels: dict[str, pd.DataFrame] = {}
    for col in factor_cols:
        panel = full[col].unstack("instrument")
        panel = panel.dropna(how="all", axis=0).dropna(how="all", axis=1)
        if panel.shape[0] >= 10 and panel.shape[1] >= 30:
            factor_panels[col] = panel

    return factor_panels, close_panel


def compute_correlation_matrix(
    panels: dict[str, pd.DataFrame],
    invert_set: set[str],
    sample_step: int = 3,
    max_stocks: int = 400,
) -> tuple[list[str], np.ndarray]:
    """Compute time-series average Spearman rank correlation matrix."""
    names = sorted(panels.keys())
    n = len(names)
    corr_sum = np.zeros((n, n))
    count = 0

    first_panel = panels[names[0]]
    dates = sorted(first_panel.index)
    sampled_dates = dates[::sample_step]

    # Find top stocks by coverage
    coverage = pd.Series(dict.fromkeys(first_panel.columns, 0), dtype=float)
    for name in names:
        for s in panels[name].columns:
            if s in coverage.index:
                coverage[s] += 1
    top_stocks = coverage.nlargest(max_stocks).index.tolist()

    for date in sampled_dates:
        rank_vectors = {}
        for name in names:
            fp = panels[name]
            if date not in fp.index:
                continue
            row = fp.loc[date]
            common = [s for s in top_stocks if s in row.index and pd.notna(row[s])]
            if len(common) < 30:
                continue
            vals = row[common]
            ranks = vals.rank()
            if name in invert_set:
                ranks = -ranks
            rank_vectors[name] = ranks

        if len(rank_vectors) < 2:
            continue

        common_names = sorted(rank_vectors.keys())
        idx_map = {n: i for i, n in enumerate(common_names)}
        m = len(common_names)
        mat = np.zeros((m, m))

        for i in range(m):
            for j in range(i, m):
                ni, nj = common_names[i], common_names[j]
                common_idx = rank_vectors[ni].index.intersection(rank_vectors[nj].index)
                if len(common_idx) < 30:
                    continue
                c = (
                    rank_vectors[ni]
                    .loc[common_idx]
                    .corr(rank_vectors[nj].loc[common_idx])
                )
                mat[i, j] = mat[j, i] = c

        for i in range(m):
            for j in range(m):
                ni, nj = common_names[i], common_names[j]
                gi, gj = names.index(ni), names.index(nj)
                corr_sum[gi, gj] += mat[i, j]

        count += 1

    if count > 0:
        corr_sum /= count
    np.fill_diagonal(corr_sum, 1.0)
    return names, corr_sum


def cluster_factors(
    names: list[str],
    corr: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Hierarchical clustering with correlation-based distance."""
    dist = 1.0 - np.abs(corr)
    dist = np.clip(dist, 0, 2)
    condensed = squareform(dist, checks=False)
    linkage = average(condensed)
    labels = fcluster(linkage, t=1.0 - threshold, criterion="distance")
    return labels, linkage


def zscore_normalize(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score normalization."""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.subtract(mean, axis=0).div(std, axis=0).fillna(0)


def build_composite(
    combo: list[str],
    scheme: str,
    zscore_panels: dict[str, pd.DataFrame],
    weights: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Build weighted composite factor panel."""
    total_w = sum(weights[n][scheme] for n in combo)
    if total_w == 0:
        total_w = 1.0
    result = None
    for name in combo:
        w = weights[name][scheme] / total_w
        if result is None:
            result = zscore_panels[name] * w
        else:
            result = result + zscore_panels[name] * w
    return result


def evaluate_composite(
    composite_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    name: str = "composite",
) -> dict:
    """Evaluate a composite factor panel."""
    from analysis_v2.evaluation.statistics.enhanced_metrics import (
        compute_enhanced_metrics,
    )

    metrics = compute_enhanced_metrics(
        {name: composite_panel},
        close_panel,
        min_dates=10,
        min_stocks=30,
    )
    returns_panel = close_panel.pct_change(fill_method=None).shift(-1)
    rets = compute_factor_returns(
        {name: composite_panel},
        returns_panel,
        n_quantiles=5,
        min_dates=30,
        min_stocks=30,
    )

    result = {}
    if not metrics.empty:
        m = metrics.iloc[0]
        result.update(
            {
                "ic_mean": m["ic_mean"],
                "ic_ir": m["ic_ir"],
                "ic_pos_ratio": m["ic_pos_ratio"],
                "ann_spread": m["ann_spread"],
                "monotonicity": m["monotonicity"],
                "ls_sharpe": m["ls_sharpe"],
                "ls_max_dd": m["ls_max_dd"],
                "turnover": m["turnover"],
                "total_score": m["total_score"],
                "grade": m["grade"],
            }
        )
    if not rets.empty:
        r = rets.iloc[0]
        result.update(
            {
                "annualized_spread": r["annualized_spread"],
                "sharpe_ratio": r["sharpe_ratio"],
                "max_drawdown": r["max_drawdown"],
                "win_rate": r["win_rate"],
                "spread_t_stat": r["spread_t_stat"],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="弱因子合成强因子")
    parser.add_argument("--years", type=str, default="2026", help="年份")
    parser.add_argument(
        "--corr-threshold", type=float, default=0.5, help="聚类相关阈值"
    )
    parser.add_argument("--max-k", type=int, default=8, help="最大组合因子数")
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR), help="输出目录")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    years = [y.strip() for y in args.years.split(",")]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load data ──
    logger.info("=" * 60)
    logger.info("Step 1: Loading data...")
    t0 = time.time()
    factor_panels, close_panel = load_data(years)
    logger.info("Loaded %d factors in %.1fs", len(factor_panels), time.time() - t0)

    # ── Step 2: Quick scan to get IC/IR ──
    logger.info("=" * 60)
    logger.info("Step 2: Quick scanning all factors...")
    t0 = time.time()
    scan_df = compute_enhanced_metrics(
        factor_panels, close_panel, min_dates=10, min_stocks=30
    )
    logger.info("Scanned %d factors in %.1fs", len(scan_df), time.time() - t0)

    # ── Step 3: Filter positive IC factors ──
    logger.info("=" * 60)
    logger.info("Step 3: Filtering factors...")
    positive = scan_df[scan_df["ic_mean"].abs() > 0.001].copy()
    logger.info("Factors with |IC| > 0.001: %d (from %d)", len(positive), len(scan_df))

    # Identify factors to invert (negative IC_IR = reverse signal)
    invert_set = set(positive[positive["ic_ir"] < 0]["factor"].tolist())
    logger.info("Factors to invert (negative IC_IR): %d", len(invert_set))

    candidate_names = positive["factor"].tolist()
    candidate_panels = {
        n: factor_panels[n] for n in candidate_names if n in factor_panels
    }
    logger.info("Candidate panels: %d", len(candidate_panels))

    # ── Step 4: Correlation + Clustering ──
    logger.info("=" * 60)
    logger.info("Step 4: Computing correlation matrix...")
    t0 = time.time()
    names, corr_mat = compute_correlation_matrix(candidate_panels, invert_set)
    logger.info(
        "Correlation matrix %dx%d in %.1fs", len(names), len(names), time.time() - t0
    )

    logger.info("Clustering (threshold=%.1f)...", args.corr_threshold)
    clusters, _linkage = cluster_factors(names, corr_mat, args.corr_threshold)
    n_clusters = len(set(clusters))
    logger.info("Clusters: %d (from %d factors)", n_clusters, len(names))

    # ── Step 5: Select best per cluster ──
    logger.info("=" * 60)
    logger.info("Step 5: Selecting best per cluster...")
    cluster_map: dict[int, list[str]] = {}
    for cl in sorted(set(clusters)):
        members = [names[i] for i in range(len(names)) if clusters[i] == cl]
        members.sort(
            key=lambda x: abs(
                float(positive[positive["factor"] == x]["ic_ir"].values[0])
            ),
            reverse=True,
        )
        cluster_map[cl] = members

    selected = [cluster_map[cl][0] for cl in sorted(cluster_map)]
    logger.info("Selected %d factors (1 per cluster):", len(selected))
    for cl in sorted(cluster_map):
        members = cluster_map[cl]
        best = members[0]
        ic_ir_val = float(positive[positive["factor"] == best]["ic_ir"].values[0])
        logger.info(
            "  Cluster %2d (%2d members): %-40s |IC_IR|=%.4f",
            cl,
            len(members),
            best,
            abs(ic_ir_val),
        )

    # ── Step 6: Z-score normalize ──
    logger.info("=" * 60)
    logger.info("Step 6: Z-score normalizing...")
    zscore_panels: dict[str, pd.DataFrame] = {}
    for name in selected:
        fp = candidate_panels[name].copy()
        if name in invert_set:
            fp = -fp
        zscore_panels[name] = zscore_normalize(fp)
    logger.info("Normalized %d panels", len(zscore_panels))

    # ── Step 7: Compute weights ──
    logger.info("=" * 60)
    logger.info("Step 7: Computing weights...")
    weights: dict[str, dict[str, float]] = {}
    for name in selected:
        row = positive[positive["factor"] == name].iloc[0]
        ic, ir = row["ic_mean"], row["ic_ir"]
        weights[name] = {
            "ew": 1.0,
            "icir": abs(ic * ir) if not (np.isnan(ir) or ir == 0) else 1.0,
            "ir": abs(ir) if not (np.isnan(ir) or ir == 0) else 1.0,
        }

    # ── Step 8: Build composite (all selected factors) ──
    logger.info("=" * 60)
    logger.info("Step 8: Building composite factor...")

    # Build composite with all selected factors
    all_combo = selected
    results = []

    for scheme in ["ew", "icir", "ir"]:
        logger.info(
            "Building composite with scheme=%s, %d factors...", scheme, len(all_combo)
        )
        t0 = time.time()
        composite = build_composite(all_combo, scheme, zscore_panels, weights)
        logger.info("Built in %.1fs", time.time() - t0)

        eval_result = evaluate_composite(
            composite, close_panel, name=f"composite_{scheme}"
        )
        eval_result["scheme"] = scheme
        eval_result["n_factors"] = len(all_combo)
        eval_result["factors"] = ",".join(all_combo)
        results.append(eval_result)

        logger.info(
            "  composite_%s: IC=%.4f, IR=%.4f, AnnSpread=%.4f, Sharpe=%.2f, Score=%.1f, Grade=%s",
            scheme,
            eval_result.get("ic_mean", 0),
            eval_result.get("ic_ir", 0),
            eval_result.get("annualized_spread", 0),
            eval_result.get("sharpe_ratio", 0),
            eval_result.get("total_score", 0),
            eval_result.get("grade", "N/A"),
        )

    # ── Step 9: Enumerate top K combinations ──
    logger.info("=" * 60)
    logger.info("Step 9: Enumerating top-K combinations...")
    from itertools import combinations

    # Sort selected factors by |IC_IR|
    sorted_selected = sorted(
        selected,
        key=lambda x: abs(float(positive[positive["factor"] == x]["ic_ir"].values[0])),
        reverse=True,
    )

    # Use top N factors as the pool for enumeration
    pool_size = min(15, len(sorted_selected))
    pool = sorted_selected[:pool_size]
    logger.info("Enumeration pool: %d factors (top by |IC_IR|)", pool_size)
    for f in pool:
        ir = abs(float(positive[positive["factor"] == f]["ic_ir"].values[0]))
        logger.info("  %-40s |IC_IR|=%.4f", f, ir)

    enum_results = []
    for k in range(2, min(args.max_k + 1, pool_size + 1)):
        n_combos = len(list(combinations(pool, k)))
        logger.info("Enumerating k=%d: %d combinations...", k, n_combos)
        for combo in combinations(pool, k):
            for scheme in ["ew", "icir", "ir"]:
                try:
                    composite = build_composite(
                        list(combo), scheme, zscore_panels, weights
                    )
                    eval_result = evaluate_composite(
                        composite, close_panel, name="combo"
                    )
                    eval_result["scheme"] = scheme
                    eval_result["k"] = k
                    eval_result["factors"] = ",".join(combo)
                    enum_results.append(eval_result)
                except Exception:
                    pass

    if enum_results:
        enum_df = pd.DataFrame(enum_results)
        enum_df = enum_df.sort_values("total_score", ascending=False)
        enum_df.to_csv(output_dir / "composite_enumeration.csv", index=False)
        logger.info("Enumerated %d combinations", len(enum_df))
        logger.info("Top 10:")
        top10 = enum_df.head(10)
        for _, row in top10.iterrows():
            logger.info(
                "  k=%d scheme=%s score=%.1f grade=%s IC=%.4f IR=%.4f spread=%.4f sharpe=%.2f | %s",
                row["k"],
                row["scheme"],
                row["total_score"],
                row.get("grade", "?"),
                row["ic_mean"],
                row["ic_ir"],
                row.get("annualized_spread", 0),
                row.get("sharpe_ratio", 0),
                row["factors"],
            )

    # ── Step 10: Compare with best individual factor ──
    logger.info("=" * 60)
    logger.info("Step 10: Comparison — Composite vs Best Individual")
    best_individual = scan_df.loc[scan_df["total_score"].idxmax()]
    logger.info(
        "Best individual: %s (score=%.1f, IC=%.4f, IR=%.4f)",
        best_individual["factor"],
        best_individual["total_score"],
        best_individual["ic_mean"],
        best_individual["ic_ir"],
    )

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "composite_results.csv", index=False)

    # Save cluster info
    cluster_info = []
    for cl in sorted(cluster_map):
        for _i, member in enumerate(cluster_map[cl]):
            row = positive[positive["factor"] == member].iloc[0]
            cluster_info.append(
                {
                    "cluster": cl,
                    "factor": member,
                    "is_selected": member == cluster_map[cl][0],
                    "ic_mean": row["ic_mean"],
                    "ic_ir": row["ic_ir"],
                    "total_score": row["total_score"],
                    "grade": row["grade"],
                }
            )
    pd.DataFrame(cluster_info).to_csv(output_dir / "cluster_info.csv", index=False)

    # Save selected factors
    pd.DataFrame({"factor": selected}).to_csv(
        output_dir / "selected_factors.csv", index=False
    )

    logger.info("=" * 60)
    logger.info("Done! Results saved to %s", output_dir)
    logger.info("Files: %s", sorted(output_dir.glob("*.csv")))


if __name__ == "__main__":
    main()
