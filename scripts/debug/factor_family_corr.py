"""分析因子家族组内和组间相关性"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import glob
from collections import defaultdict
from analysis_v2.ml.v2.family.family_map import FAMILY_MAP


def load_factor_data(year: str = "2025", max_days: int = 50):
    """加载因子数据"""
    factor_dir = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors"
    parquet_files = sorted(glob.glob(f"{factor_dir}/{year}/*/factors.parquet"))
    parquet_files = parquet_files[:max_days]
    print(f"Loading {len(parquet_files)} parquet files for {year}...")

    # Get all factor names from family_map
    all_factors = set()
    for factors in FAMILY_MAP.values():
        all_factors.update(factors)

    # First, scan to find available columns
    available_factors = all_factors.copy()
    for fp in parquet_files[:5]:
        try:
            schema = pq.read_schema(fp)
            available_in_file = set(schema.names)
            available_factors &= available_in_file
        except Exception:
            continue

    available_factors = list(available_factors & all_factors)
    print(f"Available factors from family_map: {len(available_factors)}")

    # Read all files
    dfs = []
    for fp in parquet_files:
        try:
            df = pd.read_parquet(fp, columns=["date", "symbol"] + available_factors)
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        print("No data loaded!")
        return None

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined shape: {combined.shape}")
    return combined


def compute_within_family_corr(df, family_map):
    """计算组内相关性: 每个家族的因子间平均相关性"""
    results = {}
    for family, factors in family_map.items():
        existing = [f for f in factors if f in df.columns]
        if len(existing) < 2:
            results[family] = {"mean_corr": np.nan, "max_corr": np.nan, "n_factors": len(existing), "n_pairs": 0}
            continue

        subset = df[existing].rank(axis=0, pct=True)
        corr_matrix = subset.corr(method="spearman")
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        values = corr_matrix.values[mask]

        results[family] = {
            "mean_corr": np.nanmean(values),
            "max_corr": np.nanmax(values),
            "n_factors": len(existing),
            "n_pairs": len(values),
        }
    return results


def compute_between_family_corr(df, family_map):
    """计算组间相关性: 不同家族因子间的平均相关性"""
    families = list(family_map.keys())
    family_factors = {}
    for family in families:
        existing = [f for f in family_map[family] if f in df.columns]
        if existing:
            family_factors[family] = existing

    results = {}
    for i, f1 in enumerate(families):
        for j, f2 in enumerate(families):
            if i >= j:
                continue
            if f1 not in family_factors or f2 not in family_factors:
                continue

            subset1 = df[family_factors[f1]].rank(axis=0, pct=True)
            subset2 = df[family_factors[f2]].rank(axis=0, pct=True)

            cross_corrs = []
            for c1 in subset1.columns:
                for c2 in subset2.columns:
                    corr = subset1[c1].corr(subset2[c2], method="spearman")
                    if not np.isnan(corr):
                        cross_corrs.append(corr)

            if cross_corrs:
                results[(f1, f2)] = {
                    "mean_corr": np.mean(cross_corrs),
                    "n_pairs": len(cross_corrs),
                }
    return results


def main(year: str = "2025"):
    print(f"\n{'='*60}")
    print(f"分析 {year} 年因子家族相关性")
    print(f"{'='*60}")

    df = load_factor_data(year=year)
    if df is None:
        return

    print(f"\n=== 组内相关性分析 (Within-Family Correlation) ===")
    print("-" * 60)
    within_results = compute_within_family_corr(df, FAMILY_MAP)

    for family, stats in sorted(within_results.items(), key=lambda x: -x[1]["mean_corr"] if not np.isnan(x[1]["mean_corr"]) else 0):
        max_corr = stats.get("max_corr", np.nan)
        print(f"{family:12s}: mean={stats['mean_corr']:.3f}, max={max_corr:.3f}, "
              f"factors={stats['n_factors']}, pairs={stats['n_pairs']}")

    print(f"\n=== 组间相关性分析 (Between-Family Correlation) ===")
    print("-" * 60)
    between_results = compute_between_family_corr(df, FAMILY_MAP)

    for (f1, f2), stats in sorted(between_results.items(), key=lambda x: -x[1]["mean_corr"]):
        print(f"{f1:12s} <-> {f2:12s}: mean={stats['mean_corr']:.3f}, pairs={stats['n_pairs']}")

    all_within = [v["mean_corr"] for v in within_results.values() if not np.isnan(v["mean_corr"])]
    all_between = [v["mean_corr"] for v in between_results.values()]

    print(f"\n=== 汇总统计 ===")
    print(f"组内平均相关性: {np.mean(all_within):.3f} (std: {np.std(all_within):.3f})")
    print(f"组间平均相关性: {np.mean(all_between):.3f} (std: {np.std(all_between):.3f})")
    print(f"组内/组间比值: {np.mean(all_within)/np.mean(all_between):.2f}x")


if __name__ == "__main__":
    import sys
    year = sys.argv[1] if len(sys.argv) > 1 else "2025"
    main(year=year)
