"""分析因子家族组内和组间相关性 - 高效版"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import glob
from collections import Counter


def load_factor_data(year: str = "2025", max_days: int = 20, max_factors: int = 200):
    """加载因子数据 - 高效版本"""
    factor_dir = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors"
    parquet_files = sorted(glob.glob(f"{factor_dir}/{year}/*/factors.parquet"))
    parquet_files = parquet_files[:max_days]
    print(f"Loading {len(parquet_files)} parquet files for {year}...")

    # Get columns from first file
    files = glob.glob(f"{factor_dir}/{year}/*/factors.parquet")
    schema = pq.read_schema(files[0])
    all_cols = [c for c in schema.names if c not in ('date', 'symbol')]

    # Limit columns for speed
    if len(all_cols) > max_factors:
        all_cols = all_cols[:max_factors]
        print(f"Limited to {max_factors} factors for speed")

    # Simple family classification (avoid heavy build_auto_family_map)
    def classify(col):
        col_lower = col.lower()
        if any(x in col_lower for x in ['ma_', 'ema_', 'macd', 'boll', 'kdj', 'rsi_', 'cci_', 'atr', 'vol_ma', 'amount_ma']):
            return 'technical'
        if any(x in col_lower for x in ['vol_', 'vema', 'vroc', 'vstd', 'davol', 'money_flow', 'tvma', 'tvstd', 'vosc']):
            return 'emotion'
        if any(x in col_lower for x in ['bias', 'roc_', 'momentum', 'cci', 'price_', 'rank_', 'trix', 'mass']):
            return 'momentum'
        if any(x in col_lower for x in ['pe_', 'pb_', 'ps_', 'pcf_', 'market_cap', 'circulating']):
            return 'quality'
        if any(x in col_lower for x in ['volatility', 'atr', 'variance', 'vstd', 'downside']):
            return 'risk'
        if any(x in col_lower for x in ['growth', 'turnover']):
            return 'style'
        return 'other'

    family_map = {}
    for col in all_cols:
        fam = classify(col)
        if fam not in family_map:
            family_map[fam] = []
        family_map[fam].append(col)

    # Count per family
    family_counts = {f: len(c) for f, c in family_map.items()}
    for f, c in sorted(family_counts.items(), key=lambda x: -x[1]):
        print(f"  {f}: {c} factors")

    # Filter families with at least 2 factors
    valid_families = {k: v for k, v in family_map.items() if len(v) >= 2}
    print(f"\nValid families (>=2 factors): {len(valid_families)}")

    all_factors = set()
    for factors in valid_families.values():
        all_factors.update(factors)

    # Read data
    dfs = []
    for fp in parquet_files:
        try:
            df = pd.read_parquet(fp)
            # Filter to existing columns
            cols_to_read = ["date", "symbol"] + list(all_factors)
            existing_cols = [c for c in cols_to_read if c in df.columns]
            df = df[existing_cols]
            dfs.append(df)
        except Exception as e:
            print(f"  Error loading {fp}: {e}")
            continue

    if not dfs:
        print("No data loaded!")
        return None, {}

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined shape: {combined.shape}")
    return combined, valid_families


def compute_within_family_corr(df, family_map):
    """计算组内相关性"""
    results = {}
    for family, factors in family_map.items():
        existing = [f for f in factors if f in df.columns]
        if len(existing) < 2:
            continue

        subset = df[existing].rank(axis=0, pct=True)
        corr_matrix = subset.corr(method="spearman")
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        values = corr_matrix.values[mask]

        results[family] = {
            "mean_corr": np.nanmean(values),
            "max_corr": np.nanmax(values),
            "n_factors": len(existing),
        }
    return results


def compute_between_family_corr(df, family_map):
    """计算组间相关性"""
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
                results[(f1, f2)] = {"mean_corr": np.mean(cross_corrs)}
    return results


def main(year: str = "2025"):
    print(f"\n{'='*60}")
    print(f"分析 {year} 年因子家族相关性")
    print(f"{'='*60}")

    df, family_map = load_factor_data(year=year, max_days=20, max_factors=300)
    if df is None:
        return

    print(f"\n=== 组内相关性分析 (Within-Family) ===")
    within_results = compute_within_family_corr(df, family_map)
    for family, stats in sorted(within_results.items(), key=lambda x: -x[1]["mean_corr"]):
        print(f"{family:12s}: mean={stats['mean_corr']:.3f}, max={stats['max_corr']:.3f}, "
              f"factors={stats['n_factors']}")

    print(f"\n=== 组间相关性分析 (Between-Family) ===")
    between_results = compute_between_family_corr(df, family_map)
    for (f1, f2), stats in sorted(between_results.items(), key=lambda x: -x[1]["mean_corr"]):
        print(f"{f1:12s} <-> {f2:12s}: mean={stats['mean_corr']:.3f}")

    all_within = [v["mean_corr"] for v in within_results.values()]
    all_between = [v["mean_corr"] for v in between_results.values()]

    print(f"\n=== 汇总统计 ===")
    print(f"组内平均相关性: {np.mean(all_within):.3f} (std: {np.std(all_within):.3f})")
    print(f"组间平均相关性: {np.mean(all_between):.3f} (std: {np.std(all_between):.3f})")
    if np.mean(all_between) > 0:
        print(f"组内/组间比值: {np.mean(all_within)/np.mean(all_between):.2f}x")


if __name__ == "__main__":
    import sys
    year = sys.argv[1] if len(sys.argv) > 1 else "2025"
    main(year=year)