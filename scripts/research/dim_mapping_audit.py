"""步骤1a: 审计当前维度映射质量.

对 389 因子逐一输出:
  factor_name → 当前维度 → 因子含义推测 → 与维度得分的横截面相关

输出: data_cache/temp/research/dim_mapping_audit_report.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.evaluation.statistics.scoring.dimension_mapping import (
    batch_map,
    get_all_dims,
)

FACTORS_DIR = ROOT / "data_cache/ml_data/factors_all"
OUT_DIR = ROOT / "data_cache/temp/research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 取一天的数据做横截面相关分析
TEST_DATE = "2024-01-02"


def load_factor(date_str: str) -> pd.DataFrame:
    year = date_str[:4]
    path = FACTORS_DIR / year / f"factors_{date_str.replace('-', '')}.parquet"
    df = pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def safe_zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu, std = s.mean(), s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / std).clip(-3, 3)


def audit_mapping():
    print(f"加载 {TEST_DATE} 因子数据...")
    df = load_factor(TEST_DATE)
    factor_names = [c for c in df.columns if c not in ("symbol", "date")]
    print(f"总因子数: {len(factor_names)}")

    # 当前维度映射
    mapping = batch_map(factor_names)
    dim_order = get_all_dims()
    dim_to_factors: dict[str, list[str]] = {d: [] for d in dim_order}
    for f, ds in mapping.items():
        for d in ds:
            dim_to_factors[d].append(f)

    print("\n当前映射分布:")
    for d in dim_order:
        print(f"  {d:<24} {len(dim_to_factors[d]):>4} 因子")

    # 计算维度得分 + 每个因子与维度得分的横截面相关
    df_indexed = df.set_index("symbol") if "symbol" in df.columns else df
    numeric_cols = [c for c in factor_names if c in df_indexed.columns]
    df_n = df_indexed[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # 计算每个维度的综合得分 (该维度所有因子的均值 z-score)
    dim_scores: dict[str, pd.Series] = {}
    for d in dim_order:
        cols = [c for c in dim_to_factors[d] if c in df_n.columns]
        if not cols:
            continue
        z = df_n[cols].apply(safe_zscore, axis=0)
        dim_scores[d] = z.mean(axis=1)

    # 对每个因子: 算其横截面 zscore 与所属维度的相关
    records = []
    for f in factor_names:
        if f not in df_n.columns:
            continue
        z_f = safe_zscore(df_n[f])
        dims = mapping.get(f, [])
        for d in dims:
            if d not in dim_scores:
                continue
            corr = z_f.corr(dim_scores[d])
            # 也手动做个 quick 二元判断
            records.append(
                {
                    "factor": f,
                    "dimension": d,
                    "correlation_with_dim": round(corr, 4)
                    if not pd.isna(corr)
                    else 0.0,
                    "n_dims_mapped": len(dims),
                    "is_plausible": "",
                }
            )

    audit_df = pd.DataFrame(records)
    audit_df = audit_df.sort_values(
        ["dimension", "correlation_with_dim"], ascending=[True, False]
    )

    # 总结
    print("\n--- 因子-维度相关分布 ---")
    for d in dim_order:
        sub = audit_df[audit_df["dimension"] == d]
        if sub.empty:
            continue
        r = sub["correlation_with_dim"]
        low = (r < 0.2).sum()
        print(f"  {d:<24} n={len(sub):>3}, 中位r={r.median():.3f}, 低相关(<0.2)={low}")

    audit_path = OUT_DIR / "dim_mapping_audit_report.csv"
    audit_df.to_csv(audit_path, index=False)
    print(f"\n保存审计报告: {audit_path}")

    # 打印低相关因子
    print("\n--- 低相关因子 (r<0.2) 详情 ---")
    low_corr = audit_df[audit_df["correlation_with_dim"] < 0.2]
    for _, row in low_corr.iterrows():
        print(
            f"  {row['factor']:<38} → {row['dimension']:<24} r={row['correlation_with_dim']:.3f}"
        )

    return audit_df


if __name__ == "__main__":
    audit_mapping()
