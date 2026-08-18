"""Verify correctness of half-year factor evaluation results."""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

root = "data_cache/temp/evaluation/evaluation_full-scan_20260722_141730_8be90e"
df = pd.read_csv(f"{root}/results_p1.csv")
gate = pd.read_csv(f"{root}/gate_results.csv")

print("=== 1) IR = IC_mean / IC_std * sqrt(n_dates) ===")
calc_ir = df["ic_mean"] / df["ic_std"] * np.sqrt(df["n_dates"])
ir_delta = (calc_ir - df["ic_ir"]).abs()
print(f"max delta={ir_delta.max():.6f}, median={ir_delta.median():.6f}")
print(f"完全匹配 (delta<0.001): {(ir_delta < 0.001).sum()}/{len(df)}")

calc_t = df["ic_mean"] / (df["ic_std"] / np.sqrt(df["n_dates"]))
t_delta = (calc_t - df["spread_t_stat"]).abs()
print("\n=== 2) spread_t_stat vs t = mean/(std/sqrt(n)) ===")
print(f"max delta={t_delta.max():.4f}, median={t_delta.median():.4f}")

print("\n=== 3) 覆盖率 ===")
cov_ratio = df["n_stocks"] / 5628
print(
    f"min: {cov_ratio.min():.4f}, max: {cov_ratio.max():.4f}, median: {cov_ratio.median():.4f}"
)

print("\n=== 4) gate pass/fail ===")
print(f"pass: {gate['gate_pass'].sum()}/{len(gate)}")
print("fail factors:")
for _, r in gate[gate["gate_pass"] == False].iterrows():
    print(
        f"  {r['factor']}: IC={r['ic_mean']:.4f}, IR={r['ic_ir']:.4f}, cov={r['coverage']:.4f}"
    )

print("\n=== 5) coverage 异常点 (n_stocks < 1000) ===")
low = (
    df[df["n_stocks"] < 1000]
    .sort_values("ic_ir", key=lambda x: x.abs(), ascending=False)
    .head(8)
)
print(low[["factor", "ic_ir", "n_dates", "n_stocks"]].to_string())

print("\n=== 6) n_dates vs |IC IR| 分布 ===")
df["n_dates_bin"] = pd.cut(
    df["n_dates"], bins=[0, 50, 80, 100, 150], labels=["<50", "50-80", "80-100", "100+"]
)
print(
    df.groupby("n_dates_bin", observed=False)
    .agg(
        n=("factor", "count"),
        median_abs_ir=("ic_ir", lambda x: x.abs().median()),
    )
    .to_string()
)

print("\n=== 7) IR & score 排序一致性 ===")
top30_ir = set(
    df.sort_values("ic_ir", key=lambda x: x.abs(), ascending=False).head(30)["factor"]
)
top30_score = set(df.sort_values("score", ascending=False).head(30)["factor"])
print(f"top 30 by |IR| ∩ top 30 by score: {len(top30_ir & top30_score)}/30")
