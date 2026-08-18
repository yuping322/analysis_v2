"""S8: 多角度规律挖掘.

3 张副表：
  patterns_long.csv        long 方向的强组合
  patterns_short.csv       short 方向的强组合
  patterns_stable.csv      在 >=3 个不同切片上都 FDR 显著的"稳定因子"
  patterns_factor_heatmap.csv  因子 × 维度 的 IC IR 热力图
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    inp = ROOT / "scripts/cond_ic/output/cond_ic_v1_full.csv"
    out_dir = ROOT / "scripts/cond_ic/output"
    df = pd.read_csv(inp)
    df = df[df["slicer"] != "_GLOBAL_"].copy()
    df = df.dropna(subset=["ic_ir_in"])
    df["abs_ic_ir"] = df["ic_ir_in"].abs()
    df["direction"] = np.where(df["ic_mean_in"] > 0, "long", "short")

    # 1. 按 direction 分开排序
    df_long = df[df["direction"] == "long"].sort_values("abs_ic_ir", ascending=False)
    df_short = df[df["direction"] == "short"].sort_values("abs_ic_ir", ascending=False)

    # 排除 prod_ret_vol_combo（异常因子）
    excl = "prod_ret_vol_combo"
    df_long_ = df_long[df_long["factor"] != excl]
    df_short_ = df_short[df_short["factor"] != excl]

    print("\n== 全部 long 方向 top 30 (排除 prod_ret_vol_combo) ==")
    cols = [
        "factor",
        "slicer",
        "slice",
        "ic_mean_in",
        "ic_ir_in",
        "fdr_significant",
        "n_dates",
    ]
    print(df_long_.head(30)[cols].to_string(index=False))

    print("\n\n== 全部 short 方向 top 30 (排除 prod_ret_vol_combo) ==")
    print(df_short_.head(30)[cols].to_string(index=False))

    # 2. 每个因子在多个切片都 FDR 显著的稳定性
    sig = df[df["fdr_significant"] == True].copy()
    sig = sig[sig["factor"] != excl]
    grp_stats = (
        sig.groupby("factor")
        .agg(
            n_slices_significant=("slice", "count"),
            n_slicers_significant=("slicer", "nunique"),
            max_abs_ir=("abs_ic_ir", "max"),
            mean_abs_ir=("abs_ic_ir", "mean"),
            mean_lift_ir=("lift_ir", "mean"),
            directions=("direction", lambda s: pd.Series(s.unique()).tolist()),
            best_slices=("slice", lambda s: list(s.head(5))),
        )
        .reset_index()
    )
    grp_stats = grp_stats.sort_values(
        ["n_slicers_significant", "n_slices_significant", "max_abs_ir"],
        ascending=[False, False, False],
    )

    print("\n\n== 因子稳定性 top 20 (在多少个不同切片器/切片上 FDR 显著) ==")
    print(grp_stats.head(20).to_string(index=False))

    # 3. 因子 × 切片器 的 IC IR 热力图（取每个因子在每个切片器最强切片的 IC IR）
    heat = (
        df[df["fdr_significant"] == True]
        .sort_values("abs_ic_ir", ascending=False)
        .drop_duplicates(subset=["factor", "slicer"])
        .pivot(index="factor", columns="slicer", values="ic_ir_in")
    )

    # 仅保留至少在 2 个切片器上有显著 IC 的因子
    sig_counts = heat.notna().sum(axis=1)
    heat = heat.loc[sig_counts[sig_counts >= 2].index]
    heat = heat.reindex(heat.abs().sum(axis=1).sort_values(ascending=False).index)

    print("\n\n== 因子 × 切片器 IC IR 热力图 (>=2 切片器显著) ==")
    print(heat.round(2).to_string())

    # 4. 行业切片上最强的因子（看哪个行业下因子异常强 / 弱）
    ind = df[df["slicer"] == "industry_l1"].copy()
    ind_sig = ind[ind["fdr_significant"] == True]
    if not ind_sig.empty:
        # 每个行业列出 top 5 强组合
        print("\n\n== 每个行业 top 因子（按 abs_ir 排序，前 3 切片器 mean） ==")
        print(
            ind_sig.sort_values("abs_ic_ir", ascending=False)
            .drop_duplicates(subset=["slice"])
            .head(15)[
                ["slice", "factor", "ic_mean_in", "ic_ir_in", "direction", "n_dates"]
            ]
            .to_string(index=False)
        )

    # Save
    df_long_.head(50).to_csv(out_dir / "patterns_long_top50.csv", index=False)
    df_short_.head(50).to_csv(out_dir / "patterns_short_top50.csv", index=False)
    grp_stats.to_csv(out_dir / "patterns_stable.csv", index=False)
    heat.to_csv(out_dir / "patterns_factor_heatmap.csv")

    print(f"\n[OK] saved to {out_dir}/patterns_*.csv")


if __name__ == "__main__":
    main()
