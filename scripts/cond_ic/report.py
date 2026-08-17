"""S6: 综合报告生成器.

输入：robust_score_v1.csv + cond_ic_v1.csv（或 _full）+ validators_v1.csv（可选）
输出：reports/comprehensive_v1.md - 综合 A/B/C/D 分类报告

A = 全局弱信号 (mean_ic ≥ 0.02, frac ≥ 0.5, 未分类到 C)
B = 条件特异信号 (在某个切片上 FDR 显著 + bootstrap 稳定 + lift_ir>0.2)
C = 抗周期 (RobustScore >= 0.5 且 frac >= 0.85)
D = 周期失效 (max_abs_ic > 0.10 但 half frac < 0.02)
E = 余项 (GRAY)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def classify_factor(
    row_robust: pd.Series, cond_rows: pd.DataFrame | None = None
) -> str:
    """根据 robust_score + cond_ic 把因子分到 A/B/C/D/E 类。

    优先级：C > D > B > A > E
    """
    if pd.isna(row_robust.get("robust_score")):
        return "E"
    if row_robust["class"] == "C":
        return "C"
    if row_robust["class"] == "D":
        return "D"
    # 检查 cond_ic：是否在某个切片 FDR 显著 + lift_ir > 0.2
    if cond_rows is not None and not cond_rows.empty:
        sub = cond_rows[cond_rows["factor"] == row_robust["factor"]]
        sub = (
            sub[sub["fdr_significant"] == True]
            if "fdr_significant" in sub.columns
            else sub
        )
        sub = sub.dropna(subset=["lift_ir"]) if "lift_ir" in sub.columns else sub
        if len(sub) > 0:
            # 至少一个切片 lift_ir 绝对值 > 0.2
            if (sub["lift_ir"].abs() > 0.2).any():
                return "B"
    if row_robust["class"] == "A":
        return "A"
    return "E"


def make_report(
    robust_path: Path,
    cond_path: Path | None = None,
    validators_path: Path | None = None,
    out_path: Path | None = None,
) -> str:
    robust_df = pd.read_csv(robust_path)
    cond_df = pd.read_csv(cond_path) if cond_path and cond_path.exists() else None
    val_df = (
        pd.read_csv(validators_path)
        if validators_path and validators_path.exists()
        else None
    )

    if cond_df is not None:
        cond_df = cond_df[cond_df["slicer"] != "_GLOBAL_"].copy()

    # 对每个因子分类
    rows = []
    for _, r in robust_df.iterrows():
        cls = classify_factor(r, cond_df)
        rows.append(
            {
                "factor": r["factor"],
                "robust_class": r.get("class", "GRAY"),
                "final_class": cls,
                "robust_score": r.get("robust_score", np.nan),
                "compute_signal_frac": r.get("signal_frac", np.nan),
                "global_ic_mean": r.get("mean_ic", np.nan),
                "global_ic_std": r.get("std_ic", np.nan),
                "n_windows": r.get("n_windows", np.nan),
                "w20_ic": r.get("w20_mean_ic", np.nan),
                "w40_ic": r.get("w40_mean_ic", np.nan),
            }
        )
    cls_df = pd.DataFrame(rows)

    # 附加 cond_ic top：每个因子在最多 N 个切片上最强的 lift_ir
    if cond_df is not None and not cond_df.empty:
        top_conds = (
            cond_df.dropna(subset=["lift_ir"])
            .sort_values("lift_ir", key=lambda s: s.abs(), ascending=False)
            .groupby("factor")
            .head(3)[
                [
                    "factor",
                    "slicer",
                    "slice",
                    "ic_mean_in",
                    "ic_ir_in",
                    "lift_ir",
                    "fdr_significant",
                ]
            ]
            .copy()
        )
        top_conds["best_slice_desc"] = (
            top_conds["slicer"]
            + "/"
            + top_conds["slice"].astype(str)
            + "  IC="
            + top_conds["ic_mean_in"].round(3).astype(str)
            + "  lift_ir="
            + top_conds["lift_ir"].round(2).astype(str)
            + "  FDR="
            + top_conds["fdr_significant"].astype(str)
        )
        best_per_factor = (
            top_conds.groupby("factor")["best_slice_desc"]
            .apply(lambda s: " | ".join(s))
            .reset_index()
        )
        cls_df = cls_df.merge(best_per_factor, on="factor", how="left")

    # 附加 validator (如果有)
    if val_df is not None and not val_df.empty:
        agg = (
            val_df.groupby("factor")
            .agg(
                top_bootstrap_mean=(
                    "bootstrap_mean",
                    lambda s: s.dropna().abs().max() if s.notna().any() else np.nan,
                ),
                top_oos_test_ic=(
                    "oos_test_ic",
                    lambda s: s.dropna().abs().max() if s.notna().any() else np.nan,
                ),
                n_fdr_significant=("fdr_significant", "sum"),
            )
            .reset_index()
        )
        cls_df = cls_df.merge(agg, on="factor", how="left")

    cls_df = cls_df.sort_values(
        ["final_class", "robust_score"], ascending=[True, False]
    )

    # 生成 Markdown 报告
    md = []
    md.append("# Comprehensive Factor Analysis Report v1\n")
    md.append(f"\nGenerated for {len(cls_df)} factors.\n")

    # Class distribution
    md.append("\n## Class Distribution\n")
    md.append("\n| Class | Count | Description |\n|---|---|---|\n")
    desc_map = {
        "A": "全局弱信号（mean_ic≥0.02，但不抗周期）",
        "B": "条件特异信号（在某切片上 FDR 显著 + lift_ir>0.2）",
        "C": "抗周期（RobustScore≥0.5 且 signal_frac≥0.85）",
        "D": "周期失效（max_abs_ic>0.10 但半数窗口 IC<0.02）",
        "E": "余项 / GRAY",
    }
    for cls in ["A", "B", "C", "D", "E"]:
        n = int((cls_df["final_class"] == cls).sum())
        md.append(f"| {cls} | {n} | {desc_map[cls]} |\n")

    # 每个 class 的 top 表
    for cls in ["C", "B", "A", "D", "E"]:
        sub = cls_df[cls_df["final_class"] == cls]
        if sub.empty:
            continue
        md.append(f"\n## Class {cls} ({len(sub)} factors)\n")
        md.append(
            "\n| Factor | R-score | Sig Frac | Mean IC | Best Slice | BS Mean | OOS IC | FDR#\n"
        )
        md.append("|---|---|---|---|---|---|---|---|\n")
        for _, r in sub.head(20).iterrows():
            best_slice = r.get("best_slice_desc", "") or "-"
            bs = (
                f"{r.get('top_bootstrap_mean', np.nan):.3f}"
                if not pd.isna(r.get("top_bootstrap_mean", np.nan))
                else "-"
            )
            oos = (
                f"{r.get('top_oos_test_ic', np.nan):.3f}"
                if not pd.isna(r.get("top_oos_test_ic", np.nan))
                else "-"
            )
            fdr_n = (
                str(int(r.get("n_fdr_significant", 0)))
                if not pd.isna(r.get("n_fdr_significant", 0))
                else "-"
            )
            r_score = (
                f"{r['robust_score']:.3f}" if not pd.isna(r["robust_score"]) else "-"
            )
            frac = (
                f"{r['compute_signal_frac']:.2f}"
                if not pd.isna(r["compute_signal_frac"])
                else "-"
            )
            ic_m = (
                f"{r['global_ic_mean']:+.4f}"
                if not pd.isna(r["global_ic_mean"])
                else "-"
            )
            md.append(
                f"| {r['factor']} | {r_score} | {frac} | {ic_m} | {best_slice} | {bs} | {oos} | {fdr_n} |\n"
            )

    # 策略簇聚类提示
    md.append("\n## Strategy Cluster Hints\n")
    md.append(
        "\n取每个 class 的 top 5 因子，按 IC 符号和切片模式形成初始策略簇（人工分析）：\n"
    )
    for cls in ["C", "B"]:
        sub = cls_df[cls_df["final_class"] == cls].head(5)
        if sub.empty:
            continue
        md.append(f"\n### Class {cls} top 5\n")
        for _, r in sub.iterrows():
            md.append(
                f"- **{r['factor']}**: IC={r.get('global_ic_mean', np.nan):+.4f}; 切片特征：{r.get('best_slice_desc', '-')}\n"
            )

    report_text = "".join(md)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text)
        print(f"[OK] saved {out_path}")

    return report_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust", default="scripts/cond_ic/output/robust_score_v1.csv")
    ap.add_argument("--cond", default="scripts/cond_ic/output/cond_ic_v1_full.csv")
    ap.add_argument("--validators", default="scripts/cond_ic/output/validators_v1.csv")
    ap.add_argument("--out", default="scripts/cond_ic/output/comprehensive_v1.md")
    args = ap.parse_args()

    robust_path = ROOT / args.robust
    cond_path = ROOT / args.cond if args.cond else None
    val_path = ROOT / args.validators if args.validators else None
    out_path = ROOT / args.out
    make_report(
        robust_path=robust_path,
        cond_path=cond_path,
        validators_path=val_path,
        out_path=out_path,
    )


if __name__ == "__main__":
    main()
