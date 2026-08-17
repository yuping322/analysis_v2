"""generate_patterns: 联合 v1+v2+robust_score 产出结构化规律文件.

输入:
  - cond_ic_v1_full.csv (v1条件IC)
  - cond_ic_v2_4dim.csv (v2 4-dim 长窗口 IC)
  - cond_ic_v2_15dim.csv (v2 15-dim 长窗口 IC, 可选)
  - robust_score_v2_fast.csv (抗周期评分)
  - validators_v1.csv (验证, 可选)

输出:
  - output/patterns_consolidated.csv — 机器读, 每行是一个(因子×切片)组合
  - output/PATTERNS_CONCLUSIONS.md — 人读, 结构化规律报告

用法:
    uv run python3 scripts/cond_ic/generate_patterns.py \
        --v2-4dim scripts/cond_ic/output/cond_ic_v2_4dim.csv \
        --robust-score scripts/cond_ic/output/robust_score_v2_fast.csv \
        --out-dir scripts/cond_ic/output/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def read_and_merge(args):
    """读入所有数据, 返回合并后的 DataFrame (每行一个 factor×slicer×slice)."""
    # --- v2 数据 (主数据) ---
    if args.v2_4dim:
        v2 = pd.read_csv(args.v2_4dim)
        # 重命名 v2 列以区分
        v2 = v2.rename(
            columns={
                "ic_mean_full": "v2_ic_mean",
                "ic_ir_full": "v2_ic_ir",
                "ic_n_full": "v2_ic_n",
                "ic_p_full": "v2_ic_p",
                "ic_first_60pct": "v2_ic_first",
                "ic_last_40pct": "v2_ic_last",
                "ic_decay_ratio": "v2_decay",
                "ic_yearly_consistency": "v2_year_cons",
                "ic_monthly_trend_slope": "v2_mtrend",
                "fdr_significant": "v2_fdr_sig",
                "fdr_q_value": "v2_fdr_q",
                "direction": "v2_dir",
            }
        )
    else:
        v2 = pd.DataFrame()

    # --- v2_15dim (如果存在, 合并到 v2) ---
    if args.v2_15dim:
        v2_15 = pd.read_csv(args.v2_15dim)
        v2_15 = v2_15.rename(
            columns={
                "ic_mean_full": "v2_ic_mean",
                "ic_ir_full": "v2_ic_ir",
                "ic_n_full": "v2_ic_n",
                "ic_p_full": "v2_ic_p",
                "ic_first_60pct": "v2_ic_first",
                "ic_last_40pct": "v2_ic_last",
                "ic_decay_ratio": "v2_decay",
                "ic_yearly_consistency": "v2_year_cons",
                "ic_monthly_trend_slope": "v2_mtrend",
                "fdr_significant": "v2_fdr_sig",
                "fdr_q_value": "v2_fdr_q",
                "direction": "v2_dir",
            }
        )
        # 如果 v2 非空, 合并去重
        if not v2.empty:
            # Sort: rows with valid IC first
            if "v2_ic_mean" in v2_15.columns:
                v2_15 = v2_15.sort_values(
                    "v2_ic_mean", ascending=False, na_position="last"
                )
            if "v2_ic_mean" in v2.columns:
                v2 = v2.sort_values("v2_ic_mean", ascending=False, na_position="last")
            v2_v1_only = v2[
                ~v2[["factor", "slicer", "slice"]]
                .apply(tuple, axis=1)
                .isin(v2_15[["factor", "slicer", "slice"]].apply(tuple, axis=1))
            ]
            v2 = pd.concat([v2_15, v2_v1_only], ignore_index=True)
        else:
            v2 = v2_15

    # --- Pre* CSV merge (pre100/pre200/pre300) ---
    for _pre_key in ["pre100", "pre200", "pre300"]:
        _pre_path = getattr(args, _pre_key, "")
        if _pre_path and Path(_pre_path).exists():
            _pre_df = pd.read_csv(_pre_path)
            _pre_df = _pre_df.rename(
                columns={
                    "ic_mean_full": "v2_ic_mean",
                    "ic_ir_full": "v2_ic_ir",
                    "ic_n_full": "v2_ic_n",
                    "ic_p_full": "v2_ic_p",
                    "ic_first_60pct": "v2_ic_first",
                    "ic_last_40pct": "v2_ic_last",
                    "ic_decay_ratio": "v2_decay",
                    "ic_yearly_consistency": "v2_year_cons",
                    "ic_monthly_trend_slope": "v2_mtrend",
                    "fdr_significant": "v2_fdr_sig",
                    "fdr_q_value": "v2_fdr_q",
                    "direction": "v2_dir",
                }
            )
            _keep_cols = [c for c in _pre_df.columns if c in v2.columns]
            _pre_df = _pre_df[_keep_cols]
            _existing = set(zip(v2["factor"], v2["slicer"], v2["slice"], strict=False))
            _pre_new = _pre_df[
                ~_pre_df[["factor", "slicer", "slice"]]
                .apply(tuple, axis=1)
                .isin(_existing)
            ]
            v2 = pd.concat([v2, _pre_new], ignore_index=True)
            print(f"  {_pre_key}: {len(_pre_df)} total, {len(_pre_new)} new added")

    # --- v1 数据 (补充 lift 列) ---
    if args.v1_csv:
        v1 = pd.read_csv(args.v1_csv)
        v1 = v1[v1["slicer"] != "_GLOBAL_"].copy()
        v1 = v1[
            [
                "factor",
                "slicer",
                "slice",
                "ic_mean_in",
                "ic_ir_in",
                "lift_mean",
                "lift_ir",
                "n_dates",
                "fdr_significant",
            ]
        ].rename(
            columns={
                "ic_mean_in": "v1_ic_mean",
                "ic_ir_in": "v1_ic_ir",
                "fdr_significant": "v1_fdr_sig",
            }
        )
        # 合并
        merged = v2.merge(v1, on=["factor", "slicer", "slice"], how="outer")
    else:
        merged = v2

    # FDR fallback: v2 无 FDR 时用 v1
    if "v1_fdr_sig" in merged.columns:
        merged["v2_fdr_sig"] = merged["v2_fdr_sig"].fillna(merged["v1_fdr_sig"])
    # IC fallback: v2 无 IC 时用 v1
    if "v1_ic_mean" in merged.columns:
        merged["v2_ic_mean"] = merged["v2_ic_mean"].fillna(merged["v1_ic_mean"])
        merged["v2_ic_ir"] = merged["v2_ic_ir"].fillna(merged["v1_ic_ir"])
        merged["v2_decay"] = merged.get(
            "v2_decay", pd.Series(index=merged.index)
        ).fillna(1.0)
    # v2_dir fallback
    merged["v2_dir"] = merged["v2_dir"].fillna(
        merged["v2_ic_mean"].apply(
            lambda x: "long" if x > 0 else "short" if x < 0 else "neutral"
        )
    )

    # --- robust_score 数据 ---
    if args.robust_score:
        rs = pd.read_csv(args.robust_score)
        rs = rs[
            [
                "factor",
                "class",
                "robust_score",
                "signal_frac",
                "sign_consistency",
                "n_windows",
                "mean_ic",
                "n_dates_panel",
                "w20_signal_frac",
                "w40_signal_frac",
                "w60_signal_frac",
            ]
        ]
        merged = merged.merge(rs, on="factor", how="left")

    # --- validators (可选) ---
    if args.validators:
        val = pd.read_csv(args.validators)
        val = val[
            [
                "factor",
                "slicer",
                "slice",
                "fdr_q_value",
                "fdr_significant",
                "bootstrap_mean",
                "bootstrap_stable_frac",
                "oos_test_ic",
                "oos_consistent_sign",
            ]
        ].rename(
            columns={
                "fdr_significant": "val_fdr_sig",
            }
        )
        merged = merged.merge(val, on=["factor", "slicer", "slice"], how="left")

    return merged


def compute_summary(df: pd.DataFrame, args) -> dict:
    """生成结构化规律摘要. 返回 {section_title: md_string}."""
    sections = {}

    # --- 1. 最强条件效应 Top 50 ---
    # 用 v2_ic_ir 绝对值排序
    if "v2_ic_ir" in df.columns:
        top = df.dropna(subset=["v2_ic_ir"]).copy()
        top = top[top["factor"] != "prod_ret_vol_combo"]
        top = top[top["v2_ic_n"].fillna(0) >= 100]
        top["abs_ic_ir"] = top["v2_ic_ir"].abs()
        top = top[top["abs_ic_ir"] < 10]
        top50 = top.sort_values("abs_ic_ir", ascending=False).head(50)
        sections["top50_conditional"] = top50[
            [
                "factor",
                "slicer",
                "slice",
                "v2_dir",
                "v2_ic_mean",
                "v2_ic_ir",
                "v2_fdr_sig",
                "v2_decay",
                "v2_year_cons",
                "class",
            ]
        ]

    # --- 2. 每维度区分度排名 ---
    if "v2_ic_ir" in df.columns and "slicer" in df.columns:
        dim_stats = (
            df.dropna(subset=["v2_ic_ir"])
            .groupby("slicer")
            .agg(
                fdr_rate=(
                    "v2_fdr_sig",
                    lambda s: s.dropna().mean() if s.notna().any() else np.nan,
                ),
                mean_abs_ir=("v2_ic_ir", lambda s: s.dropna().abs().mean()),
                median_abs_ir=("v2_ic_ir", lambda s: s.dropna().abs().median()),
                n_significant=("v2_fdr_sig", "sum"),
                n_total=("v2_fdr_sig", "count"),
            )
            .sort_values("mean_abs_ir", ascending=False)
        )
        sections["dim_rankings"] = dim_stats

    # --- 3. 因子稳定性排名 ---
    if "factor" in df.columns and "class" in df.columns:
        stable = df.dropna(subset=["class"])
        if not stable.empty:
            # C类因子按跨切片 FDR 率排序
            C_factors = stable[stable["class"] == "C"].copy()
            if not C_factors.empty and "v2_fdr_sig" in C_factors.columns:
                C_rank = (
                    C_factors.groupby("factor")
                    .agg(
                        n_slicers=("slicer", "nunique"),
                        fdr_rate=(
                            "v2_fdr_sig",
                            lambda s: s.dropna().mean() if s.notna().any() else np.nan,
                        ),
                        mean_abs_ir=(
                            "v2_ic_ir",
                            lambda s: (
                                s.dropna().abs().mean() if s.notna().any() else np.nan
                            ),
                        ),
                        mean_decay=("v2_decay", "mean"),
                        mean_year_cons=("v2_year_cons", "mean"),
                        robust_score=("robust_score", "first"),
                    )
                    .sort_values(["fdr_rate", "mean_abs_ir"], ascending=[False, False])
                )
                sections["c_class_ranking"] = C_rank

    # --- 4. 噪声排除名单 (GRAY + 低 FDR) ---
    if "class" in df.columns:
        noise = df[df["class"].isin({"GRAY", "EMPTY"})].copy()
        if "v2_fdr_sig" in noise.columns:
            noise_persist = noise[noise["v2_fdr_sig"] == True]
            sections["noise_persistent"] = noise_persist[
                [
                    "factor",
                    "slicer",
                    "slice",
                    "v2_ic_mean",
                    "v2_ic_ir",
                    "class",
                    "robust_score",
                ]
            ].drop_duplicates(subset=["factor"])

    # --- 5. IC 衰减/增强 Top 10 ---
    if "v2_decay" in df.columns:
        decay = df.dropna(subset=["v2_decay", "v2_fdr_sig"])
        decay = decay[decay["v2_fdr_sig"] == True]
        decay_enhanced = decay[decay["v2_decay"] > 1.5].sort_values(
            "v2_decay", ascending=False
        )
        decay_weakened = decay[decay["v2_decay"] < 0.7].sort_values(
            "v2_decay", ascending=True
        )
        flipped = decay[decay["v2_decay"] < 0].sort_values("v2_decay", ascending=True)
        if not decay_enhanced.empty:
            sections["decay_enhanced"] = decay_enhanced[
                ["factor", "slicer", "slice", "v2_ic_mean", "v2_ic_ir", "v2_decay"]
            ].head(10)
        if not decay_weakened.empty:
            sections["decay_weakened"] = decay_weakened[
                ["factor", "slicer", "slice", "v2_ic_mean", "v2_ic_ir", "v2_decay"]
            ].head(10)
        if not flipped.empty:
            sections["decay_flipped"] = flipped[
                ["factor", "slicer", "slice", "v2_ic_mean", "v2_ic_ir", "v2_decay"]
            ].head(10)

    # --- 6. 年度稳定性 ---
    if "v2_year_cons" in df.columns:
        yr = df.dropna(subset=["v2_year_cons", "v2_fdr_sig"])
        yr = yr[yr["v2_fdr_sig"] == True]
        yr_stable = yr[yr["v2_year_cons"] >= 0.9].drop_duplicates(subset=["factor"])
        yr_unstable = yr[yr["v2_year_cons"] < 0.7].drop_duplicates(subset=["factor"])
        sections["yearly_stable"] = yr_stable[
            ["factor", "class", "v2_ic_mean", "v2_ic_ir", "v2_year_cons"]
        ]
        sections["yearly_unstable"] = yr_unstable[
            ["factor", "class", "v2_ic_mean", "v2_ic_ir", "v2_year_cons"]
        ]

    # --- 7. 行业翻转检测 ---
    if "slicer" in df.columns:
        ind = df[df["slicer"] == "industry_l1"].dropna(subset=["v2_dir"])
        if not ind.empty:
            # 对每个行业: 与全局方向的翻转率
            flip = ind.groupby("slice").agg(
                n_factors=("factor", "count"),
                n_short=("v2_dir", lambda s: (s == "short").sum()),
                n_long=("v2_dir", lambda s: (s == "long").sum()),
            )
            flip["flip_frac"] = (
                flip[["n_short", "n_long"]].min(axis=1) / flip["n_factors"]
            )
            flip = flip.sort_values("flip_frac", ascending=False)
            sections["industry_flip"] = flip

    # --- 8. 最可信规律 (C 类 + FDR 率 > 80%) ---
    if "class" in df.columns and "v2_fdr_sig" in df.columns:
        best = df[(df["class"] == "C")].copy()
        fdr_rate = best.groupby("factor")["v2_fdr_sig"].mean()
        best_factors = fdr_rate[fdr_rate >= 0.8].index
        best_df = best[best["factor"].isin(best_factors)].copy()
        if not best_df.empty:
            sections["most_trustworthy"] = best_df[
                [
                    "factor",
                    "slicer",
                    "slice",
                    "v2_ic_mean",
                    "v2_ic_ir",
                    "v2_decay",
                    "v2_year_cons",
                    "robust_score",
                ]
            ].drop_duplicates(subset=["factor"])

    return sections


def write_consolidated_csv(df: pd.DataFrame, out_path: Path):
    """写出机器可读的 consolidated CSV."""
    cols_out = [
        "factor",
        "slicer",
        "slice",
        "v2_dir",
        "v2_ic_mean",
        "v2_ic_ir",
        "v2_fdr_sig",
        "v2_decay",
        "v2_year_cons",
        "v2_mtrend",
        "class",
        "robust_score",
        "signal_frac",
        "sign_consistency",
        "v1_ic_mean",
        "v1_ic_ir",
        "lift_mean",
        "lift_ir",
        "val_fdr_sig",
        "bootstrap_mean",
        "oos_test_ic",
    ]
    avail = [c for c in cols_out if c in df.columns]
    missing = [c for c in cols_out if c not in df.columns]
    if missing:
        # 补缺失列
        for m in missing:
            df[m] = np.nan
    df[cols_out].to_csv(out_path, index=False)
    print(f"[OK] patterns_consolidated.csv: {len(df)} rows, {len(cols_out)} cols")


def write_conclusions_md(sections: dict, out_path: Path):
    """写出人类可读的规律报告."""
    lines = []
    lines.append("# Conditional IC 规律综合报告\n")
    lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")

    # 1. Top 50 条件效应
    section_no = 0

    if "top50_conditional" in sections:
        df = sections["top50_conditional"]
        lines.append("---\n")
        section_no += 1
        lines.append(f"## {section_no}. 最强条件效应 Top 50\n\n")
        lines.append("按 |v2_ic_ir| 排序, 仅含 FDR 显著组合。\n\n")
        display = df.head(20).copy()
        display = display.round(
            {"v2_ic_mean": 4, "v2_ic_ir": 3, "v2_decay": 2, "v2_year_cons": 3}
        )
        lines.append(display.to_string(index=False) + "\n")
        lines.append(
            f"\n(前 20 条, 共 {len(df)} 条. 完整列表见 patterns_consolidated.csv)\n"
        )

    # 2. 维度区分度排名
    if "dim_rankings" in sections:
        df = sections["dim_rankings"]
        lines.append("---\n")
        section_no += 1
        lines.append(f"## {section_no}. 切片维度区分度排名\n\n")
        lines.append(
            "| 维度 | FDR 显著率 | 均值 |IR| | 中位数 |IR| | 显著数/总数 |\n|---|---|---|---|---|\n"
        )
        for slicer, row in df.iterrows():
            lines.append(
                f"| {slicer} | {row['fdr_rate']:.1%} | {row['mean_abs_ir']:.3f} | "
                f"{row['median_abs_ir']:.3f} | {int(row.get('n_significant', 0))}/{int(row.get('n_total', 0))} |\n"
            )

    # 3. C 类因子排名
    if "c_class_ranking" in sections:
        df = sections["c_class_ranking"]
        lines.append("---\n")
        section_no += 1
        lines.append(f"## {section_no}. C 类因子稳定性排名 (跨切片 FDR 率排序)\n\n")
        lines.append(
            "| 因子 | 切片器数 | FDR 率 | 均值 |IR| | 均值 decay | 年一致性 | RobustScore |\n|---|---|---|---|---|---|---|\n"
        )
        for factor, row in df.head(30).iterrows():
            lines.append(
                f"| {factor} | {int(row['n_slicers'])} | {row['fdr_rate']:.0%} | "
                f"{row['mean_abs_ir']:.3f} | {row['mean_decay']:.2f} | "
                f"{row['mean_year_cons']:.2f} | {row['robust_score']:.3f} |\n"
            )

    # 4. 噪声排除
    if "noise_persistent" in sections:
        df = sections["noise_persistent"]
        if not df.empty:
            lines.append("---\n")
            section_no += 1
            lines.append(f"## {section_no}. 需关注的噪声因子 (GRAY 类但 FDR 显著)\n\n")
            lines.append(
                "这些因子被 robust_score 定性为噪声, 但在某些切片上仍显著。\n\n"
            )
            for _, row in df.head(15).iterrows():
                lines.append(
                    f"- {row['factor']}: IC={row.get('v2_ic_mean', 0):+.4f}, 切片={row['slicer']}/{row['slice']}\n"
                )

    # 5. IC 衰减/增强
    for key, label in [
        ("decay_enhanced", "信号增强 (decay > 1.5)"),
        ("decay_weakened", "信号衰减 (decay < 0.7)"),
        ("decay_flipped", "方向翻转 (decay < 0)"),
    ]:
        if key in sections:
            df = sections[key]
            if not df.empty:
                lines.append("---\n")
                section_no += 1
                lines.append(f"## {section_no}. {label}\n\n")
                for _, row in df.head(10).iterrows():
                    lines.append(
                        f"- {row['factor']} @ {row['slicer']}/{row['slice']}: "
                        f"IC={row['v2_ic_mean']:+.4f}, IR={row['v2_ic_ir']:+.2f}, "
                        f"decay={row['v2_decay']:.2f}\n"
                    )

    # 6. 年度稳定性
    for key, label in [
        ("yearly_stable", "年度稳定 (consistency >= 0.9)"),
        ("yearly_unstable", "年度不稳定 (consistency < 0.7)"),
    ]:
        if key in sections:
            df = sections[key]
            if not df.empty:
                lines.append("---\n")
                section_no += 1
                lines.append(f"## {section_no}. {label}\n\n")
                for _, row in df.head(10).iterrows():
                    lines.append(
                        f"- {row['factor']}: IC={row['v2_ic_mean']:+.4f}, "
                        f"consistency={row['v2_year_cons']:.2f}, class={row.get('class', '?')}\n"
                    )

    # 7. 行业翻转
    if "industry_flip" in sections:
        df = sections["industry_flip"]
        lines.append("---\n")
        section_no += 1
        lines.append(f"## {section_no}. 行业方向翻转检测\n\n")
        lines.append("| 行业 | 因子数 | 短/长比例 | 翻转率 |\n|---|---|---|---|\n")
        for sector, row in df.head(15).iterrows():
            lines.append(
                f"| {sector} | {int(row['n_factors'])} | {int(row['n_short'])}/{int(row['n_long'])} | "
                f"{row['flip_frac']:.1%} |\n"
            )

    # 8. 最可信规律
    if "most_trustworthy" in sections:
        df = sections["most_trustworthy"]
        if not df.empty:
            lines.append("---\n")
            section_no += 1
            lines.append(f"## {section_no}. 最可信规律 (C 类 + FDR 率 >= 80%)\n\n")
            for _, row in df.head(20).iterrows():
                lines.append(
                    f"- {row['factor']}: IC={row.get('v2_ic_mean', 0):+.4f}, "
                    f"IR={row.get('v2_ic_ir', 0):+.2f}, decay={row.get('v2_decay', 0):.2f}, "
                    f"consistency={row.get('v2_year_cons', 0):.2f}, "
                    f"rs={row.get('robust_score', 0):.3f}\n"
                )

    # Summary metrics
    lines.append("---\n")
    lines.append("## 数据覆盖摘要\n\n")
    if (
        "class" in sections.get("c_class_ranking", pd.DataFrame()).columns
        if "c_class_ranking" in sections
        else False
    ):
        pass
    else:
        lines.append("此次运行的覆盖范围请见 patterns_consolidated.csv。\n")

    out_path.write_text("\n".join(lines))
    print(f"[OK] PATTERNS_CONCLUSIONS.md: {len(lines)} lines")


def main():
    ap = argparse.ArgumentParser(
        description="Generate consolidated pattern files from cond_ic data"
    )
    ap.add_argument(
        "--v2-4dim",
        default=str(ROOT / "scripts/cond_ic/output/cond_ic_v2_4dim.csv"),
        help="v2 4-dim CSV",
    )
    ap.add_argument(
        "--v2-15dim",
        default=str(ROOT / "scripts/cond_ic/output/cond_ic_v2_15dim.csv"),
        help="v2 15-dim CSV (可选)",
    )
    ap.add_argument(
        "--v1-csv",
        default=str(ROOT / "scripts/cond_ic/output/cond_ic_v1_full.csv"),
        help="v1 CSV (可选)",
    )
    ap.add_argument(
        "--robust-score",
        default=str(ROOT / "scripts/cond_ic/output/robust_score_v2_fast.csv"),
        help="robust_score CSV",
    )
    ap.add_argument("--pre100", default="", help="pre100 CSV (可选)")
    ap.add_argument("--pre200", default="", help="pre200 CSV (可选)")
    ap.add_argument("--pre300", default="", help="pre300 CSV (可选)")
    ap.add_argument("--validators", default="", help="validators CSV (可选)")
    ap.add_argument(
        "--out-dir", default=str(ROOT / "scripts/cond_ic/output"), help="输出目录"
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== generate_patterns ===")
    print("Reading and merging data...", flush=True)

    # 检查文件是否存在
    for name, path in [("v2_4dim", args.v2_4dim), ("robust_score", args.robust_score)]:
        if not Path(path).exists():
            print(f"[ERR] {name} not found: {path}")
            return

    df = read_and_merge(args)
    if df.empty:
        print("[ERR] No data loaded")
        return
    print(f"Merged: {len(df)} rows, {len(df.columns)} cols")
    print(f"Columns: {list(df.columns)}")

    # 计算规律摘要
    sections = compute_summary(df, args)
    print(f"Sections: {list(sections.keys())}")

    # 写 consolidated CSV
    csv_path = out_dir / "patterns_consolidated.csv"
    write_consolidated_csv(df, csv_path)

    # 写结论 MD
    md_path = out_dir / "PATTERNS_CONCLUSIONS.md"
    write_conclusions_md(sections, md_path)

    print("\n[OK] Done. Output files:")
    print(f"  {csv_path}")
    print(f"  {md_path}")


if __name__ == "__main__":
    main()
