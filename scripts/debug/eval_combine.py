"""全量因子评估 — 合并 10 组结果，生成综合报告"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

OUT_DIR = Path("/tmp/eval_results")
REPORT_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "factor_eval"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    all_dfs = []
    for i in range(10):
        path = OUT_DIR / f"eval_group_{i}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["group"] = i
            all_dfs.append(df)
            print(f"Group {i}: {len(df)} factors")

    if not all_dfs:
        print("No results found!")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal: {len(combined)} factors evaluated")

    # Deduplicate (keep first occurrence)
    combined = combined.drop_duplicates(subset=["factor"], keep="first")

    if "total_score" in combined.columns:
        combined = combined.sort_values("total_score", ascending=False).reset_index(
            drop=True
        )

    # Save full results
    combined.to_csv(REPORT_DIR / "all_factors_evaluation_full.csv", index=False)
    print(f"Saved full results: {REPORT_DIR / 'all_factors_evaluation_full.csv'}")

    # Summary statistics
    print(f"\n=== Summary ===")
    print(f"Total unique factors: {len(combined)}")

    if "total_score" in combined.columns:
        print(f"\nTop 20 by score:")
        cols = [
            "factor",
            "total_score",
            "grade",
            "ic_mean",
            "ic_ir",
            "ann_spread",
            "monotonicity",
            "turnover",
            "ic_half_life",
        ]
        top20 = combined.head(20)
        print(top20[cols].to_string(index=False))

        # Score distribution
        print(f"\nScore distribution:")
        ranges = [(90, 100), (80, 90), (70, 80), (60, 70), (50, 60), (40, 50), (0, 40)]
        for lo, hi in ranges:
            count = ((combined["total_score"] >= lo) & (combined["total_score"] < hi)).sum()
            print(f"  {lo}-{hi}: {count} factors ({count/len(combined)*100:.1f}%)")

        # Grade distribution
        print(f"\nGrade distribution:")
        for grade, count in combined["grade"].value_counts().sort_index().items():
            print(f"  {grade}: {count}")

    # IC statistics
    if "ic_mean" in combined.columns:
        print(f"\nIC statistics:")
        print(f"  Mean IC: {combined['ic_mean'].mean():.4f}")
        print(f"  Median IC: {combined['ic_mean'].median():.4f}")
        print(f"  |IC| > 0.02: {(combined['ic_mean'].abs() > 0.02).sum()} factors")
        print(f"  |IC| > 0.05: {(combined['ic_mean'].abs() > 0.05).sum()} factors")

        top_ic = combined.nlargest(10, "ic_mean")
        print(f"\nTop 10 by IC:")
        print(top_ic[["factor", "ic_mean", "ic_ir", "total_score"]].to_string(index=False))

        bottom_ic = combined.nsmallest(10, "ic_mean")
        print(f"\nBottom 10 by IC:")
        print(bottom_ic[["factor", "ic_mean", "ic_ir", "total_score"]].to_string(index=False))

    # By category (if "factor" can be mapped)
    # Factor names often encode category info, but we can also check grade
    if "grade" in combined.columns:
        a_count = len(combined[combined["grade"].isin(["A+", "A", "A-"])])
        b_count = len(combined[combined["grade"].isin(["B+", "B", "B-"])])
        c_count = len(combined[combined["grade"].isin(["C+", "C", "C-"])])
        d_count = len(combined[combined["grade"] == "D"])
        print(f"\nGrade summary:")
        print(f"  A (A+/A/A-): {a_count}")
        print(f"  B (B+/B/B-): {b_count}")
        print(f"  C (C+/C/C-): {c_count}")
        print(f"  D: {d_count}")

    # Save top 100 summary
    top100 = combined.head(100)[
        [
            "factor",
            "total_score",
            "grade",
            "ic_mean",
            "ic_ir",
            "ann_spread",
            "monotonicity",
            "ic_half_life",
            "turnover",
            "max_dd",
            "coverage",
        ]
    ]
    top100.to_csv(REPORT_DIR / "top100_factors.csv", index=False)
    print(f"\nSaved top 100: {REPORT_DIR / 'top100_factors.csv'}")

    # Generate report
    generate_report(combined)


def generate_report(df):
    from datetime import datetime

    now = datetime.now().isoformat()[:19]
    lines = []
    lines.append("# 全量因子评估综合报告")
    lines.append(f"\n生成时间: {now}")
    lines.append(f"评估周期: 2025-01-01 ~ 2026-06-01")
    lines.append(f"因子总数: {len(df)}")

    lines.append("\n---")
    lines.append("\n## 1. 综合评分 Top 20")
    cols = [
        "factor",
        "total_score",
        "grade",
        "ic_mean",
        "ic_ir",
        "ann_spread",
        "monotonicity",
        "ic_half_life",
        "turnover",
    ]
    if not df.empty and "total_score" in df.columns:
        top20 = df.head(20)[cols]
        lines.append(top20.to_markdown(index=False))

        lines.append("\n## 2. 评分分布")
        ranges = [(90, 100, "⭐ 顶级"), (80, 90, "优秀"), (70, 80, "良好"), (60, 70, "及格"), (0, 60, "不及格")]
        for lo, hi, label in ranges:
            mask = (df["total_score"] >= lo) & (df["total_score"] < hi)
            count = mask.sum()
            lines.append(f"- **{label}** ({lo}-{hi}): {count} 因子 ({count/len(df)*100:.1f}%)")
            if count > 0 and count <= 10:
                names = df[mask]["factor"].tolist()
                lines.append(f"  - {', '.join(names)}")

        lines.append("\n## 3. IC 分析")
        lines.append(f"- 平均 IC: {df['ic_mean'].mean():.4f}")
        lines.append(f"- |IC|>0.02: {(df['ic_mean'].abs() > 0.02).sum()} 因子")
        lines.append(f"- |IC|>0.05: {(df['ic_mean'].abs() > 0.05).sum()} 因子")
        lines.append(f"- 平均 IC_IR: {df['ic_ir'].mean():.4f}")

        top_ic = df.nlargest(10, "ic_mean")[["factor", "ic_mean", "ic_ir"]]
        lines.append("\n### Top 10 (正向 IC)")
        lines.append(top_ic.to_markdown(index=False))

        bottom_ic = df.nsmallest(10, "ic_mean")[["factor", "ic_mean", "ic_ir"]]
        lines.append("\n### Bottom 10 (负向 IC)")
        lines.append(bottom_ic.to_markdown(index=False))

        lines.append("\n## 4. 多空收益分析")
        lines.append(f"- 平均年化多空收益: {df['ann_spread'].mean():.4f}")
        better_10pct = (df["ann_spread"] > 0.10).sum()
        lines.append(f"- 年化收益>10%: {better_10pct} 因子")

        top_spread = df.nlargest(10, "ann_spread")[["factor", "ann_spread", "spread_t", "max_dd"]]
        lines.append("\n### Top 10 (多空收益)")
        lines.append(top_spread.to_markdown(index=False))

        lines.append("\n## 5. 稳定性分析")
        lines.append(f"- 平均单调性: {df['monotonicity'].mean():.4f}")
        lines.append(f"- 平均换手率: {df['turnover'].mean():.4f}")
        lines.append(f"- 平均半衰期: {df['ic_half_life'].mean():.1f}")

        lines.append("\n## 6. 覆盖度")
        lines.append(f"- 平均覆盖度: {df['coverage'].mean():.2f}")
        lines.append(f"- 平均有效股票数: {df['avg_stocks'].mean():.0f}")

        lines.append("\n## 7. Grade 分布")
        for grade, count in df["grade"].value_counts().sort_index().items():
            lines.append(f"- **{grade}**: {count} 因子")

    report_path = REPORT_DIR / "full_evaluation_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
