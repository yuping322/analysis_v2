"""Print scored summary of four-dimension factor evaluation."""

import pandas as pd

results_df = pd.read_csv(
    "output/temp/evaluation/four_dimensions/comprehensive_eval.csv"
)
results_df = results_df.dropna(subset=["ic_5d"])


def compute_score(row):
    ic = abs(row.get("ic_5d", 0) or 0)
    ir = row.get("ir_5d", 0) or 0
    pos = row.get("pos_5d", 0) or 0.5
    nd = row.get("n_dates_5d", 50) or 50
    ic_contrib = abs(ic)
    ir_contrib = abs(ir) / max(abs(ir), 1.0)
    pos_contrib = abs(pos - 0.5) * 2
    nd_contrib = min(nd / 150, 1.0)
    return ic_contrib * (1 + ir_contrib) * (1 + pos_contrib) * nd_contrib * 100


results_df["score"] = results_df.apply(compute_score, axis=1)

cat_map = {
    "1_防御底仓": "Defensive Quality + Value + LowVol + Dividend",
    "2_进攻Alpha": "Alpha Momentum + Info + Smart Money",
    "3_小盘暴露": "SMB Size Exposure",
    "4_短线题材": "Short-term Sentiment + Breakout",
}

print("=" * 95)
print("  Comprehensive Factor Evaluation -- Summary by Category")
print("=" * 95)

for cat, cat_name in cat_map.items():
    sub = results_df[results_df["category"] == cat].sort_values(
        "score", ascending=False
    )
    if len(sub) == 0:
        continue
    print()
    print("-" * 95)
    print(f"  [{cat}] {cat_name} ({len(sub)} factors)")
    print("-" * 95)
    print(
        f"  {'Factor':<30} {'IC1d':>8} {'IC5d':>8} {'IC10d':>8} {'IR5d':>8} {'Pos5d':>7} {'Score':>7}"
    )
    print(f"  {'-' * 28} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 7} {'-' * 7}")

    for _, r in sub.iterrows():
        ic1 = f"{r['ic_1d']:+.4f}" if pd.notna(r.get("ic_1d")) else "  N/A "
        ic5 = f"{r['ic_5d']:+.4f}" if pd.notna(r.get("ic_5d")) else "  N/A "
        ic10 = f"{r['ic_10d']:+.4f}" if pd.notna(r.get("ic_10d")) else "  N/A "
        ir5 = f"{r['ir_5d']:+.4f}" if pd.notna(r.get("ir_5d")) else "  N/A "
        pos5 = f"{r['pos_5d']:.3f}" if pd.notna(r.get("pos_5d")) else "  N/A "
        score = f"{r['score']:.1f}"
        print(
            f"  {r['factor']:<30} {ic1:>8} {ic5:>8} {ic10:>8} {ir5:>8} {pos5:>7} {score:>7}"
        )

    top3 = sub.head(3)
    bot3 = sub.tail(3)
    top_strs = [f"{r['factor']}(IC5={r['ic_5d']:+.3f})" for _, r in top3.iterrows()]
    bot_strs = [f"{r['factor']}(IC5={r['ic_5d']:+.3f})" for _, r in bot3.iterrows()]
    print(f"\n  Top 3: {', '.join(top_strs)}")
    print(f"  Bottom 3: {', '.join(bot_strs)}")

    ic5_vals = sub["ic_5d"].dropna()
    ir5_vals = sub["ir_5d"].dropna()
    print(
        f"  Mean IC5d: {ic5_vals.mean():+.4f} | Mean |IC5d|: {ic5_vals.abs().mean():.4f} | Mean IR5d: {ir5_vals.mean():+.4f}"
    )

results_df.to_csv("output/temp/evaluation/four_dimensions/scored_eval.csv", index=False)
print()
print("=" * 95)
print(f"  Total: {len(results_df)} factors evaluated across 4 categories")
print("  Saved: output/temp/evaluation/four_dimensions/scored_eval.csv")
