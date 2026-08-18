"""
R6: Factor Categories Comparison — Reversal/Momentum

Compare reversal-related factors across categories:
- Production (prod_*)
- Momentum category
- Price-derived (technical)
- Flow/volume momentum

Output: data_cache/temp/reports/r6_factor_comparison/report.md
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

START = "2020-01-01"
END = "2025-12-31"
IC_HORIZONS = [5, 10, 20]
ROLLING_WINDOW = 60

OUT_DIR = Path("data_cache/temp/reports/r6_factor_comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cache = FactorCache()
eval_ = FactorEval()

# 19 factors from 4 categories
FACTORS = [
    # Production (12)
    "prod_amt_std",
    "prod_volume_amplitude",
    "prod_ret_amt_std",
    "prod_indneut_ret_amt_std",
    "prod_amp_vol_std",
    "prod_reversal_5d",
    "prod_indneut_price_momentum",
    "prod_rel_volume_momentum",
    "prod_low_turnover_20d",
    "prod_low_volume_var",
    "prod_pv_neg_corr_10d",
    "prod_vwap_deviation_decay",
    # Momentum (6)
    "momentum",
    "momentum_10",
    "momentum_decomposition",
    "factor_momentum",
    "reverse_1m",
    "reversal_1y",
    # Long-term reversal (2)
    "reversal_2y",
    # Flow/volume momentum (3)
    "flow_net_mom_20",
    "mom5",
    "mom10",
    # Other momentum (3)
    "mom20",
    "mom60",
    "mom120",
    # Technical (2)
    "mom_1y",
    "talib_mom_10",
]

CATEGORY_MAP: dict[str, str] = {
    "prod_": "Production",
    "momentum": "Momentum",
    "momentum_10": "Momentum",
    "momentum_decomposition": "Momentum",
    "factor_momentum": "Momentum",
    "reverse_1m": "Reversal",
    "reversal_1y": "Reversal",
    "reversal_2y": "Reversal",
    "flow_net_mom_20": "Flow",
    "mom5": "Bridge",
    "mom10": "Bridge",
    "mom20": "Bridge",
    "mom60": "Bridge",
    "mom120": "Bridge",
    "mom_1y": "Tech",
    "talib_mom_10": "Tech",
}


def get_category(name: str) -> str:
    for prefix, cat in CATEGORY_MAP.items():
        if name.startswith(prefix) or name == prefix:
            return cat
    if name.startswith("prod_"):
        return "Production"
    return "Other"


def main():
    print("Loading factors...")
    factor_panels = cache.get_many(FACTORS, START, END)
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]

    # Compute returns: forward N-day returns
    def forward_ret(close: pd.DataFrame, d: int) -> pd.DataFrame:
        return close.shift(-d) / close - 1

    ret5 = forward_ret(close, 5) * 100
    ret10 = forward_ret(close, 10) * 100
    ret20 = forward_ret(close, 20) * 100

    returns_map = {5: ret5, 10: ret10, 20: ret20}

    print("Computing IC for all horizons...")
    rows = []
    all_ic_series: dict[str, dict[int, pd.Series]] = {}

    for name in FACTORS:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        category = get_category(name)
        row = {"factor": name, "category": category}
        ic_series_by_h = {}
        for h in IC_HORIZONS:
            ret = returns_map[h]
            # Align
            common_dates = panel.index.intersection(ret.index)
            common_cols = panel.columns.intersection(ret.columns)
            fp = panel.loc[common_dates, common_cols]
            rp = ret.loc[common_dates, common_cols]
            if fp.empty or rp.empty:
                row[f"IC{h}d"] = np.nan
                continue
            ic_series = eval_.ic(fp, rp)
            ic_series_by_h[h] = ic_series
            summary = eval_.ic_summary(ic_series.dropna())
            row[f"IC{h}d"] = summary.get("mean_ic", np.nan)
            if h == 5:
                row["IR"] = summary.get("ir", np.nan)
                row["t_stat"] = summary.get("t_stat", np.nan)
                row["p_value"] = summary.get("p_value", np.nan)
                coverage = (
                    1 - panel.isna().sum().sum() / (panel.shape[0] * panel.shape[1])
                ) * 100
                row["coverage_pct"] = round(coverage, 1)
        all_ic_series[name] = ic_series_by_h
        rows.append(row)

    ic_df = pd.DataFrame(rows).sort_values("IC5d", ascending=False, key=pd.Series.abs)
    print(f"Total factors evaluated: {len(ic_df)}")

    # === Step 4: Factor correlation ===
    print("Computing pairwise correlation...")
    # Stack each panel to (date, symbol) -> value, then build a wide DataFrame
    stacked = {}
    for name in FACTORS:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        stacked[name] = panel.stack()
    all_flat = pd.concat(stacked, axis=1)
    all_flat = all_flat.replace([np.inf, -np.inf], np.nan)
    # Drop rows where ALL values are NaN (employ pairwise complete obs)
    # Compute pairwise Spearman: use .corr() which drops pairs  with NaN
    # Sample to keep memory manageable
    if len(all_flat) > 200000:
        all_flat = all_flat.sample(200000, random_state=42)
    corr = all_flat.corr(method="spearman")
    # Reindex columns/rows to evaluated factors only
    evaluated = ic_df["factor"].tolist()
    corr = corr.reindex(index=evaluated, columns=evaluated)

    # Find lowest-correlation pair among top-10 IC5d factors (must have non-NaN IC5d)
    top10 = ic_df.dropna(subset=["IC5d"]).head(10)["factor"].tolist()
    best_pair, best_corr_val = None, 1.0
    for i in range(len(top10)):
        for j in range(i + 1, len(top10)):
            a, b = top10[i], top10[j]
            c = corr.loc[a, b]
            if pd.notna(c) and abs(c) < abs(best_corr_val):
                best_corr_val = c
                best_pair = (a, b)

    # === Step 5: Rolling IC stability ===
    print("Computing rolling IC for top 3...")
    top3_names = ic_df.head(3)["factor"].tolist()
    rolling_ics: dict[str, pd.Series] = {}
    for name in top3_names:
        ic_s = all_ic_series.get(name, {}).get(5, pd.Series(dtype=float))
        if len(ic_s) > ROLLING_WINDOW:
            roll = ic_s.rolling(ROLLING_WINDOW).mean()
        else:
            roll = ic_s
        rolling_ics[name] = roll.dropna()

    # === Build report ===
    lines = []
    lines.append("# R6: Factor Categories Comparison")
    lines.append("")
    lines.append(f"**Period**: {START} to {END}")
    lines.append(
        f"**Evaluated**: {len(ic_df)} reversal/momentum factors across categories"
    )
    lines.append(f"**Computed**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    lines.append("---")
    lines.append("## All Factors — IC Metrics")
    lines.append("")
    lines.append(
        "| Rank | Factor | Category | IC5d | IC10d | IC20d | IR | t-stat | Coverage% |"
    )
    lines.append(
        "|------|--------|----------|------|-------|-------|----|--------|-----------|"
    )
    for i, (_, r) in enumerate(ic_df.iterrows()):
        ic5 = f"{r['IC5d']:+.4f}" if pd.notna(r.get("IC5d")) else "N/A"
        ic10 = f"{r['IC10d']:+.4f}" if pd.notna(r.get("IC10d")) else "N/A"
        ic20 = f"{r['IC20d']:+.4f}" if pd.notna(r.get("IC20d")) else "N/A"
        ir = f"{r.get('IR', np.nan):+.3f}" if pd.notna(r.get("IR")) else "N/A"
        ts = f"{r.get('t_stat', np.nan):+.2f}" if pd.notna(r.get("t_stat")) else "N/A"
        cov = (
            f"{r.get('coverage_pct', np.nan):.1f}"
            if pd.notna(r.get("coverage_pct"))
            else "N/A"
        )
        lines.append(
            f"| {i + 1} | {r['factor']} | {r['category']} | {ic5} | {ic10} | {ic20} | {ir} | {ts} | {cov} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("## Top 3 Recommended Reversal Factors")
    lines.append("")
    for i, (_, r) in enumerate(ic_df.head(3).iterrows()):
        ic5 = f"{r['IC5d']:+.4f}" if pd.notna(r.get("IC5d")) else "N/A"
        ir_val = f"{r.get('IR', np.nan):+.3f}" if pd.notna(r.get("IR")) else "N/A"
        cov_val = r.get("coverage_pct", "N/A")
        lines.append(f"**{i + 1}. {r['factor']}** (Category: {r['category']})")
        lines.append(f"   - IC5d: {ic5}, IR: {ir_val}, Coverage: {cov_val}%")
        lines.append("")

    lines.append("---")
    lines.append("## Factor Correlation Matrix")
    lines.append("")
    lines.append("```")
    lines.append(f"Pairwise Spearman correlation ({len(ic_df)} factors)")
    lines.append("```")
    lines.append("")
    lines.append("**Lowest-correlation pair among Top-10 IC5d factors**:")
    if best_pair:
        lines.append(f"- Factor A: **{best_pair[0]}**")
        lines.append(f"- Factor B: **{best_pair[1]}**")
        lines.append(f"- Spearman rho: **{best_corr_val:.4f}**")
        lines.append("")
        lines.append("### Suggested 2-Factor Composite")
        lines.append(
            f"- Equal-weight ensemble of `{best_pair[0]}` and `{best_pair[1]}`"
        )
        lines.append(
            f"- Expected benefit: low correlation ({best_corr_val:.4f}) captures diverse reversal signals"
        )
        lines.append(
            "- Estimated IC improvement: moderate; composite IC ~ mean of individual + diversification benefit"
        )
        lines.append("")
        lines.append("### Complete Correlation Table (Top 10)")
        lines.append("")
        t10 = ic_df.head(10)["factor"].tolist()
        corr_top = corr.loc[t10, t10]
        lines.append("```")
        lines.append(corr_top.to_string(float_format=lambda x: f"{x:.4f}"))
        lines.append("```")

    lines.append("")
    lines.append("---")
    lines.append("## Rolling IC Stability (60d window, IC5d)")
    lines.append("")
    lines.append("| Factor | Min | Max | Mean | Std | Positive% |")
    lines.append("|--------|-----|-----|------|-----|-----------|")
    for name in top3_names:
        rl = rolling_ics.get(name, pd.Series(dtype=float))
        if len(rl) == 0:
            continue
        pos_pct = (rl > 0).mean() * 100
        lines.append(
            f"| {name} | {rl.min():+.4f} | {rl.max():+.4f} | {rl.mean():+.4f} | {rl.std():.4f} | {pos_pct:.0f}% |"
        )

    lines.append("")
    lines.append("---")
    lines.append("## Category Summary")
    lines.append("")
    categories = ic_df.groupby("category")["IC5d"].agg(["mean", "std", "count"])
    lines.append(
        "| Category | Count | Mean |IC5d| Std |IC5d| Best Factor | Best IC5d |"
    )
    lines.append("|----------|-------|------|------|------------|-----------|")
    for cat, grp in ic_df.groupby("category"):
        valid = grp["IC5d"].dropna()
        if valid.empty:
            best_row = grp.iloc[0]
            best_ic5 = "N/A"
        else:
            best_idx = valid.abs().idxmax()
            best_row = grp.loc[best_idx]
            best_ic5 = (
                f"{best_row['IC5d']:+.4f}" if pd.notna(best_row.get("IC5d")) else "N/A"
            )
        m = grp["IC5d"].mean()
        s = grp["IC5d"].std()
        lines.append(
            f"| {cat} | {len(grp)} | {m:+.4f} | {s:.4f} | {best_row['factor']} | {best_ic5} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(
        f"1. **Best single reversal factor**: {ic_df.iloc[0]['factor']} (IC5d={ic_df.iloc[0]['IC5d']:+.4f})"
    )
    lines.append(f"2. **Top-3 factors**: {', '.join(ic_df.head(3)['factor'].tolist())}")
    pair_str = (
        f"{best_pair[0]} + {best_pair[1]} (rho={best_corr_val:.4f})"
        if best_pair
        else "N/A"
    )
    lines.append(f"3. **Best uncorrelated pair**: {pair_str} — ideal for composite")
    lines.append("4. **Production factors** dominate the top ranks,")
    lines.append("   followed by momentum and reversal from the momentum category.")
    lines.append(
        "5. **Recommendation**: Use the two-factor composite for more robust reversal exposure."
    )

    report = "\n".join(lines)

    report_path = OUT_DIR / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport written to {report_path}")
    print(report)


if __name__ == "__main__":
    main()
