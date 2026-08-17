"""
Monthly trend analysis for top strategies.
Uses existing compare-all output (aggregate) + per-month BT_PERIODS compare-all.
Modified BTResult already saves equity_curves — this script runs compare-all
with monthly periods to get per-month returns directly.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("monthly_trend")

from analysis_v2.ml.platform.components.strategy.strategy_registry import ALL_STRATEGIES

from analysis_v2.ml.platform.components.strategy.comparison import compare_all

# Top 16 strategies to track
TRACK_STRATEGIES = [
    "rolling_ic_fusion_v4",  # T1 stable
    "m6_positive_alpha",
    "quantgpt_v13_prime_csi1000",
    "quantgpt_v3_real_csi1000",
    "pure_moneyflow_csi500",
    "f7_f15_resonance",
    "wq_three_factors",
    "S2_GrowthFlow",
    "pure_momentum_csi500",
    "pure_52w_high_csi500",
    "month_end_effect",
    "S1_YoyOnly",
    "P4_BestV5",
    "P6_SecondSalaryV1",
    "H2_ProdTop5_Mom60_Rev1y",
    "C7_Adaptive",
]

# Monthly periods: 2024-01 through 2026-06
MONTHLY_PERIODS = [
    ("2024-01", "2024-01-01", "2024-01-31"),
    ("2024-02", "2024-02-01", "2024-02-29"),
    ("2024-03", "2024-03-01", "2024-03-31"),
    ("2024-04", "2024-04-01", "2024-04-30"),
    ("2024-05", "2024-05-01", "2024-05-31"),
    ("2024-06", "2024-06-01", "2024-06-30"),
    ("2024-07", "2024-07-01", "2024-07-31"),
    ("2024-08", "2024-08-01", "2024-08-31"),
    ("2024-09", "2024-09-01", "2024-09-30"),
    ("2024-10", "2024-10-01", "2024-10-31"),
    ("2024-11", "2024-11-01", "2024-11-30"),
    ("2024-12", "2024-12-01", "2024-12-31"),
    ("2025-01", "2025-01-01", "2025-01-31"),
    ("2025-02", "2025-02-01", "2025-02-28"),
    ("2025-03", "2025-03-01", "2025-03-31"),
    ("2025-04", "2025-04-01", "2025-04-30"),
    ("2025-05", "2025-05-01", "2025-05-31"),
    ("2025-06", "2025-06-01", "2025-06-30"),
    ("2025-07", "2025-07-01", "2025-07-31"),
    ("2025-08", "2025-08-01", "2025-08-31"),
    ("2025-09", "2025-09-01", "2025-09-30"),
    ("2025-10", "2025-10-01", "2025-10-31"),
    ("2025-11", "2025-11-01", "2025-11-30"),
    ("2025-12", "2025-12-01", "2025-12-31"),
    ("2026-01", "2026-01-01", "2026-01-31"),
    ("2026-02", "2026-02-01", "2026-02-28"),
    ("2026-03", "2026-03-01", "2026-03-31"),
    ("2026-04", "2026-04-01", "2026-04-30"),
    ("2026-05", "2026-05-01", "2026-05-31"),
    ("2026-06", "2026-06-01", "2026-06-30"),
]

# Also run aggregate periods for reference
AGGREGATE_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025全年", "2025-01-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]


from analysis_v2.ml.platform.components.factors.baseline_factors import (
    compute_baseline_factor_panels,
)
from analysis_v2.ml.platform.components.factors.jq_factors import (
    compute_jq_factor_panels,
)
from analysis_v2.ml.platform.data.data_adapter import compute_all_factors_b


def load_market_data(start: str, end: str) -> dict:
    """Load data using the same pipeline as compare_all_strategies.py."""
    from analysis_v2.ml.platform.data.data_adapter import load_raw_market_data

    logger.info("Loading market data %s → %s...", start, end)
    panels = load_raw_market_data(start, end, csi1000_only=False)
    logger.info("Loaded %d panels", len(panels))
    return panels


def main():
    start, end = "2024-01-01", "2026-06-30"
    panels = load_market_data(start, end)

    logger.info("Computing factors...")
    t0 = time.time()
    jq_factors = compute_jq_factor_panels(panels)
    sb_factors = compute_all_factors_b(panels)
    bl_factors = compute_baseline_factor_panels(panels)
    factor_panels = dict(jq_factors)
    factor_panels.update(sb_factors)
    factor_panels.update(bl_factors)
    logger.info("Factors: %d panels in %.1fs", len(factor_panels), time.time() - t0)

    close = panels["close"]

    # Filter strategies to just our tracked ones
    strategies = {k: ALL_STRATEGIES[k] for k in TRACK_STRATEGIES if k in ALL_STRATEGIES}
    logger.info("Running %d tracked strategies...", len(strategies))

    # Step 1: Monthly runs
    logger.info("Phase 1: Monthly periods (%d months)...", len(MONTHLY_PERIODS))
    t0 = time.time()
    monthly_results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=strategies,
        periods=MONTHLY_PERIODS,
        rebalances=["10d"],
        top_k=30,
        cost_bp=0.8,
    )
    logger.info("Monthly runs: %.1fs", time.time() - t0)

    # Step 2: Aggregate periods
    logger.info("Phase 2: Aggregate periods...")
    agg_results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=strategies,
        periods=AGGREGATE_PERIODS,
        rebalances=["10d"],
        top_k=30,
        cost_bp=0.8,
    )

    # Combine
    combined = {}
    for sname in TRACK_STRATEGIES:
        combined[sname] = {}
        # Monthly
        if sname in monthly_results:
            combined[sname]["monthly"] = monthly_results[sname]
        # Aggregate
        if sname in agg_results:
            combined[sname]["aggregate"] = agg_results[sname]

    # Build report
    out_dir = Path("data_cache/temp/research/strategy_monthly_trend")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full results
    with open(out_dir / "full_results.json", "w") as f:
        json.dump(combined, f, default=str, indent=2)

    # Monthly returns matrix: strategy × month → return
    monthly_matrix = {}
    for sname, data in combined.items():
        monthly_matrix[sname] = {}
        monthly_dict = data.get("monthly", {})
        for plabel, reb_dict in monthly_dict.items():
            for reb, metrics in reb_dict.items():
                monthly_matrix[sname][plabel] = metrics.get("total_return", 0.0)

    df = pd.DataFrame(monthly_matrix).T  # strategy as rows, months as columns
    df = df.fillna(0.0)
    df.to_parquet(out_dir / "monthly_returns.parquet")
    df.to_csv(out_dir / "monthly_returns.csv")

    # Aggregate results
    agg_rows = []
    for sname, data in combined.items():
        agg_dict = data.get("aggregate", {})
        for plabel, reb_dict in agg_dict.items():
            for reb, metrics in reb_dict.items():
                agg_rows.append(
                    {
                        "strategy": sname,
                        "period": plabel,
                        "rebalance": reb,
                        **{
                            k: metrics.get(k)
                            for k in [
                                "total_return",
                                "annual_return",
                                "sharpe_ratio",
                                "max_drawdown",
                                "calmar_ratio",
                                "win_rate",
                                "n_days",
                            ]
                        },
                    }
                )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_parquet(out_dir / "aggregate.parquet")
    agg_df.to_csv(out_dir / "aggregate.csv")

    # Trend analysis
    print("\n" + "=" * 80)
    print("月度收益趋势分析")
    print("=" * 80)

    # For each strategy: look at 2024 H2 vs 2025 H2 vs 2026 H1 progression
    # 2024 months: col index 0-11, 2025: 12-23, 2026: 24-29
    if len(df.columns) >= 30:
        periods = {
            "2024H1": df.iloc[:, 0:6].mean(axis=1),
            "2024H2": df.iloc[:, 6:12].mean(axis=1),
            "2025H1": df.iloc[:, 12:18].mean(axis=1),
            "2025H2": df.iloc[:, 18:24].mean(axis=1),
            "2026H1": df.iloc[:, 24:30].mean(axis=1),
        }
        period_df = pd.DataFrame(periods)
        period_df["trend"] = period_df.apply(
            lambda r: (
                "↑ 越来越好"
                if (r["2024H2"] > r["2024H1"] and r["2025H1"] > r["2024H2"])
                else "↗ 缓慢改善"
                if (r["2025H1"] > r["2024H2"])
                else "↘ 缓慢衰退"
                if (r["2025H1"] < r["2024H2"])
                else "↓ 越来越差"
                if (r["2025H1"] < r["2024H2"] and r["2025H2"] < r["2025H1"])
                else "∼ 震荡"
            ),
            axis=1,
        )
        period_df["月均收益_2024"] = df.iloc[:, 0:12].mean(axis=1)
        period_df["月均收益_2025"] = df.iloc[:, 12:24].mean(axis=1)
        period_df["月均收益_2026H1"] = df.iloc[:, 24:30].mean(axis=1)
        period_df["月胜率_2026H1"] = (df.iloc[:, 24:30] > 0).sum(axis=1) / 6
        period_df["近3月趋势"] = df.iloc[:, 27:30].mean(axis=1) - df.iloc[
            :, 24:27
        ].mean(axis=1)
        period_df["趋势判断"] = period_df["近3月趋势"].apply(
            lambda x: (
                "🚀 加速"
                if x > 0.03
                else "📈 微升"
                if x > 0.005
                else "📉 微降"
                if x > -0.03
                else "💀 恶化"
            )
        )

        # Sort by 2026H1 monthly average return
        period_df = period_df.sort_values("近3月趋势", ascending=False)

        print("\n策略排名（按最近趋势强度）:\n")
        print(
            f"{'#':<4s} {'策略':<32s} {'2024H1':>8s} {'2024H2':>8s} {'2025H1':>8s} {'2025H2':>8s} {'2026H1':>8s} {'趋势':>6s} {'近3月':>8s}"
        )
        print("-" * 88)
        for i, (sname, row) in enumerate(period_df.iterrows()):
            print(
                f"{i + 1:<4d} {sname:<32s} {row['2024H1'] * 100:>+7.2f}% {row['2024H2'] * 100:>+7.2f}% {row['2025H1'] * 100:>+7.2f}% {row['2025H2'] * 100:>+7.2f}% {row['2026H1'] * 100:>+7.2f}% {row['trend']:>6s} {row['近3月趋势'] * 100:>+7.2f}%"
            )

        period_df.to_csv(out_dir / "trend_analysis.csv")

    # Year-over-year progression
    print("\n\n年度月均收益对比:\n")
    yearly = {}
    yearly["2024"] = df.iloc[:, 0:12].mean(axis=1)
    yearly["2025"] = df.iloc[:, 12:24].mean(axis=1)
    yearly["2026H1"] = df.iloc[:, 24:30].mean(axis=1)
    yearly_df = pd.DataFrame(yearly).sort_values("2026H1", ascending=False)
    yearly_df["年度趋势"] = yearly_df.apply(
        lambda r: (
            "↑↑"
            if (r["2025"] > r["2024"] and r["2026H1"] > r["2025"])
            else "↑"
            if r["2026H1"] > r["2025"]
            else "↓"
            if r["2026H1"] < r["2025"]
            else "~"
        ),
        axis=1,
    )
    print(
        f"{'策略':<32s} {'2024月均':>8s} {'2025月均':>8s} {'2026H1月均':>8s} {'趋势':>4s}"
    )
    print("-" * 62)
    for sname, row in yearly_df.iterrows():
        print(
            f"{sname:<32s} {row['2024'] * 100:>+7.2f}% {row['2025'] * 100:>+7.2f}% {row['2026H1'] * 100:>+7.2f}% {row['年度趋势']:>4s}"
        )

    print(f"\n\nFull output: {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
