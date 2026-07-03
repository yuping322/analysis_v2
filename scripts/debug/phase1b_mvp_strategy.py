"""
Phase 1b: QUIET MVP 策略 — 状态依赖的多因子组合回测

策略规则（基于 E1 条件 IC 发现）：
- QUIET (57%): 低波 + 基本面 + 低换手 + 52周高
- HIGH_VOL (18%): 短期反转 + MAC趋势 + 高波 (VOL5正)
- TRENDING_UP (12%): MAC趋势 + 52周高
- TRENDING_DOWN (9%): 现金防守

回测框架：每3天重平衡，long top quintile, short bottom quintile
"""

from __future__ import annotations
import logging, warnings
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase1b")

OUT_DIR = Path("data_cache/temp/research/phase1b")
PANEL_CACHE = Path("data_cache/temp/research/phase1_e1/factor_panel.parquet")
REGIME_CSV = Path("data_cache/temp/research/phase0_q3/csi300_regime_data.csv")

FACTOR_COLS = [
    "ROC6","Price1M","Price3M","BIAS10","BIAS60",
    "VOL5","VOL10","VOL20",
    "TVMA6","DAVOL5","DAVOL10",
    "fifty_two_week_close_rank",
    "cfo_to_ev","eps_ttm","roe_ttm",
    "money_flow_20","MFI14",
    "MAC5","MAC10","MAC20","MAC60",
]

# 各状态的因子权重
# 正权重 = 做多该因子（因子值越高越好）
# 负权重 = 做空该因子（因子值越低越好）
REGIME_FACTOR_WEIGHTS = {
    "QUIET": {
        "VOL5": -2.0,        # 低波
        "VOL10": -1.5,
        "VOL20": -1.0,
        "TVMA6": -1.5,       # 低换手
        "money_flow_20": -1.0,
        "fifty_two_week_close_rank": +2.0,  # 52周高
        "cfo_to_ev": +1.5,   # 估值
        "eps_ttm": +1.0,     # 盈利
        "roe_ttm": +0.5,     # ROE
        "MAC60": +1.0,       # 中长期趋势
        "BIAS10": -0.5,      # 轻度反转
    },
    "HIGH_VOL": {
        "Price1M": -2.0,     # 短期反转（做多跌幅大的）
        "BIAS10": -1.5,      # 乖离率反转
        "ROC6": -1.5,        # 短期反转
        "MAC10": +1.5,       # MAC趋势
        "MAC20": +2.0,       # 中期趋势
        "VOL5": +1.5,        # 高波（VOL5在HV下正IC）
        "VOL10": +1.0,
        "fifty_two_week_close_rank": +1.0,
        "MFI14": -1.0,       # 资金流
    },
    "TRENDING_UP": {
        "MAC20": +2.0,       # 趋势跟随
        "MAC10": +1.5,
        "MAC60": +1.0,
        "fifty_two_week_close_rank": +1.5,
        "VOL5": -0.5,        # 轻微低波偏好
        "cfo_to_ev": +0.5,
    },
    "TRENDING_DOWN": {
        # 防守：所有权重=0 → 现金
    },
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    logger.info("Loading factor panel...")
    panel = pd.read_parquet(PANEL_CACHE)
    panel = panel.sort_values(["instrument", "trade_date"])

    # 3d forward returns
    panel["close_fwd_3d"] = panel.groupby("instrument")["close"].shift(-3)
    panel["ret_3d"] = panel["close_fwd_3d"] / panel["close"] - 1

    # Regime labels
    regime = pd.read_csv(REGIME_CSV, parse_dates=["date"])
    panel["date"] = pd.to_datetime(panel["trade_date"])
    merged = panel.merge(regime[["date", "regime"]], on="date", how="inner")

    # Compress regime
    regime_map = {"TRENDING_UP": "TRENDING_UP", "TRENDING_DOWN": "TRENDING_DOWN",
                  "QUIET": "QUIET", "HIGH_VOL": "HIGH_VOL"}
    merged["regime_state"] = merged["regime"].map(regime_map)

    logger.info("Data: %d rows, %d days, %d stocks",
                len(merged), merged["date"].nunique(), merged["instrument"].nunique())

    # 2. Compute composite scores per stock-day
    # For each day, for each stock, compute z-score based on rolling rank
    # Then combine with regime-specific weights
    logger.info("Computing factor scores...")

    def rank_zscore(s):
        """Cross-sectional rank → z-score normalised to [-1, 1]"""
        r = s.rank(pct=True)
        return r * 2 - 1

    results = {"date": [], "regime": [], "n_stocks": [],
               "long_return": [], "short_return": [], "lr_return": [],
               "top10_ret": [], "bottom10_ret": []}

    # Process day by day (to ensure cross-sectional ranking within each day)
    dates = sorted(merged["trade_date"].unique())
    for i, date in enumerate(dates):
        day = merged[merged["trade_date"] == date].copy()

        if len(day) < 50:
            continue

        regime_state = day["regime_state"].iloc[0] if not day["regime_state"].isna().all() else "QUIET"
        weights = REGIME_FACTOR_WEIGHTS.get(regime_state, {})

        if not weights or regime_state == "TRENDING_DOWN":
            # Cash position - no stock selection
            results["date"].append(date)
            results["regime"].append(regime_state)
            results["n_stocks"].append(0)
            results["long_return"].append(0.0)
            results["short_return"].append(0.0)
            results["lr_return"].append(0.0)
            results["top10_ret"].append(0.0)
            results["bottom10_ret"].append(0.0)
            continue

        # Compute composite score
        score = np.zeros(len(day))
        for factor, w in weights.items():
            if factor not in day.columns:
                continue
            valid = day[factor].notna()
            if valid.sum() < 30:
                continue
            z = rank_zscore(day[factor])
            score[valid] += w * z[valid]

        day["score"] = score

        # Check if we have 3d returns
        has_ret = day["ret_3d"].notna().sum()
        if has_ret < 30:
            continue

        # Long top quintile, short bottom quintile
        n = len(day)
        n_long = max(1, n // 5)
        n_short = max(1, n // 5)

        # Nan out invalid scores
        valid = day.dropna(subset=["score", "ret_3d"])
        valid = valid.sort_values("score", ascending=False)

        if len(valid) < 2 * n_long:
            continue

        longs = valid.head(n_long)
        shorts = valid.tail(n_short)

        long_ret = longs["ret_3d"].mean()
        short_ret = shorts["ret_3d"].mean()

        # Top/bottom decile
        n_top = max(1, n // 10)
        top10 = valid.head(n_top)
        bot10 = valid.tail(n_top)
        top10_ret = top10["ret_3d"].mean()
        bot10_ret = bot10["ret_3d"].mean()

        results["date"].append(date)
        results["regime"].append(regime_state)
        results["n_stocks"].append(len(valid))
        results["long_return"].append(long_ret)
        results["short_return"].append(short_ret)
        results["lr_return"].append(long_ret - short_ret)  # long-short spread
        results["top10_ret"].append(top10_ret)
        results["bottom10_ret"].append(bot10_ret)

    # 3. Aggregate results
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "strategy_results.csv", index=False)

    # Performance metrics
    def annualize(returns, period=3):
        """Convert period return to annualized metrics (252 trading days)"""
        n_periods = 252 / period
        ann_ret = returns.mean() * n_periods
        ann_vol = returns.std() * np.sqrt(n_periods)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        return ann_ret, ann_vol, sharpe

    overall = res_df
    overall_ann_ret, overall_ann_vol, overall_sharpe = annualize(overall["lr_return"])

    logger.info("\n" + "=" * 60)
    logger.info("OVERALL PERFORMANCE")
    logger.info("=" * 60)
    logger.info("Days: %d", len(overall))
    logger.info("Ann Return: %.2f%%", overall_ann_ret * 100)
    logger.info("Ann Vol: %.2f%%", overall_ann_vol * 100)
    logger.info("Sharpe: %.2f", overall_sharpe)
    logger.info("Hit Rate: %.1f%%", (overall["lr_return"] > 0).mean() * 100)

    # By regime
    logger.info("\n" + "=" * 60)
    logger.info("PERFORMANCE BY REGIME")
    logger.info("=" * 60)
    regime_stats = []
    for regime_name, grp in res_df.groupby("regime"):
        if len(grp) < 5:
            continue
        ar, av, sr = annualize(grp["lr_return"])
        hit = (grp["lr_return"] > 0).mean()
        logger.info("%s: %d days, AnnRet=%.2f%%, Sharpe=%.2f, Hit=%.1f%%",
                    regime_name, len(grp), ar * 100, sr, hit * 100)
        regime_stats.append({
            "regime": regime_name, "n_days": len(grp), "ann_ret": ar,
            "ann_vol": av, "sharpe": sr, "hit_rate": hit,
            "mean_long_ret": grp["long_return"].mean(),
            "mean_short_ret": grp["short_return"].mean(),
        })

    stats_df = pd.DataFrame(regime_stats)
    stats_df.to_csv(OUT_DIR / "regime_performance.csv", index=False)

    # 4. Benchmark: uniform-weight strategy (no regime split)
    logger.info("\n" + "=" * 60)
    logger.info("BENCHMARK: UNIFORM FACTOR (no regime split)")
    logger.info("=" * 60)

    uniform_weights = {
        "VOL5": -0.8, "TVMA6": -0.8,
        "fifty_two_week_close_rank": +0.8,
        "cfo_to_ev": +0.5, "eps_ttm": +0.3,
        "MAC20": +0.5, "MAC60": +0.5,
        "Price1M": -0.3, "BIAS10": -0.3,
    }

    bench_results = {"date": [], "lr_return": []}
    for i, date in enumerate(dates):
        day = merged[merged["trade_date"] == date].copy()
        if len(day) < 50:
            continue

        score = np.zeros(len(day))
        for factor, w in uniform_weights.items():
            if factor not in day.columns:
                continue
            valid = day[factor].notna()
            if valid.sum() < 30:
                continue
            z = rank_zscore(day[factor])
            score[valid] += w * z[valid]

        day["score"] = score
        valid = day.dropna(subset=["score", "ret_3d"])
        if len(valid) < 20:
            continue

        valid = valid.sort_values("score", ascending=False)
        n = max(1, len(valid) // 5)
        longs = valid.head(n)
        shorts = valid.tail(n)
        bench_results["date"].append(date)
        bench_results["lr_return"].append(longs["ret_3d"].mean() - shorts["ret_3d"].mean())

    bench_df = pd.DataFrame(bench_results)
    bar, bav, bsr = annualize(bench_df["lr_return"])
    logger.info("Days: %d", len(bench_df))
    logger.info("Ann Return: %.2f%%", bar * 100)
    logger.info("Sharpe: %.2f", bsr)
    logger.info("Hit Rate: %.1f%%", (bench_df["lr_return"] > 0).mean() * 100)

    # 5. Summary report
    lines = [
        "# Phase 1b: QUIET MVP 策略回测报告",
        "",
        f"**期长**: 3d 前向收益",
        f"**日期范围**: {overall['date'].min()} ~ {overall['date'].max()}",
        f"**总天数**: {len(overall)}",
        f"**重平衡**: 每日（按状态每次重算因子分数）",
        "",
        "---",
        "",
        "## 总体表现",
        "",
        "| 指标 | 值 |",
        "|------|-----|",
        f"| 年化收益 | {overall_ann_ret*100:.2f}% |",
        f"| 年化波动 | {overall_ann_vol*100:.2f}% |",
        f"| Sharpe | {overall_sharpe:.2f} |",
        f"| 胜率 | {(overall['lr_return'] > 0).mean()*100:.1f}% |",
        f"| 日均多空差 | {overall['lr_return'].mean()*100:.3f}% |",
        "",
        "| Benchmark: uniform | 值 | 提升 |",
        "|------|-----|------|",
        f"| Sharpe | {bsr:.2f} | +{overall_sharpe - bsr:.2f} |",
        f"| 年化 | {bar*100:.2f}% | +{(overall_ann_ret - bar)*100:.2f}% |",
        "",
        "---",
        "",
        "## 按状态表现",
        "",
        "| 状态 | 天数 | 年化收益 | Sharpe | 胜率 | Long Return | Short Return |",
        "|------|------|--------|-------|------|-------------|-------------|",
    ]
    for _, r in stats_df.iterrows():
        lines.append(
            f"| {r['regime']:<12s} | {r['n_days']:>6d} | {r['ann_ret']*100:>6.2f}% | "
            f"{r['sharpe']:>5.2f} | {r['hit_rate']*100:>4.0f}% | "
            f"{r['mean_long_ret']*100:>8.3f}% | {r['mean_short_ret']*100:>8.3f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 策略说明",
        "",
        "### QUIET (57%)",
        "- 低波（VOL5/VOL10 负权重）",
        "- 低换手（TVMA6 负权重）",
        "- 基本面（cfo_to_ev, eps_ttm 正权重）",
        "- 52周高接近度（fifty_two_week_close_rank 正权重）",
        "",
        "### HIGH_VOL (18%)",
        "- 短期反转（Price1M, BIAS10, ROC6 负权重 → 做多跌多的）",
        "- MAC 趋势（MAC10/MAC20 正权重）",
        "- 高波偏好（VOL5/VOL10 正权重，因为 VOL 在 HV 下 IC 反转）",
        "",
        "### TRENDING_UP (12%)",
        "- 趋势跟随（MAC20/MAC10 正权重）",
        "- 52周高",
        "",
        "### TRENDING_DOWN (9%)",
        "- 现金防守",
        "",
        "---",
        "",
        "## 因子权重依据",
        "",
        "权重直接使用 E1 条件 IC 结果：",
        "- QUIET 下 VOL5 IC = -0.1197 → 权重 -2.0",
        "- HIGH_VOL 下 Price1M IC = -0.1116 → 权重 -2.0",
        "- HIGH_VOL 下 VOL5 IC = +0.0503（反转！）→ 权重 +1.5",
        "- QUIET 下 cfo_to_ev IC = +0.0497 → 权重 +1.5",
        "",
    ]

    report = "\n".join(lines)
    with open(OUT_DIR / "report.md", "w") as f:
        f.write(report)
    logger.info("\n%s", report)
    logger.info("Saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
