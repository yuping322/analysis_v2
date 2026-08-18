#!/usr/bin/env python3
"""
Comprehensive Market Analysis — 4 Factor Categories × 5 Market Dimensions

Fixes:
1. Column name mapping (ML factor panels → category factors)
2. Adds 5 market-level analysis dimensions
3. Produces weekly/monthly market reports

Usage:
    uv run python scripts/comprehensive_market_analysis.py [--weeks 4]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("market_analysis")


# ═══════════════════════════════════════════════════════════════
# Factor → Category Mapping for ML Factor Panels (273 columns)
# Maps available columns to the 4 portfolio categories
# ═══════════════════════════════════════════════════════════════

CATEGORY_MAP = {
    "Defense_Quality": [
        "profit_margin_ttm",
        "operating_profit_ratio",
        "operating_profit_to_total_profit",
        "operating_profit_to_operating_revenue",
        "roaebitttm",
        "roa_ttm",
        "roe_ttm",
        "roa_ttm_8y",
        "roe_ttm_8y",
        "gross_profit_ttm",
        "operating_profit_ttm",
        "operating_profit_per_share_ttm",
    ],
    "Defense_Value": [
        "earnings_yield",
        "book_to_price_ratio",
        "sales_to_price_ratio",
        "cash_flow_to_price_ratio",
    ],
    "Defense_LowVol": [
        "variance20",
        "variance60",
        "variance120",
        "beta",
        "raw_beta",
        "residual_volatility",
        "turnover_volatility",
    ],
    # Negative columns: high = good defense
    "Defense_LowVol_inv": [
        "sharpe_ratio_20",
        "sharpe_ratio_60",
        "sharpe_ratio_120",
    ],
    "Alpha_Momentum": [
        "momentum",
        "bbic",
        "plrc6",
        "plrc12",
        "plrc24",
        "trix5",
        "trix10",
        "roc6",
        "roc12",
        "roc20",
        "roc60",
        "bias_5",
        "bias_10",
        "bias_20",
        "bias_60",
    ],
    "SMB_Size_inv": [  # negative = small cap
        "market_cap",
        "circulating_market_cap",
        "natural_log_of_market_cap",
        "size",
        "non_linear_size",
        "cube_of_size",
    ],
    "Theme_Sentiment": [
        "ar",
        "br",
        "arbr",
        "psy",
        "vr",
        "wvad",
        "mawvad",
        "vmacd",
    ],
    "Theme_MoneyFlow": [
        "money_flow_20",
    ],
}


# ═══════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════


def safe_zscore(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score, clipping outliers."""
    mu = s.mean()
    std = s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    z = (s - mu) / std
    return z.clip(-3, 3)


def build_category_scores(df: pd.DataFrame) -> dict[str, pd.Series]:
    """For each category, compute a composite z-score per stock.

    Returns dict of category_name → per-stock z-score
    """
    scores = {}
    for cat_name, cols in CATEGORY_MAP.items():
        invert = cat_name.endswith("_inv")
        available = [c for c in cols if c in df.columns]
        if not available:
            continue

        # Get data, drop all-NaN columns
        data = df[available].dropna(axis=1, how="all")

        # Z-score each column
        z_list = []
        for col in data.columns:
            z = safe_zscore(data[col])
            if invert:
                z = -z
            z_list.append(z)

        if not z_list:
            continue

        # Average z-scores across columns
        composite = pd.concat(z_list, axis=1).mean(axis=1)
        scores[cat_name] = composite

    return scores


def macro_category_scores(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Aggregate sub-categories into the 4 main categories."""
    macros = {
        "Defense": [
            "Defense_Quality",
            "Defense_Value",
            "Defense_LowVol",
            "Defense_LowVol_inv",
        ],
        "Alpha": ["Alpha_Momentum"],
        "SMB": ["SMB_Size_inv"],
        "Theme": ["Theme_Sentiment", "Theme_MoneyFlow"],
    }
    result = {}
    for macro, subs in macros.items():
        avail = [scores[s] for s in subs if s in scores]
        if avail:
            result[macro] = pd.concat(avail, axis=1).mean(axis=1)
    return result


# ═══════════════════════════════════════════════════════════════
# Market-Level Analysis Dimensions
# ═══════════════════════════════════════════════════════════════


def analyze_market_breadth(df: pd.DataFrame, ret_col: str = "roc20") -> dict:
    """Dimension 4: Market Breadth — A/D ratio, dispersion, participation."""
    if ret_col not in df.columns:
        return {"error": f"{ret_col} not available"}

    rets = df[ret_col].dropna()
    n_total = len(rets)
    n_up = (rets > 0).sum()
    n_down = (rets < 0).sum()

    # Top/bottom decile dispersion
    if n_total >= 20:
        top = rets.quantile(0.9)
        bot = rets.quantile(0.1)
        dispersion = top - bot
        median_ret = rets.median()
    else:
        dispersion = np.nan
        median_ret = rets.median()

    # Extreme winners/losers
    pct_extreme_up = (rets > 10).sum() / n_total * 100 if n_total > 0 else 0
    pct_extreme_down = (rets < -10).sum() / n_total * 100 if n_total > 0 else 0

    return {
        "n_stocks": n_total,
        "advance_pct": round(n_up / n_total * 100, 1) if n_total > 0 else 0,
        "decline_pct": round(n_down / n_total * 100, 1) if n_total > 0 else 0,
        "adv_decline_ratio": round(n_up / n_down, 2) if n_down > 0 else float("inf"),
        "median_return": round(median_ret, 2),
        "dispersion_90_10": round(dispersion, 2),
        "extreme_up_pct": round(pct_extreme_up, 1),
        "extreme_down_pct": round(pct_extreme_down, 1),
    }


def analyze_market_regime(df: pd.DataFrame) -> dict:
    """Dimension 3: Market Regime — Trend vs range, vol regime."""
    ret_cols = [c for c in ["roc20", "roc60", "roc120"] if c in df.columns]
    if not ret_cols:
        return {"error": "No return columns available"}

    regime = {}
    for rc in ret_cols:
        rets = df[rc].dropna()
        if len(rets) < 20:
            continue

        pct_pos = (rets > 0).sum() / len(rets) * 100
        median_ret = rets.median()

        # Trend classification
        if pct_pos > 60 and median_ret > 0:
            trend = "STRONG_BULL"
        elif pct_pos > 55 and median_ret > 0:
            trend = "BULL"
        elif pct_pos < 40 and median_ret < 0:
            trend = "STRONG_BEAR"
        elif pct_pos < 45 and median_ret < 0:
            trend = "BEAR"
        else:
            trend = "SIDEWAYS"

        regime[rc] = {
            "trend": trend,
            "pct_positive": round(pct_pos, 1),
            "median_return": round(median_ret, 2),
        }

    return regime


def analyze_factor_rotation(
    df: pd.DataFrame,
    scores_dict: dict[str, pd.Series],
) -> dict:
    """Dimension 2: Factor Rotation."""
    ret_cols = [c for c in ["roc20", "roc60"] if c in df.columns]
    if not ret_cols or not scores_dict:
        return {"error": "Insufficient data"}

    rotation = {}
    for cat_name, cat_score in scores_dict.items():
        if cat_score.isna().all():
            continue
        threshold = cat_score.quantile(0.9)
        top_mask = cat_score >= threshold

        for rc in ret_cols:
            if rc not in df.columns:
                continue
            top_avg = df[rc].loc[top_mask.index].mean()
            all_avg = df[rc].mean()
            excess = top_avg - all_avg

            key = f"{cat_name}_vs_{rc}"
            rotation[key] = round(excess, 2)

    return rotation


def analyze_concentration(df: pd.DataFrame) -> dict:
    """Dimension 5: Risk Monitor — market concentration."""
    cap_cols = [c for c in ["market_cap", "circulating_market_cap"] if c in df.columns]
    if not cap_cols:
        return {"error": "No market cap data"}

    cap = df[cap_cols[0]].dropna()
    if len(cap) == 0:
        return {"error": "Empty market cap data"}

    top10 = cap.nlargest(10)
    top10_share = top10.sum() / cap.sum() * 100
    shares = cap / cap.sum()
    hhi = (shares**2).sum()

    return {
        "top10_concentration_pct": round(top10_share, 1),
        "hhi": round(hhi * 10000, 1),
        "median_cap_b": round(cap.median() / 1e8, 1),
        "mean_cap_b": round(cap.mean() / 1e8, 1),
        "n_stocks": len(cap),
    }


# ═══════════════════════════════════════════════════════════════
# Main Analysis Function
# ═══════════════════════════════════════════════════════════════


def analyze_market(
    factor_dir: str = "data_cache/ml_data/factors_all/2026",
    n_dates: int = 22,
    output_dir: str = "data_cache/temp/evaluation/market_analysis",
) -> pd.DataFrame:
    """Main entry point: load data, build categories, analyze market."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    factor_dir = Path(factor_dir)
    factor_files = sorted(factor_dir.glob("factors_*.csv"))

    if not factor_files:
        logger.error(f"No factor files found in {factor_dir}")
        return pd.DataFrame()

    factor_files = factor_files[-n_dates:]
    dates = [f.stem.replace("factors_", "") for f in factor_files]
    logger.info(f"Loading {len(factor_files)} factor files: {dates[0]} → {dates[-1]}")

    all_results = []

    for fpath, date_str in zip(factor_files, dates, strict=False):
        try:
            df = pd.read_csv(fpath, low_memory=False)
            df.columns = [c.lower().strip() for c in df.columns]
        except Exception as e:
            logger.warning(f"Failed to load {fpath}: {e}")
            continue

        # Filter suspended / ST stocks
        mask = pd.Series(True, index=df.index)
        if "is_suspended" in df.columns:
            mask &= df["is_suspended"] != 1
        if "is_st" in df.columns:
            mask &= df["is_st"] != 1
        if "risk_flag" in df.columns:
            mask &= df["risk_flag"] != 1

        df = df[mask].copy()
        if df.empty:
            continue

        if "instrument" in df.columns:
            df.set_index("instrument", inplace=True)

        # Build category scores
        sub_scores = build_category_scores(df)
        macro_scores = macro_category_scores(sub_scores)

        # Market-level analysis
        breadth = analyze_market_breadth(df)
        regime = analyze_market_regime(df)
        rotation = analyze_factor_rotation(df, macro_scores)
        concentration = analyze_concentration(df)

        row = {"date": date_str}

        for k, v in breadth.items() if isinstance(breadth, dict) else {}:
            row[f"breadth_{k}"] = v
        for k, v in regime.items() if isinstance(regime, dict) else {}:
            if isinstance(v, dict):
                for kk, vv in v.items():
                    row[f"regime_{k}_{kk}"] = vv
        for k, v in concentration.items() if isinstance(concentration, dict) else {}:
            row[f"concentration_{k}"] = v
        for k, v in rotation.items() if isinstance(rotation, dict) else {}:
            row[f"rotation_{k}"] = v

        # Category composite scores (cross-sectional median)
        for cat, score in macro_scores.items():
            row[f"category_{cat}_median"] = round(score.median(), 4)
            row[f"category_{cat}_mean"] = round(score.mean(), 4)
            row[f"category_{cat}_std"] = round(score.std(), 4)
            if len(score) >= 10:
                row[f"category_{cat}_top10_avg"] = round(
                    score.nlargest(int(len(score) * 0.1)).mean(), 4
                )

        all_results.append(row)

        # Save per-stock category scores
        cat_df = pd.DataFrame(macro_scores)
        cat_df.to_csv(out_path / f"scores_{date_str}.csv")

    summary = pd.DataFrame(all_results)
    if not summary.empty:
        summary = summary.sort_values("date")
        summary.to_csv(out_path / "market_analysis_summary.csv", index=False)
        logger.info(f"Saved to {out_path / 'market_analysis_summary.csv'}")

    return summary


# ═══════════════════════════════════════════════════════════════
# Report Generation
# ═══════════════════════════════════════════════════════════════


def print_report(summary: pd.DataFrame):
    """Print a human-readable market analysis report."""
    if summary.empty:
        print("No data available for report.")
        return

    print("\n" + "=" * 80)
    print("  综合市场分析报告 — 四大分类维度 × 五大市场维度")
    print("=" * 80)
    print(f"  分析周期: {summary['date'].iloc[0]} → {summary['date'].iloc[-1]}")
    print(f"  交易日数: {len(summary)}")
    print()

    # ── Part 1: Market Breadth Trend ──
    print("─" * 80)
    print("一、市场广度 (Market Breadth)")
    print("─" * 80)
    if "breadth_advance_pct" in summary.columns:
        print(
            f"  {'日期':<12} {'上涨%':>8} {'下跌%':>8} {'涨跌比':>8} {'中位数收益':>10} {'极端涨%':>8} {'极端跌%':>8}"
        )
        print(
            f"  {'-' * 12} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 10} {'-' * 8} {'-' * 8}"
        )
        for _, row in summary.iterrows():
            print(
                f"  {row['date']:<12} {row.get('breadth_advance_pct', 0):>8.1f} {row.get('breadth_decline_pct', 0):>8.1f} "
                f"{row.get('breadth_adv_decline_ratio', 0):>8.2f} {row.get('breadth_median_return', 0):>10.2f} "
                f"{row.get('breadth_extreme_up_pct', 0):>8.1f} {row.get('breadth_extreme_down_pct', 0):>8.1f}"
            )
    print()

    # ── Part 2: Market Regime ──
    print("─" * 80)
    print("二、市场体制 (Market Regime)")
    print("─" * 80)
    for _, row in summary.iterrows():
        trend = row.get("regime_roc20_trend", "N/A")
        pct_pos = row.get("regime_roc20_pct_positive", 0)
        med_ret = row.get("regime_roc20_median_return", 0)
        trend_label = {
            "STRONG_BULL": "强牛市",
            "BULL": "牛市",
            "STRONG_BEAR": "强熊市",
            "BEAR": "熊市",
            "SIDEWAYS": "震荡",
        }.get(trend, trend)
        print(
            f"  {row['date']}: {trend_label} | 上涨占比 {pct_pos:.1f}% | 中位数收益 {med_ret:.2f}%"
        )

    print()

    # ── Part 3: Category Scores Trend ──
    print("─" * 80)
    print("三、四大组合类别得分趋势 (中位数)")
    print("─" * 80)
    cat_cols = sorted(
        [
            c
            for c in summary.columns
            if c.endswith("_median") and c.startswith("category_")
        ]
    )
    if cat_cols:
        cats = sorted(
            set(c.replace("category_", "").replace("_median", "") for c in cat_cols)
        )
        header = f"  {'日期':<12} "
        for c in cats:
            header += f"{c:>12}"
        print(header)
        print(f"  {'-' * 12} " + " ".join([f"{'-' * 12}" for _ in cats]))

        for _, row in summary.iterrows():
            line = f"  {row['date']:<12} "
            for c in cats:
                col = f"category_{c}_median"
                val = row.get(col, 0)
                line += f"{val:>12.4f}"
            print(line)
    print()

    # ── Part 4: Factor Rotation ──
    print("─" * 80)
    print("四、因子轮动 (Top10%超额收益)")
    print("─" * 80)
    rot_cols = sorted([c for c in summary.columns if c.startswith("rotation_")])
    if rot_cols:
        for _, row in summary.iterrows():
            parts = [f"{row['date']}"]
            for rc in rot_cols:
                val = row.get(rc, 0)
                if val != 0:
                    label = rc.replace("rotation_", "")
                    parts.append(f"{label}: {val:+.2f}%")
            if len(parts) > 1:
                print("  " + " | ".join(parts))
    print()

    # ── Part 5: Concentration & Risk ──
    print("─" * 80)
    print("五、集中度与风险")
    print("─" * 80)
    last = summary.iloc[-1]
    first = summary.iloc[0]
    conc_items = [
        ("top10集中度%", "concentration_top10_concentration_pct"),
        ("HHI(×10000)", "concentration_hhi"),
        ("市值中位数(亿)", "concentration_median_cap_b"),
    ]
    print(f"  {'指标':<25} {'周期初':>12} {'最新':>12}")
    print(f"  {'-' * 25} {'-' * 12} {'-' * 12}")
    for label, col in conc_items:
        if col in summary.columns:
            print(
                f"  {label:<25} {first.get(col, 'N/A'):>12} {last.get(col, 'N/A'):>12}"
            )
    print()

    # ── Summary ──
    print("─" * 80)
    print("六、综合判断")
    print("─" * 80)

    last = summary.iloc[-1]
    regime_label = last.get("regime_roc20_trend", "UNKNOWN")
    if regime_label in ("STRONG_BULL", "BULL"):
        print(f"  市场趋势: 偏多 (体制={regime_label})")
    elif regime_label in ("STRONG_BEAR", "BEAR"):
        print(f"  市场趋势: 偏空 (体制={regime_label})")
    else:
        print(f"  市场趋势: 震荡 (体制={regime_label})")

    cat_vals = {}
    for c in cat_cols:
        cat_name = c.replace("category_", "").replace("_median", "")
        cat_vals[cat_name] = last.get(c, 0)
    if cat_vals:
        strongest = max(cat_vals, key=cat_vals.get)
        weakest = min(cat_vals, key=cat_vals.get)
        print(f"  最强组合类别: {strongest}")
        print(f"  最弱组合类别: {weakest}")

    adv_pct = last.get("breadth_advance_pct", 0)
    if adv_pct > 60:
        print(f"  市场广度: 良好 (上涨占比{adv_pct:.1f}%)")
    elif adv_pct > 50:
        print(f"  市场广度: 中性 (上涨占比{adv_pct:.1f}%)")
    else:
        print(f"  市场广度: 偏弱 (上涨占比{adv_pct:.1f}%)")

    conc_val = last.get("concentration_top10_concentration_pct", 0)
    if conc_val > 40:
        print(f"  集中度预警: Top10占比{conc_val:.1f}% (过度集中)")
    elif conc_val > 30:
        print(f"  集中度偏高: Top10占比{conc_val:.1f}%")

    print("=" * 80)
    print()


def main():
    parser = argparse.ArgumentParser(description="Comprehensive Market Analysis")
    parser.add_argument("--weeks", type=int, default=4, help="Number of weeks")
    parser.add_argument(
        "--factor-dir", type=str, default="data_cache/ml_data/factors_all/2026"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data_cache/temp/evaluation/market_analysis"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    n_dates = args.weeks * 5
    print(f"\n加载最近 {args.weeks} 周 ({n_dates} 个交易日) 的因子数据...")
    summary = analyze_market(
        factor_dir=args.factor_dir,
        n_dates=n_dates,
        output_dir=args.output_dir,
    )

    if summary.empty:
        print("Error: No data loaded.")
        return

    print_report(summary)
    print(f"\n详细数据已保存至: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
