#!/usr/bin/env python3
"""
Market Analysis v2 — 四大分类维度 × 八维市场分析

Fixes:
1. is_suspended 数据异常（>50%标注停牌时跳过过滤）
2. bias_X 列名映射修正
3. 因子轮动计算修复
4. 加入更多市场分析维度

Usage:
    uv run python scripts/market_analysis_v2.py --weeks 4 [--verbose]
    uv run python scripts/market_analysis_v2.py --start 20260601 --end 20260626 [--verbose]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("market_analysis")


# ═══════════════════════════════════════════════════════════════
# Factor → Category Mapping (列名用小写，匹配 after .lower())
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
        "bias5",
        "bias10",
        "bias20",
        "bias60",
    ],
    "SMB_Size_inv": [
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

# Group into 4 macro categories
MACRO_CATEGORIES = {
    "防御底仓(Defense)": [
        "Defense_Quality",
        "Defense_Value",
        "Defense_LowVol",
        "Defense_LowVol_inv",
    ],
    "进攻Alpha(Alpha)": ["Alpha_Momentum"],
    "小盘SMB(SMB)": ["SMB_Size_inv"],
    "短线题材(Theme)": ["Theme_Sentiment", "Theme_MoneyFlow"],
}

# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════


def safe_zscore(s: pd.Series) -> pd.Series:
    mu = s.mean()
    std = s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / std).clip(-3, 3)


def build_category_scores(df: pd.DataFrame) -> dict[str, pd.Series]:
    """For each sub-category, compute a composite z-score per stock."""
    scores = {}
    for cat_name, cols in CATEGORY_MAP.items():
        invert = cat_name.endswith("_inv")
        available = [c for c in cols if c in df.columns]
        if not available:
            continue
        data = df[available].dropna(axis=1, how="all")
        if data.empty:
            continue
        z_list = []
        for col in data.columns:
            z = safe_zscore(data[col])
            if invert:
                z = -z
            z_list.append(z)
        if z_list:
            scores[cat_name] = pd.concat(z_list, axis=1).mean(axis=1)
    return scores


def macro_category_scores(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Aggregate sub-categories into 4 main categories."""
    result = {}
    for macro, subs in MACRO_CATEGORIES.items():
        avail = [scores[s] for s in subs if s in scores]
        if avail:
            result[macro] = pd.concat(avail, axis=1).mean(axis=1)
    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 1: Market Breadth (市场广度)
# ═══════════════════════════════════════════════════════════════


def analyze_breadth(df: pd.DataFrame) -> dict:
    ret_col = "roc20"
    if ret_col not in df.columns:
        return {"error": f"{ret_col} not available"}

    rets = df[ret_col].dropna()
    n_total = len(rets)
    n_up = (rets > 0).sum()
    n_down = (rets < 0).sum()

    # Decile returns
    decile_labels = [f"p{i * 10}" for i in range(1, 10)]
    deciles = {f"p{i * 10}": round(rets.quantile(i / 10), 2) for i in range(1, 10)}

    # Top/bottom decile dispersion
    if n_total >= 20:
        top = rets.quantile(0.9)
        bot = rets.quantile(0.1)
        dispersion = round(top - bot, 2)
    else:
        dispersion = 0.0

    pct_extreme_up = round((rets > 20).sum() / n_total * 100, 1) if n_total > 0 else 0
    pct_extreme_down = (
        round((rets < -20).sum() / n_total * 100, 1) if n_total > 0 else 0
    )

    return {
        "n_stocks": n_total,
        "advance_pct": round(n_up / n_total * 100, 1) if n_total > 0 else 0,
        "decline_pct": round(n_down / n_total * 100, 1) if n_total > 0 else 0,
        "adv_decline_ratio": round(n_up / n_down, 2) if n_down > 0 else float("inf"),
        "median_return": round(rets.median(), 2),
        "mean_return": round(rets.mean(), 2),
        "max_return": round(rets.max(), 2),
        "min_return": round(rets.min(), 2),
        "top10pct_avg": round(rets.quantile(0.9), 2),
        "bottom10pct_avg": round(rets.quantile(0.1), 2),
        "dispersion_90_10": dispersion,
        "extreme_up_pct": pct_extreme_up,
        "extreme_down_pct": pct_extreme_down,
    }


# ═══════════════════════════════════════════════════════════════
# DIMENSION 2: Market Regime (市场体制 — 趋势/震荡/极端)
# ═══════════════════════════════════════════════════════════════


def analyze_regime(df: pd.DataFrame) -> dict:
    result = {}
    for rc in ["roc20", "roc60"]:
        if rc not in df.columns:
            continue
        rets = df[rc].dropna()
        if len(rets) < 20:
            continue
        pct_pos = round((rets > 0).sum() / len(rets) * 100, 1)
        med_ret = round(rets.median(), 2)
        # Classification
        if pct_pos > 60 and med_ret > 0:
            trend = "STRONG_BULL"
        elif pct_pos > 55 and med_ret > 0:
            trend = "BULL"
        elif pct_pos < 40 and med_ret < 0:
            trend = "STRONG_BEAR"
        elif pct_pos < 45 and med_ret < 0:
            trend = "BEAR"
        else:
            trend = "SIDEWAYS"
        result[rc] = {"trend": trend, "pct_positive": pct_pos, "median_return": med_ret}
    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 3: Factor Rotation (因子轮动)
# ═══════════════════════════════════════════════════════════════


def analyze_factor_rotation(df: pd.DataFrame, scores: dict[str, pd.Series]) -> dict:
    """Top-decile excess return per category."""
    result = {}
    for cat, sc in scores.items():
        if sc.isna().all() or len(sc) < 20:
            continue
        # Align index
        common_idx = sc.dropna().index.intersection(df.index)
        if len(common_idx) < 20:
            continue
        sc_aligned = sc.loc[common_idx]
        threshold = sc_aligned.quantile(0.9)
        top_mask = sc_aligned >= threshold
        for rc in ["roc20"]:
            if rc not in df.columns:
                continue
            ret_aligned = df.loc[common_idx, rc]
            top_ret = ret_aligned[top_mask].mean()
            bot_ret = ret_aligned[~top_mask].mean()
            all_ret = ret_aligned.mean()
            result[f"{cat}_top10"] = round(top_ret, 2)
            result[f"{cat}_bot90"] = round(bot_ret, 2)
            result[f"{cat}_excess"] = round(top_ret - all_ret, 2)
    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 4: Concentration & Risk (集中度与风险)
# ═══════════════════════════════════════════════════════════════


def analyze_concentration(df: pd.DataFrame) -> dict:
    cap_col = [c for c in ["market_cap", "circulating_market_cap"] if c in df.columns]
    if not cap_col:
        return {"error": "No market cap data"}
    cap = df[cap_col[0]].dropna()
    if len(cap) == 0:
        return {"error": "Empty market cap"}

    cap_b = cap / 1e8  # Convert to 亿
    shares = cap / cap.sum()
    hhi = (shares**2).sum()
    top10 = cap.nlargest(10)
    top10_share = top10.sum() / cap.sum() * 100

    return {
        "top10_pct": round(top10_share, 1),
        "hhi_x10000": round(hhi * 10000, 1),
        "median_cap_b": round(cap_b.median(), 1),
        "mean_cap_b": round(cap_b.mean(), 1),
        "n_stocks": len(cap),
    }


# ═══════════════════════════════════════════════════════════════
# DIMENSION 5: Extreme Winners/Losers Profile (极端收益特征)
# ═══════════════════════════════════════════════════════════════


def analyze_extreme_profile(df: pd.DataFrame) -> dict:
    """Analyze characteristics of extreme winners vs losers."""
    ret_col = "roc20"
    if ret_col not in df.columns:
        return {}

    rets = df[ret_col].dropna()
    n = len(rets)
    if n < 100:
        return {}

    top5pct_idx = rets >= rets.quantile(0.95)
    bot5pct_idx = rets <= rets.quantile(0.05)
    top5pct = df.loc[top5pct_idx[top5pct_idx].index]
    bot5pct = df.loc[bot5pct_idx[bot5pct_idx].index]

    result = {
        "top5pct_n": len(top5pct),
        "bot5pct_n": len(bot5pct),
    }

    # Compare size characteristics
    for col in ["size", "market_cap"]:
        if col in df.columns:
            top_med = top5pct[col].median()
            bot_med = bot5pct[col].median()
            result[f"top5pct_{col}_med"] = round(top_med, 2)
            result[f"bot5pct_{col}_med"] = round(bot_med, 2)

    # Compare volatility
    for col in ["variance20", "beta"]:
        if col in df.columns:
            top_med = top5pct[col].median()
            bot_med = bot5pct[col].median()
            result[f"top5pct_{col}_med"] = round(top_med, 4)
            result[f"bot5pct_{col}_med"] = round(bot_med, 4)

    # Compare momentum
    if "momentum" in df.columns:
        result["top5pct_momentum_med"] = round(top5pct["momentum"].median(), 2)
        result["bot5pct_momentum_med"] = round(bot5pct["momentum"].median(), 2)

    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 6: Size/Market Cap Style (大小盘风格)
# ═══════════════════════════════════════════════════════════════


def analyze_size_style(df: pd.DataFrame) -> dict:
    """Large-cap vs small-cap return comparison."""
    ret_col = "roc20"
    size_col = "size"
    if ret_col not in df.columns or size_col not in df.columns:
        return {}

    size = df[size_col].dropna()
    ret = df.loc[size.index, ret_col]

    # Quintiles
    quintiles = pd.qcut(
        size, 5, labels=["Q1(tiny)", "Q2(small)", "Q3(mid)", "Q4(large)", "Q5(mega)"]
    )
    result = {}
    for q in ["Q1(tiny)", "Q5(mega)"]:
        mask = quintiles == q
        result[f"{q}_n"] = int(mask.sum())
        result[f"{q}_median_ret"] = round(ret[mask].median(), 2)
        result[f"{q}_mean_ret"] = round(ret[mask].mean(), 2)
        result[f"{q}_adv_pct"] = round((ret[mask] > 0).mean() * 100, 1)

    # Small - Large spread
    small_mask = quintiles == "Q1(tiny)"
    large_mask = quintiles == "Q5(mega)"
    if small_mask.any() and large_mask.any():
        spread = ret[small_mask].median() - ret[large_mask].median()
        result["small_large_spread"] = round(spread, 2)

    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 7: Value/Momentum Style (价值/动量风格)
# ═══════════════════════════════════════════════════════════════


def analyze_factor_style(df: pd.DataFrame) -> dict:
    """Style factor quintile returns."""
    result = {}
    for factor, label in [
        ("earnings_yield", "Value"),
        ("momentum", "Momentum"),
        ("beta", "LowBeta"),
        ("size", "Size"),
    ]:
        if factor not in df.columns:
            continue
        ret_col = "roc20"
        if ret_col not in df.columns:
            continue
        vals = df[factor].dropna()
        if len(vals) < 100:
            continue
        ret = df.loc[vals.index, ret_col]
        try:
            quintiles = pd.qcut(
                vals, 5, labels=["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]
            )
            q1_mask = quintiles == "Q1(low)"
            q5_mask = quintiles == "Q5(high)"
            result[f"{label}_Q1_ret"] = round(ret[q1_mask].median(), 2)
            result[f"{label}_Q5_ret"] = round(ret[q5_mask].median(), 2)
            result[f"{label}_Q5mQ1_spread"] = round(
                ret[q5_mask].median() - ret[q1_mask].median(), 2
            )
        except Exception:
            pass
    return result


# ═══════════════════════════════════════════════════════════════
# DIMENSION 8: Volatility Regime (波动率体制)
# ═══════════════════════════════════════════════════════════════


def analyze_vol_regime(df: pd.DataFrame) -> dict:
    """Cross-sectional volatility analysis."""
    result = {}
    for period in [20, 60]:
        col = f"variance{period}"
        if col in df.columns:
            vol = np.sqrt(df[col].dropna() / 100) * 100  # Rough % vol
            result[f"vol_{period}d_median"] = round(vol.median(), 1)
            result[f"vol_{period}d_q90"] = round(vol.quantile(0.9), 1)
            result[f"vol_{period}d_q10"] = round(vol.quantile(0.1), 1)
    for col in ["skewness20", "kurtosis20"]:
        # Check actual column name
        actual_col = [c for c in df.columns if c.lower() == col.lower()]
        if actual_col:
            c = actual_col[0]
            result[f"{col}_median"] = round(df[c].median(), 2)
    return result


# ═══════════════════════════════════════════════════════════════
# Main Analysis Pipeline
# ═══════════════════════════════════════════════════════════════


def load_factor_data(
    factor_dir: str, n_dates: int = 22
) -> list[tuple[str, pd.DataFrame]]:
    """Load factor files with proper filtering."""
    factor_dir = Path(factor_dir)
    factor_files = sorted(factor_dir.glob("factors_*.csv"))
    if not factor_files:
        logger.error(f"No factor files found in {factor_dir}")
        return []

    factor_files = factor_files[-n_dates:]
    dates = [f.stem.replace("factors_", "") for f in factor_files]
    logger.info(f"Loading {len(factor_files)} files: {dates[0]} → {dates[-1]}")

    loaded = []
    for fpath, date_str in zip(factor_files, dates, strict=False):
        try:
            df = pd.read_csv(fpath, low_memory=False)
            df.columns = [c.lower().strip() for c in df.columns]

            # ── Safe Filtering ──
            if "instrument" not in df.columns:
                logger.warning(f"{date_str}: no instrument column, skipping")
                continue
            df["instrument"] = df["instrument"].str.lower().str.strip()
            df.set_index("instrument", inplace=True)

            mask = pd.Series(True, index=df.index)
            # is_st: always safe to filter
            if "is_st" in df.columns:
                mask &= df["is_st"] != 1
            # is_suspended: only filter if data looks correct (< 50% suspended)
            if "is_suspended" in df.columns:
                suspended_pct = (df["is_suspended"] == 1).mean()
                if suspended_pct < 0.3:  # Reasonable suspension rate
                    mask &= df["is_suspended"] != 1
                elif suspended_pct < 0.5:
                    logger.warning(
                        f"{date_str}: {suspended_pct:.0%} suspended (borderline), still filtering"
                    )
                    mask &= df["is_suspended"] != 1
                else:
                    logger.warning(
                        f"{date_str}: {suspended_pct:.0%} suspended — data likely corrupted, "
                        f"skipping is_suspended filter"
                    )

            df = df[mask].copy()
            if df.empty:
                logger.warning(f"{date_str}: no stocks after filtering")
                continue

            # Convert numeric columns
            for col in df.columns:
                if col not in ["instrument"] and df[col].dtype == object:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            loaded.append((date_str, df))
        except Exception as e:
            logger.warning(f"Failed to load {fpath}: {e}")
            continue

    return loaded


def analyze_date(df: pd.DataFrame) -> dict:
    """Run all analysis dimensions for a single date."""
    sub_scores = build_category_scores(df)
    macro_scores = macro_category_scores(sub_scores)

    row = {}
    # 1. Breadth
    for k, v in analyze_breadth(df).items():
        row[f"breadth_{k}"] = v
    # 2. Regime
    for k, v in analyze_regime(df).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f"regime_{k}_{kk}"] = vv
    # 3. Factor Rotation
    for k, v in analyze_factor_rotation(df, macro_scores).items():
        row[f"rotation_{k}"] = v
    # 4. Concentration
    for k, v in analyze_concentration(df).items():
        row[f"concentration_{k}"] = v
    # 5. Extreme Profile
    for k, v in analyze_extreme_profile(df).items():
        row[f"extreme_{k}"] = v
    # 6. Size Style
    for k, v in analyze_size_style(df).items():
        row[f"stylesize_{k}"] = v
    # 7. Factor Style
    for k, v in analyze_factor_style(df).items():
        row[f"stylefactor_{k}"] = v
    # 8. Vol Regime
    for k, v in analyze_vol_regime(df).items():
        row[f"volregime_{k}"] = v

    # Category scores
    for cat, score in macro_scores.items():
        row[f"cat_{cat}_median"] = round(score.median(), 4)
        row[f"cat_{cat}_mean"] = round(score.mean(), 4)
        row[f"cat_{cat}_std"] = round(score.std(), 4)
        row[f"cat_{cat}_top10_avg"] = round(
            score.nlargest(max(1, int(len(score) * 0.1))).mean(), 4
        )

    return row, macro_scores


def analyze_market(
    factor_dir: str = "data_cache/ml_data/factors_all/2026",
    n_dates: int = 22,
    output_dir: str = "data_cache/temp/evaluation/market_analysis",
    verbose: bool = False,
) -> pd.DataFrame:
    """Main entry point."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    loaded = load_factor_data(factor_dir, n_dates)
    if not loaded:
        logger.error("No data loaded.")
        return pd.DataFrame()

    all_rows = []
    for date_str, df in loaded:
        row, macro_scores = analyze_date(df)
        row["date"] = date_str
        all_rows.append(row)

        # Save per-stock category scores
        cat_df = pd.DataFrame(macro_scores)
        cat_df.to_csv(out_path / f"scores_{date_str}.csv")

    summary = pd.DataFrame(all_rows).sort_values("date")
    summary.to_csv(out_path / "market_analysis_summary.csv", index=False)
    logger.info(f"Saved summary to {out_path / 'market_analysis_summary.csv'}")
    return summary


# ═══════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════

TREND_LABELS = {
    "STRONG_BULL": "强牛",
    "BULL": "牛市",
    "SIDEWAYS": "震荡",
    "BEAR": "熊市",
    "STRONG_BEAR": "强熊",
}


def print_report(summary: pd.DataFrame):
    if summary.empty:
        print("No data available.")
        return

    print("\n" + "=" * 88)
    print("  综合市场分析报告 v2 — 四大分类 × 八维市场分析")
    print("=" * 88)
    print(f"  分析周期: {summary['date'].iloc[0]} → {summary['date'].iloc[-1]}")
    print(f"  交易日数: {len(summary)}")
    print()

    # ── 1. Market Breadth ──
    print("─" * 88)
    print("一、市场广度 (Market Breadth)")
    print("─" * 88)
    if "breadth_advance_pct" in summary.columns:
        cols_1 = [
            "date",
            "breadth_n_stocks",
            "breadth_advance_pct",
            "breadth_decline_pct",
            "breadth_adv_decline_ratio",
            "breadth_median_return",
            "breadth_max_return",
            "breadth_bottom10pct_avg",
            "breadth_top10pct_avg",
        ]
        hdr = "  ".join(
            f"{c:>10}" if i > 0 else f"{c:<10}"
            for i, c in enumerate(
                [
                    "日期",
                    "股票数",
                    "上涨%",
                    "下跌%",
                    "涨跌比",
                    "中位收益",
                    "最大收益",
                    "底部10%",
                    "顶部10%",
                ]
            )
        )
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            vals = [str(row.get(c, "")) for c in cols_1]
            print(
                "  "
                + "  ".join(
                    f"{v:>10}" if i > 0 else f"{v:<10}" for i, v in enumerate(vals)
                )
            )
    print()

    # ── 2. Market Regime ──
    print("─" * 88)
    print("二、市场体制 (Market Regime)")
    print("─" * 88)
    if "regime_roc20_trend" in summary.columns:
        for _, row in summary.iterrows():
            trend = row.get("regime_roc20_trend", "N/A")
            label = TREND_LABELS.get(trend, trend)
            pct = row.get("regime_roc20_pct_positive", 0)
            med = row.get("regime_roc20_median_return", 0)
            trend60 = row.get("regime_roc60_trend", "N/A")
            label60 = TREND_LABELS.get(trend60, trend60)
            med60 = row.get("regime_roc60_median_return", 0)
            print(
                f"  {row['date']}: {label:<4} | 上涨{pct:>5.1f}% | 20日中位{med:>6.2f}% | "
                f"60日中位{med60:>6.2f}% (体制={label60})"
            )
    print()

    # ── 3. Category Scores ──
    print("─" * 88)
    print("三、四大组合类别得分 (Cross-sectional Z-Score 中位数)")
    print("─" * 88)
    cat_names = [
        "防御底仓(Defense)",
        "进攻Alpha(Alpha)",
        "小盘SMB(SMB)",
        "短线题材(Theme)",
    ]
    cat_cols = [f"cat_{c}_median" for c in cat_names]
    avail_cols = [c for c in cat_cols if c in summary.columns]
    if avail_cols:
        labels = [c.replace("cat_", "").replace("_median", "") for c in avail_cols]
        hdr = "  " + "  ".join(f"{l:>20}" for l in ["日期", *labels])
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in avail_cols:
                val = row.get(c, 0)
                parts.append(f"{val:>20.4f}")
            print("  " + "".join(parts))
    print()

    # ── 4. Factor Rotation ──
    print("─" * 88)
    print("四、因子轮动 (Top10%超额收益 vs 全市场)")
    print("─" * 88)
    rot_cols = sorted(
        [c for c in summary.columns if "rotation_" in c and "_excess" in c]
    )
    if rot_cols:
        hdr = "  " + "  ".join(
            f"{c.replace('rotation_', '').replace('_excess', ''):>20}"
            for c in ["日期", *rot_cols]
        )
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in rot_cols:
                val = row.get(c, 0)
                if val != 0:
                    parts.append(f"{'':>4}{val:+.2f}%{'':>10}")
                else:
                    parts.append(f"{'':>20}")
            print("  " + "".join(parts))
        print()
        # Show best & worst per date
        print("  每期最强/最弱因子:")
        for _, row in summary.iterrows():
            categories = {}
            for c in rot_cols:
                cat = (
                    c.replace("rotation_", "")
                    .replace("_excess", "")
                    .replace("_top10", "")
                )
                val = row.get(c, 0)
                if val != 0:
                    categories[cat] = val
            if categories:
                best = max(categories, key=categories.get)
                worst = min(categories, key=categories.get)
                print(
                    f"  {row['date']}: 最强={best}({categories[best]:+.1f}%)  最弱={worst}({categories[worst]:+.1f}%)"
                )
    else:
        print("  (无因子轮动数据)")
    print()

    # ── 5. Concentration ──
    print("─" * 88)
    print("五、集中度与风险")
    print("─" * 88)
    if "concentration_top10_pct" in summary.columns:
        first = summary.iloc[0]
        last = summary.iloc[-1]
        print(f"  {'指标':<30} {'周期初':>12} {'最新':>12} {'变化':>12}")
        print(f"  {'-' * 30} {'-' * 12} {'-' * 12} {'-' * 12}")
        for label, col in [
            ("Top10集中度%", "concentration_top10_pct"),
            ("HHI(×10000)", "concentration_hhi_x10000"),
            ("市值中位数(亿)", "concentration_median_cap_b"),
        ]:
            if col in summary.columns:
                change = last.get(col, 0) - first.get(col, 0)
                sign = "+" if change > 0 else ""
                print(
                    f"  {label:<30} {first.get(col, 'N/A'):>12} {last.get(col, 'N/A'):>12} "
                    f"{sign}{change:.1f}{'':>8}"
                )
    print()

    # ── 6. Extreme Profile ──
    print("─" * 88)
    print("六、极端收益分析 (Top5% vs Bottom5%)")
    print("─" * 88)
    if "extreme_top5pct_n" in summary.columns:
        last = summary.iloc[-1]
        for attr, label in [
            ("size_med", "市值因子(size)"),
            ("market_cap_med", "总市值"),
            ("variance20_med", "20日波动率"),
            ("beta_med", "Beta"),
            ("momentum_med", "动量"),
        ]:
            top_key = f"extreme_top5pct_{attr}"
            bot_key = f"extreme_bot5pct_{attr}"
            if top_key in summary.columns and bot_key in summary.columns:
                t_val = last.get(top_key, "N/A")
                b_val = last.get(bot_key, "N/A")
                print(f"  {label:<20}: 赢家={t_val!s:>10}  输家={b_val!s:>10}")
    print()

    # ── 7. Size Style ──
    print("─" * 88)
    print("七、大小盘风格 (Micro vs Mega)")
    print("─" * 88)
    if "stylesize_Q1(tiny)_median_ret" in summary.columns:
        hdr = f"  {'日期':<10} {'小盘中位%':>10} {'大盘中位%':>10} {'小盘上涨%':>10} {'大小盘差':>10}"
        print(hdr)
        print(f"  {'-' * 50}")
        for _, row in summary.iterrows():
            small = row.get("stylesize_Q1(tiny)_median_ret", 0)
            large = row.get("stylesize_Q5(mega)_median_ret", 0)
            spread = row.get("stylesize_small_large_spread", 0)
            small_adv = row.get("stylesize_Q1(tiny)_adv_pct", 0)
            print(
                f"  {row['date']:<10} {small:>10.2f}% {large:>10.2f}% {small_adv:>10.1f}% {spread:>10.2f}%"
            )
    print()

    # ── 8. Style Factor Spread ──
    print("─" * 88)
    print("八、风格因子溢价 (Q5-Q1 Spread)")
    print("─" * 88)
    factor_cols = [c for c in summary.columns if "stylefactor_" in c and "_spread" in c]
    if factor_cols:
        hdr = "  " + "  ".join(
            f"{c.replace('stylefactor_', '').replace('_Q5mQ1_spread', ''):>14}"
            for c in ["日期", *factor_cols]
        )
        print(f"  {hdr}")
        print(f"  {'-' * 60}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in factor_cols:
                val = row.get(c, 0)
                parts.append(f"{val:>+14.2f}")
            print("  " + "".join(parts))
        print()
        # Interpretation
        last = summary.iloc[-1]
        for c in factor_cols:
            label = c.replace("stylefactor_", "").replace("_Q5mQ1_spread", "")
            val = last.get(c, 0)
            if val > 0:
                print(f"  {label}: Q5跑赢Q1 {val:+.2f}% (做多信号)")
            elif val < 0:
                print(f"  {label}: Q1跑赢Q5 {abs(val):.2f}% (做空/反转信号)")
    print()

    # ── 9. Vol Regime ──
    print("─" * 88)
    print("九、波动率体制")
    print("─" * 88)
    if "volregime_vol_20d_median" in summary.columns:
        for _, row in summary.iterrows():
            v20 = row.get("volregime_vol_20d_median", 0)
            v60 = row.get("volregime_vol_60d_median", 0)
            skew = row.get("volregime_skewness20_median", 0)
            kurt = row.get("volregime_kurtosis20_median", 0)
            print(
                f"  {row['date']}: 20dVol={v20:.1f}%  60dVol={v60:.1f}%  "
                f"Skew={skew:.2f}  Kurt={kurt:.2f}"
            )
    print()

    # ── Summary ──
    print("=" * 88)
    print("十、综合判断")
    print("=" * 88)

    last = summary.iloc[-1]
    first = summary.iloc[0]
    regime_label = TREND_LABELS.get(last.get("regime_roc20_trend", ""), "未知")
    regime60_label = TREND_LABELS.get(last.get("regime_roc60_trend", ""), "未知")

    print(f"  市场周期定位: {regime_label}(20日) / {regime60_label}(60日)")
    print(
        f"  上涨占比: {last.get('breadth_advance_pct', 0):.1f}% (改善='+' / 恶化='-')"
    )
    if "breadth_advance_pct" in summary.columns:
        change = last["breadth_advance_pct"] - first["breadth_advance_pct"]
        print(f"  周期内广度变化: {change:+.1f}%")

    # Category strength
    cat_vals = {}
    for c in summary.columns:
        if c.startswith("cat_") and c.endswith("_median"):
            cat = c.replace("cat_", "").replace("_median", "")
            cat_vals[cat] = last.get(c, 0)
    if cat_vals:
        strongest = max(cat_vals, key=cat_vals.get)
        weakest = min(cat_vals, key=cat_vals.get)
        print(f"  最强组合: {strongest} (z={cat_vals[strongest]:.3f})")
        print(f"  最弱组合: {weakest} (z={cat_vals[weakest]:.3f})")

    # Extreme market profile
    if (
        "breadth_top10pct_avg" in summary.columns
        and "breadth_bottom10pct_avg" in summary.columns
    ):
        top10 = last.get("breadth_top10pct_avg", 0)
        bot10 = last.get("breadth_bottom10pct_avg", 0)
        print(f"  市场结构: 头部10%收益={top10:+.2f}%  底部10%收益={bot10:+.2f}%")
        spread = top10 - bot10
        print(f"  市场分化度(90/10分位差): {spread:.1f}%")
        if spread > 50:
            print("  ⚠️ 极端分化 — 头部和尾部收益差距巨大，市场极度分裂")
        elif spread > 30:
            print("  ⚠️ 高度分化 — 结构性行情明显")
        else:
            print("  正常分化区间")

    # Size style
    if "stylesize_small_large_spread" in summary.columns:
        spread = last.get("stylesize_small_large_spread", 0)
        if spread > 0:
            print(f"  小盘vs大盘: 小盘跑赢 {spread:+.2f}%")
        else:
            print(f"  小盘vs大盘: 大盘跑赢 {abs(spread):.2f}%")

    # Final verdict
    print()
    adv_pct = last.get("breadth_advance_pct", 0)
    if regime_label in ("强牛", "牛市") and adv_pct > 50:
        print("  🟢 综合信号: 积极做多")
    elif regime_label in ("强熊", "熊市") and adv_pct < 30:
        print("  🔴 综合信号: 防御为主")
    elif regime_label in ("强熊", "熊市") and adv_pct >= 30:
        print("  🟡 综合信号: 结构性机会 (关注极端分化中的强势板块)")
    else:
        print("  🟡 综合信号: 震荡市中精选个股")

    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(description="Market Analysis v2")
    parser.add_argument("--weeks", type=int, default=4, help="分析周数")
    parser.add_argument("--start", type=str, help="起始日期 (YYYYMMDD)")
    parser.add_argument("--end", type=str, help="结束日期 (YYYYMMDD)")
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

    n_dates = args.weeks * 5 if args.weeks else 60  # default ~3 months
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
    print(
        f"\n详细数据: {Path(args.output_dir).resolve() / 'market_analysis_summary.csv'}"
    )


if __name__ == "__main__":
    main()
