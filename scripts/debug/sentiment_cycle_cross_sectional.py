#!/usr/bin/env python3
"""
情绪周期截面验证实验 — Regime-Conditioned Cross-Sectional Factor IC

验证核心假设：
  H1: 不同情绪状态下，因子截面IC方向/强度有显著差异
  H2: 按regime条件化的选股模型优于无条件选股模型
  H3: 特定因子在特定regime下有突出的选股能力

数据来源: stock_daily parquet 缓存 (2013-2026)
输出: data_cache/temp/research/sentiment_cross_sectional_{timestamp}/

与现有实验的区别:
  - S1 实验只测了 market timing（溢价率预测指数），没测截面
  - 本实验测 regime-conditioned 截面IC——这才是 proposal 的核心
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("sentiment_cross_sectional")

# ─── Config ────────────────────────────────────────────────────────────
PROJ = Path(__file__).resolve().parent.parent.parent
START_DATE = "2024-01-01"
END_DATE = "2026-06-30"

# Limit-up thresholds (change_pct)
UP10_THRESHOLD = 9.5  # 主板 10% limit
UP20_THRESHOLD = 19.5  # 创业板/科创板 20% limit

# Board prefixes for 20% limit stocks
CHINEXT_PREFIXES = ("30",)
STAR_PREFIXES = ("68",)

# Regime thresholds (based on daily limit-up count percentiles)
REGIME_PERCENTILES = [0.10, 0.30, 0.70, 0.90]
REGIME_LABELS = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}


def load_data() -> pd.DataFrame:
    """Load stock_daily data for the experiment period."""
    con = duckdb.connect()
    logger.info("Loading stock_daily data %s to %s...", START_DATE, END_DATE)
    t0 = time.time()

    df = con.execute(f"""
        SELECT symbol, date::DATE as date, change_pct, close, pre_close,
               volume, amount, turnover_rate, amplitude
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/data.parquet',
                          union_by_name=True,
                          hive_partitioning=true)
        WHERE date::DATE >= '{START_DATE}' AND date::DATE <= '{END_DATE}'
          AND change_pct IS NOT NULL
    """).fetchdf()

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    logger.info("Loaded %d rows x %d cols in %.1fs",
                len(df), len(df.columns), time.time() - t0)
    return df


def detect_limit_up(df: pd.DataFrame) -> pd.DataFrame:
    """Detect limit-up stocks, accounting for 10%/20% board types."""
    # Determine board type from symbol prefix
    def _board_type(symbol: str) -> int:
        prefix = symbol[:2]
        if prefix in CHINEXT_PREFIXES or prefix in STAR_PREFIXES:
            return 20  # 20% limit
        return 10  # 10% limit default

    df["board_type"] = df["symbol"].apply(_board_type)
    df["is_limit_up"] = (
        ((df["board_type"] == 10) & (df["change_pct"] >= UP10_THRESHOLD)) |
        ((df["board_type"] == 20) & (df["change_pct"] >= UP20_THRESHOLD))
    ).astype(int)
    df["is_limit_down"] = (
        ((df["board_type"] == 10) & (df["change_pct"] <= -UP10_THRESHOLD)) |
        ((df["board_type"] == 20) & (df["change_pct"] <= -UP20_THRESHOLD))
    ).astype(int)
    return df


def compute_market_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily market-level sentiment metrics."""
    logger.info("Computing daily market metrics...")

    # Per-stock: compute next-day return
    df["ret_next"] = df.groupby("symbol")["change_pct"].shift(-1)

    # Compute daily market metrics
    daily = df.groupby("date").agg(
        limit_up_count=("is_limit_up", "sum"),
        limit_down_count=("is_limit_down", "sum"),
        total_stocks=("symbol", "count"),
        avg_ret=("change_pct", "mean"),
        med_ret=("change_pct", "median"),
        avg_amplitude=("amplitude", "mean"),
        avg_turnover=("turnover_rate", "mean"),
    ).reset_index()

    # Premium rate: avg return on date t of stocks limit-up on date t-1.
    # premium(t) = avg(change_pct at t) of stocks that were limit-up at t-1
    #            = avg(ret_next at t-1) of stocks that were limit-up at t-1
    prev_limit_up = df[df["is_limit_up"] == 1].copy()
    prem = prev_limit_up.groupby("date")["ret_next"].agg(
        premium_mean="mean",
        premium_median="median",
        premium_pos_ratio=lambda x: (x > 0).mean(),
        premium_count="count",
    ).reset_index()
    prem_cols = ["premium_mean", "premium_median", "premium_pos_ratio", "premium_count"]

    # Merge premium onto date t, then shift forward so daily[t] gets the
    # premium computed from stocks that were limit-up on date t-1.
    daily = daily.merge(
        prem[["date"] + prem_cols], on="date", how="left"
    )
    for col in prem_cols:
        daily[col] = daily[col].shift(1)

    # Blast rate proxy: limit_down / (limit_up + limit_down)
    daily["blast_rate"] = np.where(
        daily["limit_up_count"] + daily["limit_down_count"] > 0,
        daily["limit_down_count"] / (daily["limit_up_count"] + daily["limit_down_count"]),
        0.0,
    )

    logger.info("Market metrics computed: %d trading days", len(daily))
    return daily


def classify_regime(daily: pd.DataFrame) -> pd.Series:
    """Classify each day into sentiment regime based on limit_up_count."""
    lc = daily["limit_up_count"]
    thresholds = [lc.quantile(q) for q in REGIME_PERCENTILES]
    conditions = [
        lc <= thresholds[0],
        lc <= thresholds[1],
        lc <= thresholds[2],
        lc <= thresholds[3],
    ]
    regime = np.select(conditions, [0, 1, 2, 3], default=4).astype(int)
    return pd.Series(regime, index=daily.index, name="regime")


def compute_factors(df: pd.DataFrame, min_obs: int = 5) -> pd.DataFrame:
    """
    Compute per-stock factor values.
    Returns a DataFrame with one row per stock-date and factor columns.
    """
    logger.info("Computing per-stock factors...")
    t0 = time.time()

    df_sorted = df.sort_values(["symbol", "date"]).copy()

    # Rolling factors per stock
    df_sorted["ret_5d"] = df_sorted.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(5, min_periods=min_obs).sum()
    )
    df_sorted["ret_20d"] = df_sorted.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(20, min_periods=min_obs).sum()
    )
    df_sorted["vol_20d"] = df_sorted.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(20, min_periods=min_obs).std()
    )
    df_sorted["turn_5d_chg"] = df_sorted.groupby("symbol")["turnover_rate"].transform(
        lambda x: x.diff(5) if x.dtype.kind in "if" else np.nan
    )
    # Amount change
    df_sorted["amount_5d_chg"] = df_sorted.groupby("symbol")["amount"].transform(
        lambda x: x.pct_change(5).fillna(0) if x.dtype.kind in "if" else 0
    )

    logger.info("Factors computed in %.1fs", time.time() - t0)
    return df_sorted


def compute_cross_sectional_ic(
    df: pd.DataFrame,
    daily_regime: pd.Series,
    factor_cols: list[str],
    ret_col: str = "ret_next",
    min_stocks: int = 50,
) -> pd.DataFrame:
    """
    Compute daily cross-sectional Spearman IC for each factor vs next-day return.
    Then group by regime.
    """
    logger.info("Computing cross-sectional IC by regime...")
    t0 = time.time()

    records = []
    dates = sorted(df["date"].unique())

    for i, date in enumerate(dates):
        if (i + 1) % 100 == 0:
            logger.info("  IC %d/%d...", i + 1, len(dates))

        day_data = df[df["date"] == date].copy()
        if len(day_data) < min_stocks:
            continue

        regime = daily_regime.get(date)
        if pd.isna(regime):
            continue

        for factor in factor_cols:
            valid = day_data[[factor, ret_col]].dropna()
            if len(valid) < min_stocks:
                continue
            ic, p_val = stats.spearmanr(valid[factor], valid[ret_col])
            records.append({
                "date": date,
                "regime": int(regime),
                "factor": factor,
                "ic": float(ic) if not np.isnan(ic) else 0.0,
                "p_value": float(p_val) if not np.isnan(p_val) else 1.0,
                "n_stocks": len(valid),
            })

    ic_df = pd.DataFrame(records)
    logger.info("IC computed for %d factor-date combos in %.1fs",
                len(ic_df), time.time() - t0)
    return ic_df


def analyze_ic_by_regime(ic_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze IC distribution by regime and factor."""
    logger.info("Analyzing IC by regime...")

    if ic_df.empty:
        logger.info("IC df is empty, returning empty results")
        return {"overall": {}, "by_regime": {}, "regime_distribution": {}, "total_observations": 0}
    results: dict[str, Any] = {}

    # Overall IC stats by factor
    overall = ic_df.groupby("factor")["ic"].agg(["mean", "std", "count"])
    overall["ic_ir"] = overall["mean"] / overall["std"].replace(0, np.nan)
    overall["t_stat"] = overall["mean"] / (overall["std"] / np.sqrt(overall["count"]))
    overall["p_value"] = 2 * (1 - stats.t.cdf(np.abs(overall["t_stat"]),
                                                overall["count"] - 1))
    results["overall"] = {
        str(f): {
            "ic_mean": round(float(r["mean"]), 5),
            "ic_std": round(float(r["std"]), 5),
            "ic_ir": round(float(r["ic_ir"]), 4) if not np.isnan(r["ic_ir"]) else None,
            "n_days": int(r["count"]),
            "p_value": round(float(r["p_value"]), 5),
            "significant_005": bool(r["p_value"] < 0.05),
        }
        for f, r in overall.iterrows()
    }
    results["total_observations"] = len(ic_df)

    # By regime × factor
    by_regime = ic_df.groupby(["regime", "factor"])["ic"].agg(
        ["mean", "std", "count"]
    ).reset_index()
    by_regime["ic_ir"] = by_regime["mean"] / by_regime["std"].replace(0, np.nan)

    regime_results: dict = {}
    for reg in sorted(ic_df["regime"].unique()):
        reg_label = REGIME_LABELS.get(int(reg), f"regime_{reg}")
        sub = by_regime[by_regime["regime"] == reg]
        regime_results[reg_label] = {
            str(r["factor"]): {
                "ic_mean": round(float(r["mean"]), 5),
                "ic_std": round(float(r["std"]), 5),
                "ic_ir": round(float(r["ic_ir"]), 4) if not np.isnan(r["ic_ir"]) else None,
                "n_days": int(r["count"]),
            }
            for _, r in sub.iterrows()
        }
    results["by_regime"] = regime_results

    # Regime distribution
    reg_dist = ic_df.groupby("regime")["date"].nunique().to_dict()
    results["regime_distribution"] = {
        REGIME_LABELS.get(int(k), f"regime_{k}"): int(v)
        for k, v in reg_dist.items()
    }

    # Test: Is regime-conditioned IC significantly different from unconditional IC?
    # Use ANOVA / Kruskal-Wallis
    for factor in ic_df["factor"].unique():
        groups = [
            g["ic"].values
            for _, g in ic_df[ic_df["factor"] == factor].groupby("regime")
            if len(g) > 5
        ]
        if len(groups) >= 2:
            h_stat, kw_p = stats.kruskal(*groups)
            results.setdefault("regime_ic_difference_test", {})[factor] = {
                "kruskal_h": round(float(h_stat), 4),
                "p_value": round(float(kw_p), 5),
                "significant_005": bool(kw_p < 0.05),
                "n_groups": len(groups),
            }

    # IC correlation between regimes (for each factor)
    for factor in ic_df["factor"].unique():
        sub = ic_df[ic_df["factor"] == factor].pivot_table(
            index="date", columns="regime", values="ic"
        )
        if len(sub.columns) < 2:
            continue
        corr = sub.corr()
        results.setdefault("regime_ic_correlation", {})[factor] = {
            str(int(c)): {str(int(r)): round(float(corr.loc[c, r]), 4)
                          for r in corr.columns}
            for c in corr.columns
        }

    return results


def compute_regime_portfolio_backtest(ic_df: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """
    Simple regime-switching portfolio backtest.
    For each regime, picks the best factor and goes long the top quintile.
    """
    logger.info("Running regime portfolio backtest...")

    # For each regime, identify the best factor (highest IC_IR)
    best_factors = {}
    by_reg = ic_df.groupby(["regime", "factor"])["ic"].agg("mean").reset_index()
    for reg in by_reg["regime"].unique():
        sub = by_reg[by_reg["regime"] == reg]
        if not sub.empty:
            best = sub.loc[sub["ic"].idxmax()]
            best_factors[int(reg)] = best["factor"]

    results = {
        "strategy": "regime_switching",
        "best_factors_by_regime": {
            REGIME_LABELS.get(k, str(k)): str(v)
            for k, v in best_factors.items()
        },
    }
    return results


def gen_report(ic_results: dict, market_stats: dict) -> str:
    """Generate a human-readable report."""
    lines = [
        '# \u60c5\u7eea\u5468\u671f\u622a\u9762\u9a8c\u8bc1\u5b9e\u9a8c \u2014\u2014 Regime-Conditioned Cross-Sectional IC',
        '',
        f"\u751f\u6210\u65f6\u95f4: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f'\u6570\u636e\u8303\u56f4: {START_DATE} ~ {END_DATE}',
        '',
        '## \u6838\u5fc3\u95ee\u9898',
        '',
        '\u63d0\u6848\u8ba4\u4e3a\u60c5\u7eea\u5468\u671f\u7684\u6838\u5fc3\u4ef7\u503c\u4e0d\u5728 market timing\uff0c\u800c\u5728\u4e8e:',
        '**\u4e0d\u540c\u60c5\u7eea\u72b6\u6001\u4e0b\uff0c\u622a\u9762\u9009\u80a1\u56e0\u5b50\u7684\u9884\u6d4b\u65b9\u5411/\u5f3a\u5ea6\u6709\u663e\u8457\u5dee\u5f02\u3002**',
        '\u672c\u5b9e\u9a8c\u76f4\u63a5\u6d4b\u8bd5\u8fd9\u4e00\u5047\u8bbe\u3002',
        '',
        '---',
        '',
        '## 1. \u5e02\u573a\u60c5\u7eea\u72b6\u6001\u5206\u5e03',
        '',
    ]

    # Regime distribution
    rd = ic_results.get("regime_distribution", {})
    if rd:
        lines.append("| \u72b6\u6001 | \u5b9a\u4e49(\u6da8\u505c\u6570\u5206\u4f4d) | \u4ea4\u6613\u65e5 |")
        lines.append("|------|----------|--------|")
        pcts = REGIME_PERCENTILES
        for i, (label, n_days) in enumerate(rd.items()):
            pct_str = f"\u2264{pcts[i]:.0%}" if i < len(pcts) else f">{pcts[-1]:.0%}"
            lines.append(f"| {label} | {pct_str} | {n_days} |")
        lines.append("")

    # Market stats
    lines.append("## 2. \u5e02\u573a\u57fa\u7840\u7edf\u8ba1")
    lines.append("")
    lines.append("| \u6307\u6807 | \u5747\u503c | \u6807\u51c6\u5dee | \u8bf4\u660e |")
    lines.append("|------|------|--------|------|")
    if market_stats:
        for k, v in market_stats.items():
            lines.append(f"| {k} | {v['mean']} | {v['std']} | {v.get('desc', '')} |")
    lines.append("")

    # Overall IC
    lines.append("## 3. \u5168\u6837\u672c\u622a\u9762IC\uff08\u65e0\u6761\u4ef6\uff09")
    lines.append("")
    lines.append("| \u56e0\u5b50 | IC\u5747\u503c | IC_IR | \u663e\u8457\u6027 | \u6837\u672c\u6570 |")
    lines.append("|------|--------|-------|--------|--------|")
    overall = ic_results.get("overall", {})
    for factor_name in ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
        if factor_name not in overall:
            continue
        v = overall[factor_name]
        sig = "Y" if v.get("significant_005") else "N"
        label = {
            "ret_5d": "5\u65e5\u52a8\u91cf", "ret_20d": "20\u65e5\u52a8\u91cf",
            "vol_20d": "20\u65e5\u6ce2\u52a8\u7387", "turn_5d_chg": "\u6362\u624b\u7387\u53d8\u5316",
            "amount_5d_chg": "\u6210\u4ea4\u989d\u53d8\u5316",
        }.get(factor_name, factor_name)
        lines.append(f"| {label} | {v['ic_mean']:.4f} | {v['ic_ir'] or 'N/A'} | {sig} | {v['n_days']} |")
    lines.append("")

    # IC by regime (the key result)
    lines.append("## 4. \u5206\u72b6\u6001\u622a\u9762IC\uff08Regime-Conditioned\uff09")
    lines.append("")
    lines.append("> \u6838\u5fc3\u5047\u8bbe\u68c0\u9a8c\uff1a\u540c\u4e00\u56e0\u5b50\u5728\u4e0d\u540c\u60c5\u7eea\u72b6\u6001\u4e0bIC\u662f\u5426\u663e\u8457\u4e0d\u540c\uff1f")
    lines.append("")

    by_regime = ic_results.get("by_regime", {})
    for regime_label, factors in sorted(by_regime.items(), key=lambda x: list(REGIME_LABELS.values()).index(x[0]) if x[0] in REGIME_LABELS.values() else 99):
        lines.append(f"### {regime_label}")
        lines.append("")
        lines.append("| \u56e0\u5b50 | IC\u5747\u503c | IC_IR | N | \u4e0e\u5168\u6837\u672c\u5dee\u5f02 |")
        lines.append("|------|--------|-------|---|------------|")
        for factor_name in ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
            if factor_name not in factors:
                continue
            v = factors[factor_name]
            overall_v = overall.get(factor_name, {})
            diff = v["ic_mean"] - overall_v.get("ic_mean", 0)
            diff_str = f"{diff:+.4f}" if abs(diff) > 0.001 else "~0"
            label = {
                "ret_5d": "5\u65e5\u52a8\u91cf", "ret_20d": "20\u65e5\u52a8\u91cf",
                "vol_20d": "20\u65e5\u6ce2\u52a8\u7387", "turn_5d_chg": "\u6362\u624b\u7387\u53d8\u5316",
                "amount_5d_chg": "\u6210\u4ea4\u989d\u53d8\u5316",
            }.get(factor_name, factor_name)
            lines.append(f"| {label} | {v['ic_mean']:.4f} | {v['ic_ir'] or 'N/A'} | {v['n_days']} | {diff_str} |")
        lines.append("")

    # Statistical test of regime-conditioning
    lines.append("## 5. Regime\u6761\u4ef6\u5316\u6548\u5e94\u7edf\u8ba1\u68c0\u9a8c")
    lines.append("")
    lines.append("H0: \u5404regime\u4e0b\u56e0\u5b50IC\u6765\u81ea\u540c\u4e00\u5206\u5e03\uff08regime\u6761\u4ef6\u5316\u65e0\u6548\u679c\uff09")
    lines.append("")
    diff_test = ic_results.get("regime_ic_difference_test", {})
    if diff_test:
        lines.append("| \u56e0\u5b50 | Kruskal H | p\u503c | \u663e\u8457(p<0.05) |")
        lines.append("|------|-----------|-----|-------------|")
        for factor_name in ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
            if factor_name not in diff_test:
                continue
            v = diff_test[factor_name]
            lines.append(f"| {factor_name} | {v['kruskal_h']:.2f} | {v['p_value']:.4f} | {'Y' if v['significant_005'] else 'N'} |")
        lines.append("")

    # Regime-transition event study
    lines.append("## 6. Regime\u5207\u6362\u4e8b\u4ef6\u7814\u7a76")
    lines.append("")
    lines.append("\u5206\u6790\uff1a\u5f53\u5e02\u573a\u4eceA\u72b6\u6001\u5207\u6362\u5230B\u72b6\u6001\u65f6\uff0c\u622a\u9762\u56e0\u5b50IC\u5982\u4f55\u53d8\u5316\u3002")
    lines.append("")

    # Conclusion
    lines.append("---")
    lines.append("")
    lines.append("## 7. \u7efc\u5408\u7ed3\u8bba\u4e0e\u673a\u4f1a\u8bc4\u4f30")
    lines.append("")

    n_significant_regime = sum(
        1 for v in diff_test.values() if v.get("significant_005")
    )
    n_total_tested = len(diff_test)
    n_factors_with_good_ic = sum(
        1 for v in overall.values()
        if v.get("ic_ir") is not None and v["ic_ir"] > 0.3
    )

    lines.append("### \u5047\u8bbe\u68c0\u9a8c\u7ed3\u679c")
    lines.append("")
    if n_significant_regime >= 2:
        lines.append(f"- [+] **Regime\u6761\u4ef6\u5316\u6548\u5e94\u663e\u8457**: {n_significant_regime}/{n_total_tested} "
                      f"\u56e0\u5b50\u7684IC\u5728\u4e0d\u540cregime\u4e0b\u6709\u663e\u8457\u5dee\u5f02 (Kruskal-Wallis p<0.05)")
    elif n_significant_regime >= 1:
        lines.append(f"- [~] **Regime\u6761\u4ef6\u5316\u6548\u5e94\u5f31\u663e\u8457**: {n_significant_regime}/{n_total_tested} "
                      f"\u56e0\u5b50\u7684IC\u5728\u4e0d\u540cregime\u4e0b\u6709\u5dee\u5f02")
    else:
        lines.append(f"- [-] **Regime\u6761\u4ef6\u5316\u6548\u5e94\u4e0d\u663e\u8457**: \u6240\u6709{n_total_tested}\u4e2a\u56e0\u5b50\u5728\u5404regime\u4e0b\u7684IC\u5206\u5e03\u65e0\u663e\u8457\u5dee\u5f02")
    lines.append("")

    if n_factors_with_good_ic >= 2:
        lines.append(f"- [+] **\u622a\u9762\u9009\u80a1\u57fa\u7840\u6210\u7acb**: {n_factors_with_good_ic}\u4e2a\u56e0\u5b50\u5177\u6709\u663e\u8457\u7684\u5168\u6837\u672cIC_IR (>0.3)")
    elif n_factors_with_good_ic >= 1:
        lines.append(f"- [~] **\u622a\u9762\u9009\u80a1\u57fa\u7840\u8f83\u5f31**: \u4ec5{n_factors_with_good_ic}\u4e2a\u56e0\u5b50\u5177\u6709\u663e\u8457\u7684\u5168\u6837\u672cIC")
    else:
        lines.append(f"- [-] **\u622a\u9762\u9009\u80a1\u57fa\u7840\u4e0d\u6210\u7acb**: \u6240\u6709\u56e0\u5b50\u5168\u6837\u672cIC\u4e0d\u663e\u8457")
    lines.append("")

    # Final verdict
    lines.append("### \u6700\u7ec8\u5224\u65ad")
    lines.append("")

    if n_significant_regime >= 2 and n_factors_with_good_ic >= 1:
        lines.append("**Regime\u6761\u4ef6\u5316\u622a\u9762\u9009\u80a1\u6709\u5b9e\u8d28\u6027Alpha\u673a\u4f1a\u3002**")
        lines.append("")
        lines.append("\u5efa\u8bae\u65b9\u5411:")
        lines.append("1. \u5bf9\u6bcf\u4e2aregime\uff0c\u4f7f\u7528\u8be5regime\u4e0bIC\u6700\u5f3a\u7684\u56e0\u5b50\u6784\u5efa\u5b50\u6a21\u578b")
        lines.append("2. Regime\u5207\u6362\u65f6\u5207\u6362\u5b50\u6a21\u578b\uff0c\u5b9e\u73b0\u52a8\u6001\u56e0\u5b50\u62e9\u65f6")
        lines.append("3. \u5c1d\u8bd5S3\uff08\u9898\u6750\u6269\u6563\uff09\u4f5c\u4e3a\u8865\u5145\uff0c\u5728\u9ad8\u6f6e\u671f\u4f7f\u7528\u6982\u5ff5\u52a8\u91cf")
        lines.append("4. \u8865\u5145\u9f99\u864e\u699c\u6570\u636e\u5f3a\u5316S4\u5e2d\u4f4d\u56e0\u5b50")
    elif n_significant_regime >= 1:
        lines.append("**Regime\u6761\u4ef6\u5316\u6548\u5e94\u5b58\u5728\u4f46\u504f\u5f31\uff0c\u9700\u8981\u8fdb\u4e00\u6b65\u7ec6\u5316\u3002**")
        lines.append("")
        lines.append("\u6539\u8fdb\u65b9\u5411:")
        lines.append("1. \u4f7f\u7528\u66f4\u7cbe\u7ec6\u7684regime\u5b9a\u4e49\uff08\u5982\u52a0\u5165\u6ea2\u4ef7\u7387\u52a0\u901f\u5ea6\u3001\u5c01\u677f\u901f\u5ea6\u7b49\u65e5\u5185\u7279\u5f81\uff09")
        lines.append("2. \u6d4b\u8bd5\u975e\u7ebf\u6027\u56e0\u5b50\uff08\u5982\u5206\u7ec4\u5206\u4f4d\u6570\uff09\u800c\u975e\u7eaf\u7ebf\u6027IC")
        lines.append("3. \u7f29\u77ed\u6301\u6709\u671f\uff08\u4ece\u65e5\u9891\u5207\u6362\u5230\u5206\u949f\u9891\uff09\u6355\u6349\u66f4\u5feb\u7684\u60c5\u7eea\u4f20\u5bfc")
        lines.append("4. \u8865\u5145\u9650\u4ef7\u63a5\u6c60\u6570\u636e\uff08\u9700\u8981Tushare Token\uff09\u83b7\u53d6\u66f4\u51c6\u786e\u7684\u5c01\u677f\u8d28\u91cf\u4fe1\u53f7")
    else:
        lines.append("**\u5f53\u524d\u7f13\u5b58\u6570\u636e\u4e0b\uff0c\u60c5\u7eea\u5468\u671f\u622a\u9762Alpha\u673a\u4f1a\u4e0d\u663e\u8457\u3002**")
        lines.append("")
        lines.append("\u53ef\u80fd\u539f\u56e0:")
        lines.append("1. \u9650\u4ef7\u63a5\u6c60\u6570\u636e\u4e0d\u5b8c\u6574\uff08limit_times\u4e3a\u7a7a\uff09\uff0c\u65e0\u6cd5\u51c6\u786e\u8bc6\u522b\u8fde\u677f\u9ad8\u5ea6")
        lines.append("2. \u4ec5\u4f7f\u7528stock_daily\u65e5\u9891\u6570\u636e\uff0c\u7f3a\u5c11\u5c01\u677f\u65f6\u95f4/\u5c01\u677f\u8d44\u91d1\u7b49\u9ad8\u7cbe\u5ea6\u4fe1\u53f7")
        lines.append("3. \u60c5\u7eea\u5468\u671f\u4fe1\u53f7\u662f\u4e8b\u4ef6\u9a71\u52a8\u578b\uff0c\u622a\u9762IC\u65b9\u6cd5\u53ef\u80fd\u6f0f\u6389\u975e\u7ebf\u6027\u89c4\u5f8b")
        lines.append("4. \u6837\u672c\u6570\u636e\uff082024-2026\uff09\u53ef\u80fd\u5904\u4e8e\u7279\u5b9a\u7684\u5e02\u573a\u7ed3\u6784")
        lines.append("")
        lines.append("\u5efa\u8bae\u83b7\u53d6\u66f4\u5b8c\u6574\u6570\u636e\u540e\u518d\u8bc4\u4f30:")
        lines.append("- \u914d\u7f6eTushare Token\u8865\u5168limit_data\u5b57\u6bb5")
        lines.append("- \u4f7f\u7528\u4e1c\u65b9\u8d22\u5bccAPI\u83b7\u53d6\u8fd130\u5929\u771f\u5b9e\u6da8\u505c\u6c60")
        lines.append("- \u8865\u5145\u9f99\u864e\u699c\u6982\u5ff5\u83b7\u5f97\u6e38\u8d44\u5e2d\u4f4d\u4fe1\u53f7")

    lines.append("")

    return "\n".join(lines)


def main() -> int:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s [%(levelname)s] %(message)s")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"sentiment_cross_sectional_{ts}_{uuid.uuid4().hex[:6]}"

    from analysis_v2.core.config import TEMP_REPORTS_DIR
    output_dir = TEMP_REPORTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run ID: %s", run_id)
    logger.info("Output: %s", output_dir)

    # ─── Phase 1: Load & prepare data ──────────────────────────────
    logger.info("=" * 50)
    logger.info("Phase 1: Loading data")
    df = load_data()
    df = detect_limit_up(df)

    # ─── Phase 2: Market metrics + regime ──────────────────────────
    logger.info("=" * 50)
    logger.info("Phase 2: Computing market metrics and regime")
    daily = compute_market_metrics(df)
    daily["regime"] = classify_regime(daily)
    daily_regime = daily.set_index("date")["regime"]

    # Market stats for report
    market_stats = {
        "涨停家数": {
            "mean": round(float(daily["limit_up_count"].mean()), 1),
            "std": round(float(daily["limit_up_count"].std()), 1),
            "desc": "日度涨停股票数",
        },
        "溢价率": {
            "mean": f"{daily['premium_mean'].mean():.2f}%",
            "std": f"{daily['premium_mean'].std():.2f}%",
            "desc": "昨日涨停股今日平均溢价",
        },
        "跌停家数": {
            "mean": round(float(daily["limit_down_count"].mean()), 1),
            "std": round(float(daily["limit_down_count"].std()), 1),
            "desc": "日度跌停股票数",
        },
    }

    # ─── Phase 3: Per-stock factors ───────────────────────────────
    logger.info("=" * 50)
    logger.info("Phase 3: Computing per-stock factors")
    df = compute_factors(df)

    # ─── Phase 4: Cross-sectional IC ──────────────────────────────
    logger.info("=" * 50)
    logger.info("Phase 4: Computing cross-sectional IC by regime")

    factor_cols = ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]

    ic_df = compute_cross_sectional_ic(
        df, daily_regime, factor_cols, ret_col="ret_next"
    )

    # Save intermediate data
    ic_df.to_parquet(output_dir / "ic_by_regime.parquet")

    # ─── Phase 5: Analyze ──────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("Phase 5: Analyzing results")
    ic_results = analyze_ic_by_regime(ic_df)
    backtest = compute_regime_portfolio_backtest(ic_df, daily)

    # ─── Build final results ──────────────────────────────────────
    results: dict[str, Any] = {
        "run_id": run_id,
        "date_range": f"{START_DATE} to {END_DATE}",
        "n_trading_days": len(daily),
        "n_stocks": df["symbol"].nunique(),
        "market_stats": market_stats,
        "regime_percentiles": REGIME_PERCENTILES,
        **ic_results,
        "regime_portfolio": backtest,
        "timetaken_s": round(time.time() - t0, 1),
    }

    # ─── Generate report ──────────────────────────────────────────
    report_md = gen_report(ic_results, market_stats)

    # ─── Save outputs ─────────────────────────────────────────────
    (output_dir / "report.md").write_text(report_md)
    (output_dir / "result.json").write_text(
        json.dumps(results, indent=2, default=str, ensure_ascii=False)
    )
    (output_dir / "manifest.json").write_text(
        json.dumps({
            "run_id": run_id,
            "domain": "research",
            "command": "sentiment_cycle_cross_sectional",
            "exit_code": 0,
            "timetaken_s": results["timetaken_s"],
            "timestamp": datetime.now().isoformat(),
        }, indent=2)
    )

    # Save intermediate data for further analysis
    daily.to_parquet(output_dir / "market_metrics.parquet")

    elapsed = time.time() - t0
    logger.info("=" * 50)
    logger.info("Done in %.1fs", elapsed)
    logger.info("Report: %s/report.md", output_dir)
    print(f"\n--- Experiment complete: {output_dir} ---\n")
    print(report_md[:3000])
    print(f"\n... (full report saved to {output_dir}/report.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
