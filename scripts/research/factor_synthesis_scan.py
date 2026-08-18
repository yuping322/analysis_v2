"""Factor Synthesis Scan — explore 7 categories of expression templates.

Reads cached factor panels, builds the (date × symbol) + raw_columns format
the panel evaluator expects, applies the 7 categories of synthesis templates
from `docs/factor_synthesis_plan.md`, and scores each candidate via
`fast_ic_eval_single` (reuse, no new infra).

Output:
  - CSV with one row per (template, seed) candidate + IC/ICIR metrics
  - Best-N candidates printed as a markdown summary

Usage:
  python3 scripts/research/factor_synthesis_scan.py
  python3 scripts/research/factor_synthesis_scan.py --limit 20 --n-stocks 200
  python3 scripts/research/factor_synthesis_scan.py --start 2025-06-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

logger = logging.getLogger("factor_synthesis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# ═══════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════

DEFAULT_SEED_FACTORS = [
    "momentum_20",
    "momentum_10",
    "rsi_14",
    "ma_5",
    "ma_20",
    "ma_60",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "earnings_yield",
    "book_to_price",
    "roe_ttm",
    "roa_ttm",
    "gross_profit_margin",
    "net_profit_margin",
    "operating_profit_ttm",
    "eps",
    "market_cap",
    "volatility_20",
    "volatility_60",
    "beta",
    "size",
    "amount_ma_5",
    "amount_ma_20",
    "turnover_ratio",
    "inc_revenue_yoy",
    "inc_net_profit_yoy",
    "net_profit_growth_rate",
    "close",
    "returns",
]

DEFAULT_RAW_FACTORS = [
    "momentum_20",
    "momentum_10",
    "rsi_14",
    "ma_5",
    "ma_20",
    "ma_60",
    "market_cap",
    "volatility_20",
    "volatility_60",
    "beta",
    "size",
    "pe_ratio",
    "pb_ratio",
    "earnings_yield",
    "book_to_price",
    "roe_ttm",
    "roa_ttm",
    "gross_profit_margin",
    "amount_ma_5",
    "amount_ma_20",
    "turnover_ratio",
    "inc_revenue_yoy",
    "inc_net_profit_yoy",
    "close",
    "returns",
]


def load_panel(
    start: str,
    end: str,
    raw_factors: list[str],
    n_stocks: int | None = None,
    min_coverage: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, pd.Series]:
    """Build the (date × symbol) skeleton + raw_columns + returns panel."""
    all_files = sorted(
        glob.glob("data_cache/factors/2025/2025-*-*/factors.parquet")
    ) + sorted(glob.glob("data_cache/factors/2026/2026-*-*/factors.parquet"))
    files = [f for f in all_files if start <= f.split("/")[-2] <= end]
    if not files:
        raise SystemExit(f"No factor files in [{start}, {end}]")
    logger.info("Loading %d files in [%s, %s]", len(files), start, end)

    base_cols = ["date", "symbol", "close"]
    wanted = list(dict.fromkeys(base_cols + list(raw_factors)))
    parts = []
    for f in files:
        try:
            schema = pd.read_parquet(f, columns=None).columns.tolist()
            usecols = [c for c in wanted if c in schema]
            df = pd.read_parquet(f, columns=usecols)
            if df.columns.duplicated().any():
                df = df.loc[:, ~df.columns.duplicated()]
            # Drop placeholder symbols (no exchange suffix); some 2025-12-01
            # files have 165 bare-ticker rows that pollute the coverage top.
            df = df[
                df["symbol"].astype(str).str.contains(r"\.S[ZH]$", regex=True, na=False)
            ]
            parts.append(df)
        except Exception as e:
            logger.debug("skip %s: %s", f, e)
    if not parts:
        msg = "No files loaded successfully"
        raise SystemExit(msg)
    raw = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "symbol"])

    raw = raw.sort_values(["symbol", "date"])
    raw["returns"] = raw.groupby("symbol")["close"].pct_change()

    ind_path = Path(
        "data_cache/market_data/meta/industry/fetch_date=2026-06-29/data.parquet"
    )
    if ind_path.exists():
        ind = pd.read_parquet(ind_path, columns=["symbol", "industry_l1"])
        # Industry file uses lowercase ".sh"/".sz"; just uppercase to match
        # factor file's uppercase ".SH"/".SZ" symbols.
        ind["symbol"] = ind["symbol"].str.upper()
        ind = ind.rename(columns={"industry_l1": "industry"})
        raw = raw.merge(ind, on="symbol", how="left")
    else:
        raw["industry"] = np.nan

    # Require a minimum *absolute* count of non-NaN values so placeholder
    # stocks with 1-2 days of data don't dominate the top-N.
    MIN_DAYS_FOR_KEEP = 30
    non_nan_counts = raw.groupby("symbol")[raw_factors[0]].apply(
        lambda s: s.notna().sum()
    )
    coverage = raw.groupby("symbol")[raw_factors[0]].apply(lambda s: s.notna().mean())
    eligible = non_nan_counts[
        (non_nan_counts >= MIN_DAYS_FOR_KEEP) & (coverage >= min_coverage)
    ]
    good_syms = eligible.sort_values(ascending=False).index.tolist()
    if n_stocks and len(good_syms) > n_stocks:
        good_syms = good_syms[:n_stocks]
    raw = raw[raw["symbol"].isin(good_syms)]
    logger.info(
        "Stocks kept: %d (min coverage %.0f%% on %s)",
        len(good_syms),
        min_coverage * 100,
        raw_factors[0],
    )

    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    logger.info(
        "Date range: %s ~ %s, %d unique dates",
        raw["date"].min(),
        raw["date"].max(),
        raw["date"].nunique(),
    )

    dates = sorted(raw["date"].unique())
    syms = sorted(raw["symbol"].unique())
    panel = pd.DataFrame(0.0, index=dates, columns=syms)
    panel.index.name = "date"

    raw_columns: dict[str, pd.DataFrame] = {}
    for col in [*list(raw_factors), "returns", "industry"]:
        if col not in raw.columns:
            raw_columns[col] = pd.DataFrame(
                np.nan, index=panel.index, columns=panel.columns
            )
            continue
        pv = raw.pivot(index="date", columns="symbol", values=col)
        raw_columns[col] = pv.reindex(index=panel.index, columns=panel.columns)

    # Keep both "returns" and "industry" inside raw_columns so the panel
    # evaluator can resolve ts_regression({F}, returns, ...) and
    # group_rank({F}, industry) references.  Expose returns separately for
    # fast_ic_eval_single's target input, and industry as a flat DataFrame
    # for any downstream code that wants it.
    returns = raw_columns["returns"]
    industry_series = raw_columns["industry"]

    return panel, raw_columns, returns, industry_series


# ═══════════════════════════════════════════════════════════════════
# 7 categories of expression templates
# ═══════════════════════════════════════════════════════════════════

# Stable subset covering all 7 categories.  Each: (category, name, template).
# "{F}" is substituted with the seed factor name.  No placeholders other than {F}.

SIMPLE_TEMPLATES: list[tuple[str, str, str]] = [
    # 1. orthogonalize
    ("orthogonalize", "neut_cap", "vector_neut({F}, market_cap)"),
    # neut_industry excluded: industry is categorical, vector_neut needs numeric regression
    # 2. multi_window
    ("multi_window", "short_long_diff", "ts_mean({F}, 5) - ts_mean({F}, 20)"),
    ("multi_window", "rsi_multi", "vec_avg(rank(rsi_14), rank(ma_5), rank(ma_20))"),
    # 3. cross_section
    ("cross_section", "group_rank", "group_rank({F}, industry)"),
    ("cross_section", "group_zscore", "group_zscore({F}, industry)"),
    ("cross_section", "ind_neut", "indneutralize({F}, industry)"),
    # 4. ts_regression
    ("ts_regression", "resid_rets", "ts_regression({F}, returns, 5, 0)"),
    ("ts_regression", "resid_rets_20", "ts_regression({F}, returns, 20, 0)"),
    ("ts_regression", "resid_rets_60", "ts_regression({F}, returns, 60, 0)"),
    ("ts_regression", "resid_vol_60", "ts_regression({F}, volatility_60, 60, 0)"),
    # 5. interaction
    ("interaction", "mom_x_flow", "rank({F}) * rank(amount_ma_5)"),
    ("interaction", "value_minus_size", "rank({F}) - rank(market_cap)"),
    ("interaction", "add_value_size", "rank({F}) + rank(market_cap)"),
    # 7. ts_stats
    ("ts_stats", "zscore_5", "ts_zscore({F}, 5)"),
    ("ts_stats", "std_norm", "{F} / (ts_std({F}, 20) + 1e-10)"),
    ("ts_stats", "zscore_20", "ts_zscore({F}, 20)"),
    ("ts_stats", "ts_delta_5", "ts_delta({F}, 5)"),
    ("ts_stats", "trend_ratio", "ts_mean({F}, 5) / (ts_mean({F}, 60) + 1e-10)"),
    ("ts_stats", "ts_corr_rets_20", "ts_corr({F}, returns, 20)"),
    # ═══ New templates (2026-07-01) ═══
    ("cross_section", "cs_zscore", "zscore({F})"),
    (
        "multi_window",
        "multi_avg",
        "vec_avg(rank(ts_mean({F}, 5)), rank(ts_mean({F}, 20)), rank(ts_mean({F}, 60)))",
    ),
    ("cross_section", "ind_dev", "{F} - group_mean({F}, industry)"),
    ("interaction", "cond_high_vol", "where(rank(volatility_60) > 0.7, {F}, 0)"),
    ("interaction", "cond_low_vol", "where(rank(volatility_60) < 0.3, {F}, 0)"),
    ("ts_regression", "beta_rets_60", "ts_regression({F}, returns, 60, 1)"),
    # ═══ Higher-order moments (2026-07-01) ═══
    ("ts_stats", "skewness_20", "ts_skewness({F}, 20)"),
    ("ts_stats", "kurtosis_20", "ts_kurtosis({F}, 20)"),
    # ═══ Signal/noise (2026-07-01) ═══
    ("ts_stats", "ts_ir_60", "ts_ir({F}, 60)"),
    # ═══ Weighted aggregation (2026-07-01) ═══
    ("ts_stats", "decay_linear_20", "decay_linear({F}, 20)"),
    # ═══ Factor return momentum — D1 from original report (2026-07-01) ═══
    ("ts_stats", "factor_mom_20", "ts_mean(ts_delta({F}, 1), 20)"),
    # ═══ Momentum-regime conditional sign flip (2026-07-01) ═══
    ("interaction", "cond_mom_flip", "where(rank(momentum_20) > 0.7, {F}, -{F})"),
    # ═══ Factor return volatility — D2 from original report (2026-07-01) ═══
    ("ts_stats", "factor_vol_60", "ts_std(ts_delta({F}, 1), 60)"),
    # ═══ Range-based volatility (2026-07-01) ═══
    ("ts_stats", "range_20", "ts_max({F}, 20) - ts_min({F}, 20)"),
    # ═══ Signed magnitude zscore (2026-07-01) ═══
    ("ts_stats", "zscore_abs", "sign({F}) * ts_zscore(abs({F}), 20)"),
    # ═══ Consensus: factor level + factor anomaly (2026-07-01) ═══
    ("ts_stats", "level_plus_z", "vec_avg(rank({F}), rank(ts_zscore({F}, 20)))"),
    # ═══ Rolling covariance with returns (2026-07-01) ═══
    ("ts_stats", "cov_rets_20", "ts_cov({F}, returns, 20)"),
    # ═══ Batch 4: untapped DSL functions (2026-07-01) ═══
    # --- vec_* multi-column (different from vec_avg) ---
    (
        "ts_stats",
        "vec_max_rank",
        "vec_max(rank(ts_mean({F}, 5)), rank(ts_mean({F}, 20)), rank(ts_mean({F}, 60)))",
    ),
    (
        "ts_stats",
        "vec_min_rank",
        "vec_min(rank(ts_mean({F}, 5)), rank(ts_mean({F}, 20)), rank(ts_mean({F}, 60)))",
    ),
    (
        "ts_stats",
        "vec_sum_rank",
        "vec_sum(rank(ts_mean({F}, 5)), rank(ts_mean({F}, 20)), rank(ts_mean({F}, 60)))",
    ),
    # --- ts_av_diff: |F - ts_mean(F,N)| ---
    ("ts_stats", "abs_dev_20", "ts_av_diff({F}, 20)"),
    # --- ts_shift: lagged factor ---
    ("ts_stats", "ts_shift_1", "ts_shift({F}, 1)"),
    # --- ts_product: compound effect ---
    ("ts_stats", "ts_product_5", "ts_product({F}, 5)"),
    # --- autocorr: factor consistency ---
    ("ts_stats", "autocorr_5", "autocorr({F}, 5)"),
    ("ts_stats", "autocorr_20", "autocorr({F}, 20)"),
    # --- humpdecay: different from decay_linear ---
    ("ts_stats", "humpdecay_5", "humpdecay({F}, 0.5)"),
    # --- sign_power: cubic tail emphasis ---
    ("interaction", "sign_power_cube", "sign_power(rank({F}) - 0.5, 3)"),
    # --- bucket: discrete factor ---
    ("cross_section", "bucket_5", "bucket({F}, 5) - 2"),
    # ═══ Batch 5: validated patterns from historical scan (2026-07-01) ═══
    # --- double neutralization: cap + industry ---
    ("cross_section", "double_neut", "group_vector_neut({F}, market_cap, industry)"),
    # --- factor acceleration: second difference ---
    ("ts_stats", "factor_accel", "ts_delta(ts_mean({F}, 5), 5)"),
    # --- rank divergence: cross-sectional vs industry rank ---
    ("cross_section", "rank_divergence", "rank({F}) - group_rank({F}, industry)"),
    # --- extreme high only: keep factor when in top 20% of zscore rank ---
    (
        "interaction",
        "self_extreme_high",
        "where(rank(ts_zscore({F}, 20)) > 0.8, {F}, 0)",
    ),
    # --- extreme low only: keep factor when in bottom 20% of zscore rank ---
    (
        "interaction",
        "self_extreme_low",
        "where(rank(ts_zscore({F}, 20)) < 0.2, {F}, 0)",
    ),
    # --- quantile high: keep factor when above 90th percentile ---
    ("interaction", "quantile_high", "where({F} > quantile({F}, 0.9, 20), {F}, 0)"),
    # ═══ Batch 6: untapped DSL functions (2026-07-01) ═══
    # --- Bollinger band position: normalized position within factor bands ---
    (
        "ts_stats",
        "bb_pos_20",
        "({F} - boll_mid({F}, 20)) / (boll_upper({F}, 20) - boll_lower({F}, 20) + 1e-10)",
    ),
    # --- Bollinger band width: factor volatility regime ---
    (
        "ts_stats",
        "bb_width_20",
        "(boll_upper({F}, 20) - boll_lower({F}, 20)) / (boll_mid({F}, 20) + 1e-10)",
    ),
    # --- Bollinger breakout: binary signal at band extremes ---
    (
        "ts_stats",
        "bb_breakout",
        "where({F} > boll_upper({F}, 20), 1, where({F} < boll_lower({F}, 20), -1, 0))",
    ),
    # --- EMA crossover: short/long EMA difference (recent-weighting variant) ---
    ("ts_stats", "ema_cross_5_20", "ema({F}, 5) - ema({F}, 20)"),
    # --- EMA smoothed: recent-weighted moving average ---
    ("ts_stats", "ema_20", "ema({F}, 20)"),
    # --- industry zscore deviation: overall zscore minus industry zscore ---
    ("cross_section", "ind_zscore_dev", "zscore({F}) - group_zscore({F}, industry)"),
    # --- winsorized zscore: pasteurize then zscore (outlier-robust) ---
    ("ts_stats", "pasteurize_zs_20", "ts_zscore(pasteurize({F}), 20)"),
    # --- clipped zscore: zscore ±3 capped (outlier-controlled) ---
    ("ts_stats", "clip_zs_3", "clip(ts_zscore({F}, 20), -3, 3)"),
    # --- time-series quantile high: keep factor above 90th percentile ---
    ("ts_stats", "ts_quantile_high", "where({F} > ts_quantile({F}, 20, 0.9), {F}, 0)"),
    # --- time-series quantile low: keep factor below 10th percentile ---
    ("ts_stats", "ts_quantile_low", "where({F} < ts_quantile({F}, 20, 0.1), {F}, 0)"),
    # ═══ Batch 7: untapped DSL functions (2026-07-02) ═══
    # --- sigmoid activation: neural-style non-linear transform ---
    ("ts_stats", "sigmoid", "sigmoid({F})"),
    # --- L2 normalization: cross-sectional magnitude normalization ---
    ("cross_section", "normalize", "normalize({F})"),
    # --- information freshness: days since last non-zero change ---
    ("ts_stats", "freshness", "days_from_last_change({F})"),
    # --- last non-zero change magnitude over 5 days ---
    ("ts_stats", "last_change_5", "last_diff_value({F}, 5)"),
    # --- 60-day zscore ---
    ("ts_stats", "zscore_60", "ts_zscore({F}, 60)"),
    # --- 252-day zscore (annual lookback) ---
    ("ts_stats", "zscore_252", "ts_zscore({F}, 252)"),
    # --- coefficient of variation: volatility / level ---
    ("ts_stats", "cv_20", "(ts_std({F}, 20) + 1e-10) / (ts_mean({F}, 20) + 1e-10)"),
    # --- normalized range: (max - min) / mean ---
    (
        "ts_stats",
        "norm_range_20",
        "(ts_max({F}, 20) - ts_min({F}, 20)) / (ts_mean({F}, 20) + 1e-10)",
    ),
    # --- multi-window zscore consensus: average rank of 5/20/60 day deviations ---
    (
        "ts_stats",
        "zscore_consensus",
        "vec_avg(rank(ts_zscore({F}, 5)), rank(ts_zscore({F}, 20)), rank(ts_zscore({F}, 60)))",
    ),
    # --- rank of multi-window zscore difference: short-term vs long-term deviation ---
    (
        "ts_stats",
        "zscore_diff_5_60",
        "rank(ts_zscore({F}, 5)) - rank(ts_zscore({F}, 60))",
    ),
    # ═══ Batch 8: new conditioning variables (2026-07-02) ═══
    ("interaction", "cond_high_cap", "where(rank(market_cap) > 0.7, {F}, 0)"),
    ("interaction", "cond_low_cap", "where(rank(market_cap) < 0.3, {F}, 0)"),
    ("interaction", "cond_high_mom", "where(rank(momentum_20) > 0.7, {F}, 0)"),
    ("interaction", "cond_low_mom", "where(rank(momentum_20) < 0.3, {F}, 0)"),
    ("interaction", "cond_high_beta", "where(rank(beta) > 0.7, {F}, 0)"),
    ("interaction", "cond_low_beta", "where(rank(beta) < 0.3, {F}, 0)"),
    # --- extreme condition: keep only top 20% by BOTH conditions ---
    (
        "interaction",
        "cond_extreme_cap_mom",
        "where((rank(market_cap) > 0.7) & (rank(momentum_20) > 0.7), {F}, 0)",
    ),
    # ╦╦ Batch 9: CROSSOVER & BREAKOUT DETECTION (Category 12) ╦╦
    ("breakout", "cross_ma_20", "cross({F}, sma({F}, 20))"),
    ("breakout", "cross_ma_60", "cross({F}, sma({F}, 60))"),
    ("breakout", "fresh_high_20", "where(ts_argmax({F}, 20) == 0, {F}, 0)"),
    ("breakout", "fresh_low_20", "where(ts_argmin({F}, 20) == 0, -{F}, 0)"),
    # ╦╦ Batch 10: SIGNAL PERSISTENCE & STATE DURATION (Category 13) ╦╦
    ("persistence", "rising_days", "barslastcount(ts_delta({F}, 1) > 0)"),
    ("persistence", "since_extreme", "barslast(rank({F}) > 0.9)"),
    ("persistence", "all_up_5", "where(every(ts_delta({F}, 1) > 0, 5), {F}, 0)"),
    ("persistence", "was_extreme_10", "where(exist(rank({F}) > 0.95, 10), -{F}, 0)"),
    ("persistence", "consistency_5", "count(ts_delta({F}, 1) > 0, 5) / 5"),
    ("persistence", "up_streak_3", "where(up({F}, 3), {F}, 0)"),
    ("persistence", "down_streak_3", "where(down({F}, 3), -{F}, 0)"),
    # ╦╦ Batch 11: TREND SLOPE & DYNAMIC WEIGHTING (Category 14) ╦╦
    ("trend_slope", "slope_20", "slope({F}, 20)"),
    ("trend_slope", "level_trend", "sign({F}) * slope({F}, 20)"),
    ("trend_slope", "range_pos", "between(rank({F}), 0.3, 0.7)"),
    # ╦╦ Batch 12: TIME-SERIES PERCENTILE RANK (ts_rank, 2026-07-02) ╦╦
    ("ts_stats", "ts_rank_252", "ts_rank({F}, 252)"),
    ("ts_stats", "ts_rank_60", "ts_rank({F}, 60)"),
    ("ts_stats", "ts_rank_5", "ts_rank({F}, 5)"),
    ("ts_stats", "ts_rank_zscore_20_252", "ts_rank(ts_zscore({F}, 20), 252)"),
    ("ts_stats", "ts_rank_slope_20", "ts_rank(slope({F}, 20), 252)"),
    # ╦╦ Batch 13: NON-LINEAR COMPRESSION (tanh/sigmoid/clip, 2026-07-02) ╦╦
    ("ts_stats", "tanh_zs_20", "tanh(ts_zscore({F}, 20))"),
    ("ts_stats", "sigmoid_zs_20_center", "sigmoid(ts_zscore({F}, 20)) - 0.5"),
    ("ts_stats", "clip_zs_60_mild", "clip(ts_zscore({F}, 60), -1, 1)"),
    # ╦╦ Batch 14: FACTOR CROSS-TIME-SERIES STATE (2026-07-02) ╦╦
    (
        "ts_stats",
        "rank_extr_keep_zs",
        "where(ts_rank({F}, 252) > 0.8, ts_zscore({F}, 20), 0)",
    ),
    ("ts_stats", "up_slope_only", "where(slope({F}, 20) > 0, {F}, 0)"),
    ("ts_stats", "trend_dir_mag", "sign(slope({F}, 20)) * abs({F})"),
    (
        "ts_stats",
        "low_rank_reversal",
        "where(ts_rank({F}, 60) < 0.2, -ts_zscore({F}, 5), 0)",
    ),
    # ═──── Batch 15: multi-window zscore consensus & asymmetry (2026-07-02) ────═
    # Cross-window zscore product — multi-window zscore agreement (Category B)
    ("multi_window", "zs5_x_zs20", "ts_zscore({F}, 5) * ts_zscore({F}, 20)"),
    ("multi_window", "zs5_x_zs60", "ts_zscore({F}, 5) * ts_zscore({F}, 60)"),
    ("multi_window", "zs20_x_zs60", "ts_zscore({F}, 20) * ts_zscore({F}, 60)"),
    (
        "multi_window",
        "zs_consensus_max",
        "vec_max(rank(ts_zscore({F}, 5)), rank(ts_zscore({F}, 20)))",
    ),
    (
        "multi_window",
        "zs_consensus_min",
        "vec_min(rank(ts_zscore({F}, 5)), rank(ts_zscore({F}, 20)))",
    ),
    ("multi_window", "zs_short_long_raw", "ts_zscore({F}, 5) - ts_zscore({F}, 60)"),
    ("multi_window", "ema_zs_20", "ema(ts_zscore({F}, 20), 5)"),
    # Asymmetry: up/down beta divergence (Category F2)
    ("ts_regression", "up_corr_20", "ts_corr({F}, max(returns, 0), 20)"),
    ("ts_regression", "down_corr_20", "ts_corr({F}, min(returns, 0), 20)"),
    (
        "ts_regression",
        "asymmetry_20",
        "ts_corr({F}, max(returns, 0), 20) - ts_corr({F}, min(returns, 0), 20)",
    ),
    # Rank dynamics — volatility & acceleration of rank position (Category D)
    ("ts_stats", "rank_vol_20", "ts_std(rank({F}), 20)"),
    ("ts_stats", "rank_vol_60", "ts_std(rank({F}), 60)"),
    ("ts_stats", "rank_accel_5", "ts_delta(rank({F}), 5)"),
    # Cross-sectional conditional extremes (Category C)
    ("cross_section", "cs_extreme_high", "where(zscore({F}) > 1, {F}, 0)"),
    ("cross_section", "cs_extreme_low", "where(zscore({F}) < -1, {F}, 0)"),
    # Beta-weighted factor (Category F)
    ("interaction", "beta_weighted", "ts_regression({F}, returns, 60, 1) * {F}"),
    # Cross-sectional industry momentum (Category C)
    ("cross_section", "cs_ind_tsrank", "group_rank(ts_delta({F}, 5), industry)"),
    (
        "cross_section",
        "cs_mom_ratio",
        "group_rank({F}, industry) - group_rank(ts_shift({F}, 5), industry)",
    ),
    # Second-order statistics (Category B)
    ("ts_stats", "corr_zs_20", "ts_corr({F}, ts_zscore({F}, 20), 20)"),
    ("ts_stats", "trend_resid_ma20", "ts_regression({F}, ts_mean({F}, 20), 60, 0)"),
    # Multi-window bull/bear confirmation (Category B)
    (
        "multi_window",
        "bull_confirm",
        "where(ts_zscore({F}, 5) > 0, 1, 0) * where(ts_zscore({F}, 20) > 0, 1, 0)",
    ),
    (
        "multi_window",
        "bear_confirm",
        "where(ts_zscore({F}, 5) < 0, 1, 0) * where(ts_zscore({F}, 20) < 0, 1, 0)",
    ),
    # ═══ Batch 16-22: new templates (moved from _NEW_TEMPLATES, bugfix) ═══
    ("regime", "bull_only_5", "where(ts_zscore(returns, 5) > 0, {F}, 0)"),
    ("regime", "bear_only_5", "where(ts_zscore(returns, 5) < 0, {F}, 0)"),
    ("regime", "high_vol_regime", "where(ts_zscore(volatility_60, 60) > 0, {F}, 0)"),
    ("regime", "low_vol_regime", "where(ts_zscore(volatility_60, 60) < 0, {F}, 0)"),
    (
        "interaction",
        "cond_cap_and_mom",
        "where((rank(market_cap) > 0.7) & (rank(momentum_20) > 0.3), {F}, 0)",
    ),
    (
        "interaction",
        "cond_small_rev",
        "where((rank(market_cap) < 0.3) & (ts_zscore({F}, 5) > 1), -{F}, 0)",
    ),
    (
        "interaction",
        "cond_vol_gate_zs",
        "where(rank(volatility_60) > 0.7, ts_zscore({F}, 20), 0)",
    ),
    (
        "interaction",
        "cond_low_vol_gate_zs",
        "where(rank(volatility_60) < 0.3, ts_zscore({F}, 20), 0)",
    ),
    (
        "interaction",
        "revert_95_high",
        "where(ts_rank({F}, 60) > 0.95, -ts_zscore({F}, 5), 0)",
    ),
    (
        "interaction",
        "revert_95_low",
        "where(ts_rank({F}, 60) < 0.05, ts_zscore({F}, 5), 0)",
    ),
    (
        "interaction",
        "revert_2sigma",
        "where(ts_zscore({F}, 20) > 2, -ts_zscore({F}, 5), 0)",
    ),
    (
        "interaction",
        "revert_2sigma_low",
        "where(ts_zscore({F}, 20) < -2, ts_zscore({F}, 5), 0)",
    ),
    (
        "ts_stats",
        "corr_dynamic_weight",
        "ts_corr({F}, returns, 60) * ts_zscore({F}, 20)",
    ),
    (
        "interaction",
        "corr_flip_sign",
        "where(ts_corr({F}, returns, 60) > 0, ts_zscore({F}, 20), -ts_zscore({F}, 20))",
    ),
    (
        "cross_section",
        "cs_dispersion_gated",
        "where(rank(cs_std({F})) > 0.5, ts_zscore({F}, 20), 0)",
    ),
    (
        "cross_section",
        "cs_skew_gated",
        "where(cs_skew({F}) > 0, ts_zscore({F}, 20), 0)",
    ),
    (
        "cross_section",
        "cs_tail_spread_adj",
        "(cs_quantile({F}, 0.95) - cs_quantile({F}, 0.05)) * ts_zscore({F}, 20)",
    ),
    ("ts_stats", "scale_center", "scale({F}) - 0.5"),
    ("ts_stats", "trade_when_bull", "trade_when(ts_zscore(returns, 5) > 0, {F}, 0)"),
    ("ts_stats", "trade_when_mom", "trade_when(rank(momentum_20) > 0.3, {F}, 0)"),
    ("ts_stats", "zscore_10", "ts_zscore({F}, 10)"),
    ("ts_stats", "zscore_40", "ts_zscore({F}, 40)"),
    ("multi_window", "short_long_diff_5_60", "ts_mean({F}, 5) - ts_mean({F}, 60)"),
    ("ts_stats", "ts_delta_10", "ts_delta({F}, 10)"),
    ("ts_stats", "rank_accel_10", "ts_delta(rank({F}), 10)"),
    # ═══ Category 12: DMA Adaptive Weighting ═══
    ("dma", "dma_corr_20", "dma({F}, abs(ts_corr({F}, returns, 20)))"),
    ("dma", "dma_ir_60", "dma({F}, clip(ts_ir({F}, 60), 0, 1))"),
    ("dma", "dma_abs_zs", "dma({F}, abs(ts_zscore({F}, 20)))"),
    # ═══ Category 13: Volume-Adjusted Factor Strength ═══
    ("volume", "vol_adj_adv20", "{F} / (adv(volume, 20) + 1e-10)"),
    ("volume", "vol_adj_amount20", "{F} / (adv(amount, 20) + 1e-10)"),
    ("volume", "vol_rank_interact", "rank({F}) * rank(adv(amount, 20))"),
    # ═══ Category 14: Log/Math Distribution Transforms ═══
    ("math", "log_abs_sign", "ln(1 + abs({F})) * sign({F})"),
    ("math", "sqrt_abs_sign", "sqrt(abs({F})) * sign({F})"),
    ("math", "log_zs_20", "ln(1 + abs(ts_zscore({F}, 20))) * sign(ts_zscore({F}, 20))"),
    ("math", "exp_tanh_zs", "tanh(exp(ts_zscore({F}, 20)) - 1)"),
    # ═══ Category 15: Forward Fill (Fundamental-Friendly) ═══
    ("backfill", "bfill_60", "ts_backfill({F}, 60)"),
    ("backfill", "bfill_delta_5", "ts_delta(ts_backfill({F}, 60), 5)"),
    ("backfill", "bfill_delta_22", "ts_delta(ts_backfill({F}, 60), 22)"),
    # ═══ Category 16: Rolling Sum Accumulation ═══
    ("accum", "accum_5", "ts_sum(ts_delta({F}, 1), 5)"),
    ("accum", "accum_20", "ts_sum(ts_delta({F}, 1), 20)"),
    (
        "accum",
        "accum_direction",
        "ts_sum(ts_delta({F}, 1), 20) / (ts_sum(abs(ts_delta({F}, 1)), 20) + 1e-10)",
    ),
]
# ═══════════════════════════════════════════════════════════════════
# Synthesis engine
# ═══════════════════════════════════════════════════════════════════


def generate_candidates(
    seed_factors: list[str],
    templates: list[tuple[str, str, str]],
) -> list[dict[str, str]]:
    out = []
    for factor in seed_factors:
        for cat, name, tmpl in templates:
            expr = tmpl.replace("{F}", factor) if "{F}" in tmpl else tmpl
            out.append(
                {
                    "category": cat,
                    "template": name,
                    "seed_factor": factor,
                    "expression": expr,
                }
            )
    return out


# ═══ Binary templates: combine TWO different seed factors ═══
BINARY_REFERENCE_FACTORS = [
    "market_cap",
    "momentum_10",
    "momentum_20",
    "volatility_60",
    "returns",
    "volatility_20",
    "amount_ma_5",
    "rsi_14",
]

BINARY_TEMPLATES: list[
    tuple[
        str,
        str,
        str("interaction", "cross_rank_mean", "vec_avg(rank({F1}), rank({F2}))"),
        (ts_regression, cross_cov_60, ts_cov({F1}, {F2}, 60)),
    ]
] = [
    # A1: residualize F1 by F2 (remove F2's information from F1)
    ("orthogonalize", "cross_resid", "vector_neut({F1}, {F2})"),
    # E1: generic interaction — both factors extreme in same direction
    ("interaction", "cross_rank_mul", "rank({F1}) * rank({F2})"),
    # E3: generic relative value — F1 minus F2 in rank space
    ("interaction", "cross_rank_sub", "rank({F1}) - rank({F2})"),
    # F1: rolling residualization — F1 unexplained by F2 over 60 days
    ("ts_regression", "cross_ts_resid", "ts_regression({F1}, {F2}, 60, 0)"),
    # F2: rolling correlation — time-varying link between two factors
    ("ts_regression", "cross_ts_corr", "ts_corr({F1}, {F2}, 60)"),
    # E2: conditional — F1 only matters when F2 is extreme
    ("trend_slope", "cross_max", "max(rank({F1}), rank({F2}))"),
    ("trend_slope", "cross_min", "min(rank({F1}), rank({F2}))"),
    ("ts_regression", "cross_resid_lead", "vector_neut({F1}, ts_delta({F2}, 5))"),
]


def generate_binary_candidates(
    seed_factors: list[str],
    reference_factors: list[str],
    templates: list[tuple[str, str, str]],
) -> list[dict[str, str]]:
    out = []
    for seed in seed_factors:
        for ref in reference_factors:
            if seed == ref:
                continue
            for cat, name, tmpl in templates:
                expr = tmpl.replace("{F1}", seed).replace("{F2}", ref)
                out.append(
                    {
                        "category": cat,
                        "template": name,
                        "seed_factor": seed,
                        "partner_factor": ref,
                        "expression": expr,
                    }
                )
    return out


def evaluate_candidate(
    expr: str,
    panel: pd.DataFrame,
    raw_columns: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> dict[str, Any] | None:
    try:
        result = evaluate_panel_expression(expr, panel, raw_columns=raw_columns)
    except Exception as e:
        logger.debug("eval fail %s: %s", expr[:40], e)
        return None
    if not isinstance(result, pd.Series) or result.notna().sum() < 50:
        return None

    if isinstance(result.index, pd.MultiIndex):
        try:
            result_wide = result.unstack("symbol")
        except Exception as e:
            logger.debug("unstack fail %s: %s", expr[:40], e)
            return None
    else:
        logger.debug("non-multiindex result: %s", expr[:40])
        return None

    score = fast_ic_eval_single(result_wide, returns, min_dates=5, min_stocks=20)
    if score is None:
        return None
    score["expression"] = expr
    return score


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Factor synthesis scan")
    parser.add_argument("--start", default="2025-08-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--n-stocks", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument(
        "--out", default="data_cache/temp/evaluation/factor_synthesis_scan.csv"
    )
    parser.add_argument("--seed-factors", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--binary",
        action="store_true",
        help="Also generate binary fusion candidates (combines two seed factors)",
    )
    parser.add_argument(
        "--binary-ref",
        nargs="*",
        default=None,
        help="Reference factors for binary templates (default: BINARY_REFERENCE_FACTORS)",
    )
    args = parser.parse_args()

    seed_factors = args.seed_factors or DEFAULT_SEED_FACTORS
    raw_factors = sorted(set(seed_factors + DEFAULT_RAW_FACTORS))
    templates = SIMPLE_TEMPLATES

    candidates = generate_candidates(seed_factors, templates)
    n_unary = len(candidates)
    logger.info(
        "Generated %d unary candidates (%d seeds × %d templates)",
        n_unary,
        len(seed_factors),
        len(templates),
    )

    if args.binary:
        ref_factors = args.binary_ref or BINARY_REFERENCE_FACTORS
        bin_candidates = generate_binary_candidates(
            seed_factors, ref_factors, BINARY_TEMPLATES
        )
        n_binary = len(bin_candidates)
        logger.info(
            "Generated %d binary candidates (%d seeds × %d ref × %d templates)",
            n_binary,
            len(seed_factors),
            len(ref_factors),
            len(BINARY_TEMPLATES),
        )
        candidates.extend(bin_candidates)
        logger.info(
            "Total: %d candidates (%d unary + %d binary)",
            len(candidates),
            n_unary,
            n_binary,
        )
    else:
        n_binary = 0

    if args.dry_run:
        print(f"# Would evaluate {n_unary} unary candidates")
        for c in candidates[:5]:
            print(
                f"  [{c['category']:14s}] {c['template']:18s} {c['seed_factor']:24s} -> {c['expression']}"
            )
        if n_binary > 0:
            print(f"# + {n_binary} binary candidates")
            for c in candidates[n_unary : n_unary + 5]:
                print(
                    f"  [{c['category']:14s}] {c['template']:18s} {c['seed_factor']:20s} × {c.get('partner_factor', ''):20s} -> {c['expression']}"
                )
            if n_binary > 5:
                print(f"  ... +{n_binary - 5} more")
        if n_unary > 5:
            print(f"  Total: {n_unary + n_binary} candidates")
        return

    panel, raw_columns, returns, _industry = load_panel(
        args.start,
        args.end,
        raw_factors,
        n_stocks=args.n_stocks,
        min_coverage=args.min_coverage,
    )

    if args.limit:
        candidates = candidates[: args.limit]

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for i, c in enumerate(candidates):
        score = evaluate_candidate(c["expression"], panel, raw_columns, returns)
        if score is None:
            continue
        row = {**c, **{k: v for k, v in score.items() if k != "expression"}}
        rows.append(row)
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(candidates) - i - 1) / rate
            logger.info(
                "  [%d/%d] %.1f/s, ETA %.0fs -- last: %s",
                i + 1,
                len(candidates),
                rate,
                eta,
                c["expression"][:40],
            )

    logger.info("Done. %d valid candidates in %.1fs", len(rows), time.time() - t0)

    if not rows:
        logger.warning("No valid candidates produced")
        return

    df = pd.DataFrame(rows)
    df["abs_icir"] = df["ic_ir"].abs() if "ic_ir" in df.columns else 0
    df = df.sort_values("abs_icir", ascending=False, na_position="last")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d rows to %s", len(df), out_path)

    print("\n=== Top 20 by |ICIR| ===")
    cols = [
        c
        for c in [
            "category",
            "template",
            "seed_factor",
            "expression",
            "ic_mean",
            "ic_ir",
            "ic_pos_ratio",
            "score",
            "n_dates",
            "n_stocks",
        ]
        if c in df.columns
    ]
    print(df[cols].head(20).to_string(index=False))

    print("\n=== By category ===")
    cat_summary = (
        df.groupby("category")
        .agg(
            n=("expression", "count"),
            icir_mean=("ic_ir", "mean"),
            icir_median=("ic_ir", "median"),
            top_score=("score", "max"),
        )
        .sort_values("top_score", ascending=False)
    )
    print(cat_summary.to_string())

    # ── Candidates meeting registration threshold (§3.3 of plan) ──
    ic_thresh = 0.02
    icir_thresh = 0.3
    pass_threshold = df[
        (df["ic_mean"].abs() > ic_thresh) & (df["ic_ir"].abs() > icir_thresh)
    ]
    if len(pass_threshold) > 0:
        print(
            f"\n=== Candidates meeting registration threshold (|IC|>{ic_thresh}, |ICIR|>{icir_thresh}) ==="
        )
        print(
            f"  Total: {len(pass_threshold)} / {len(df)} ({len(pass_threshold) / len(df) * 100:.0f}%)"
        )
        for cat in sorted(pass_threshold["category"].unique()):
            sub = pass_threshold[pass_threshold["category"] == cat]
            print(
                f"  [{cat:16s}] {len(sub):3d} candidates — best ICIR: {sub['ic_ir'].abs().max():.2f}"
            )

    print("\n--- Category 6 (composite/weighted combination) ---")
    print("  Not covered by this script. Use the CLI instead:")
    print("    analysis-v2 factor compute composite --icir 0.1 --corr 0.5 --max-k 4")
    print("  This will auto-cluster → select low-correlation factors →")
    print("  enumerate EW/ICIR/IR weighted combinations → sort by score.")


if __name__ == "__main__":
    main()
