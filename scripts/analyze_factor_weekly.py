"""
Factor Analysis: Weekly Multi-Date Deep Dive
Analyzes factor distributions, cross-day stability, anomalies, sparsity, and correlations.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ── Factor Group Definitions ────────────────────────────────────────────────
# 从 FactorRegistry 动态加载因子 category（大小写不敏感）
def _build_factor_groups() -> dict[str, list[str]]:
    """从 FactorRegistry 动态获取因子分组，字段名大小写不敏感匹配"""
    try:
        from analysis_v2.factors.base import FactorRegistry

        groups: dict[str, list[str]] = {}
        for cat in FactorRegistry.list_categories():
            factors = FactorRegistry.list_factors(cat)
            if factors:
                # 同时保留注册名和下划线版本，方便后续匹配
                groups[cat] = sorted(factors)
        return groups
    except Exception as e:
        print(f"Warning: Failed to load factor groups from registry: {e}")
        return _FALLBACK_FACTOR_GROUPS


def _get_group_for_factor(
    factor_name: str,
    factor_groups: dict[str, list[str]],
    lookup: dict[str, str],
) -> str:
    """根据因子名查找所属组（大小写不敏感）"""
    if factor_name in lookup:
        return lookup[factor_name]
    lower = factor_name.lower()
    if lower in lookup:
        return lookup[lower]
    return "unknown"


def _build_factor_lookup(
    factor_groups: dict[str, list[str]],
) -> dict[str, str]:
    """构建因子名 -> 组名的映射表（支持大小写变体）"""
    lookup: dict[str, str] = {}
    for group_name, factors in factor_groups.items():
        for f in factors:
            lookup[f] = group_name
            lookup[f.lower()] = group_name
            # 处理下划线/驼峰互换
            alt = f.replace("_", "").lower()
            if alt != f.lower():
                lookup[alt] = group_name
                lookup[f.replace("_", "").title().replace("", " ").strip()] = group_name
    return lookup


_FALLBACK_FACTOR_GROUPS: dict[str, list[str]] = {
    "value_size": [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "market_cap",
        "circulating_market_cap",
        "natural_log_of_market_cap",
        "cube_of_size",
    ],
    "momentum_roc": [
        "momentum_10",
        "momentum_20",
        "roc_6",
        "roc_12",
        "roc_20",
    ],
    "moving_avg": [
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_60",
        "ma_120",
        "ema_5",
        "ema_12",
        "ema_26",
    ],
    "macd": [
        "macd_dif",
        "macd_dea",
        "macd_hist",
    ],
    "oscillator": [
        "rsi_6",
        "rsi_14",
        "kdj_k",
        "kdj_d",
        "kdj_j",
        "bias_5",
        "bias_10",
        "bias_20",
    ],
    "bollinger": [
        "boll_mid",
        "boll_upper",
        "boll_lower",
    ],
    "volume": [
        "vol_ma_5",
        "vol_ma_10",
        "vol_ma_20",
        "amount_ma_5",
        "amount_ma_10",
        "amount_ma_20",
    ],
    "volatility": [
        "atr_14",
        "volatility_20",
        "volatility_60",
    ],
}


# ── Config ──────────────────────────────────────────────────────────────────
DATES = [
    "2026-04-28",
    "2026-04-29",
    "2026-04-30",
    "2026-05-06",
    "2026-05-07",
    "2026-05-08",
    "2026-05-11",
]

BASE_PATH = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors/2026")
OUTPUT_PATH = Path("/Users/fengzhi/Downloads/git2/analysis_v2/output")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ── Key factor families to highlight ─────────────────────────────────────────
KEY_FACTORS = [
    "kdj",
    "talib_MACD",
    "talib_MACD_signal",
    "talib_MACD_hist",
    "boll_lower",
    "boll_upper",
    "boll_mid",
    "boll_width",
    "boll_down_ratio",
    "boll_up_ratio",
    "bias_5",
    "bias_10",
    "bias_12",
    "bias_20",
    "bias_60",
    "momentum_10",
    "momentum_acceleration",
    "rsi_6",
    "rsi_14",
    "cci_10",
    "cci_15",
    "cci_20",
    "atr_6",
    "atr_14",
    "macdc",
    "ar",
    "br",
    "mass",
    "psy",
    "roc_6",
    "roc_10",
    "roc_20",
    "roc_60",
    "roc_120",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "vstd_10",
    "vstd_20",
    "vroc_6",
    "vroc_12",
    "tvma_6",
    "tvma_20",
    "tvstd_6",
    "tvstd_20",
    "vmacd",
    "vema_5",
    "vema_10",
    "vema_12",
    "vema_26",
    "gs_cagr",
    "gs_rolling_sharpe",
    "gs_volatility",
    "gs_cumulative_returns",
    "gs_max_drawdown",
    "ai_val_upside_pct",
    "ai_val_confidence",
    "ai_reg_state_id",
    "ai_reg_confidence",
    "ai_reg_liquidity_prob",
    "ai_reg_earnings_prob",
    "ai_reg_riskoff_prob",
    "ai_earn_surprise",
    "ai_earn_continuation",
    "ai_flow_quality",
    "ai_flow_regime_id",
    "ai_flow_stability",
    "ai_foren_fragility",
    "ai_foren_goodwill_risk",
    "ai_foren_receivables_risk",
    "pvOL4",
    "pvol5",
    "davol_5",
    "davol_10",
    "davol_20",
    "trix_5",
    "trix_10",
    "EMAC_5",
    "EMAC_12",
    "EMAC_26",
    "EMAC_60",
    "EMA_5",
    "EMA_10",
    "EMA_26",
    "EMA_60",
    "EMA_120",
    "ma_5",
    "ma_10",
    "ma_20",
    "ma_60",
    "ma_120",
]


# ── Load Data ─────────────────────────────────────────────────────────────────
def load_day(date_str: str) -> pd.DataFrame:
    path = BASE_PATH / date_str / "factors.parquet"
    df = pd.read_parquet(path)
    # Normalize: ensure symbol is string, drop duplicate date col if present
    df["date"] = df["date"].astype(str)
    df["symbol"] = df["symbol"].astype(str)
    # Drop any duplicate columns
    return df.loc[:, ~df.columns.duplicated()]


def get_factor_cols(df: pd.DataFrame) -> list[str]:
    """Everything except date, symbol, or sub-columns is a factor."""
    return [c for c in df.columns if c not in ("date", "symbol")]


# ── 1. Distribution per day ───────────────────────────────────────────────────
def compute_distributions(
    dfs: dict[str, pd.DataFrame], factor_cols: list[str]
) -> pd.DataFrame:
    """
    For each date and factor, compute mean/std/min/max/count/nulls.
    Use only KEY_FACTORS subset if available, else first 50 factor cols.
    """
    available = [f for f in KEY_FACTORS if f in factor_cols]
    if len(available) < 10:
        available = factor_cols[:50]

    records = []
    for date, df in dfs.items():
        for col in available:
            if col not in df.columns:
                continue
            s = df[col].dropna()
            if len(s) == 0:
                continue
            records.append(
                {
                    "date": date,
                    "factor": col,
                    "count": len(s),
                    "null_pct": (1 - len(s) / len(df)) * 100,
                    "mean": s.mean(),
                    "std": s.std(),
                    "min": s.min(),
                    "q25": s.quantile(0.25),
                    "q50": s.quantile(0.50),
                    "q75": s.quantile(0.75),
                    "max": s.max(),
                    "skew": s.skew(),
                    "kurtosis": s.kurtosis(),
                }
            )
    return pd.DataFrame(records)


# ── 2. Cross-day Spearman correlation ─────────────────────────────────────────
def compute_cross_day_correlations(
    dfs: dict[str, pd.DataFrame],
    ordered_dates: list[str],
    factor_cols: list[str],
) -> pd.DataFrame:
    """
    For consecutive day pairs, compute Spearman rank correlation across
    all overlapping symbols.
    """
    rows = []
    pairs = list(zip(ordered_dates[:-1], ordered_dates[1:], strict=False))
    for d1, d2 in pairs:
        df1 = dfs[d1].set_index("symbol")
        df2 = dfs[d2].set_index("symbol")
        common = df1.index.intersection(df2.index)
        for col in factor_cols:
            if col not in df1.columns or col not in df2.columns:
                continue
            s1 = df1.loc[common, col].dropna()
            s2 = df2.loc[common, col].dropna()
            idx = s1.index.intersection(s2.index)
            if len(idx) < 30:
                continue
            x, y = s1.loc[idx].values, s2.loc[idx].values
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rho, pval = stats.spearmanr(x, y)
            rows.append(
                {
                    "date_pair": f"{d1} → {d2}",
                    "factor": col,
                    "n_overlap": len(idx),
                    "spearman_rho": rho,
                    "p_value": pval,
                    "abs_rho": abs(rho),
                }
            )
    return pd.DataFrame(rows)


def aggregate_pairwise_stability(corr_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean/abs Spearman across all pairs per factor."""
    agg = (
        corr_df.groupby("factor")
        .agg(
            mean_rho=("spearman_rho", "mean"),
            min_rho=("spearman_rho", "min"),
            max_rho=("spearman_rho", "max"),
            mean_abs_rho=("abs_rho", "mean"),
            min_abs_rho=("abs_rho", "min"),
            count_pairs=("date_pair", "count"),
            min_p_value=("p_value", "min"),
        )
        .reset_index()
    )
    agg["stability_flag"] = agg["min_rho"].apply(
        lambda x: "NEGATIVE" if x < 0 else ("LOW" if x < 0.5 else "OK")
    )
    return agg.sort_values("mean_abs_rho")


# ── 3. Anomaly detection ───────────────────────────────────────────────────────
def detect_anomalies(
    combined: pd.DataFrame, factor_cols: list[str], threshold: float = 3.0
) -> dict[str, pd.DataFrame]:
    """
    For each date, compute z-scores vs the 7-day pooled mean/std per factor,
    then flag rows where |z| > threshold.
    Returns dict {date: anomaly_df}
    """
    # Pool all days to get global mean/std per factor
    global_stats = {}
    for col in factor_cols:
        series = combined[col].dropna()
        if len(series) > 0:
            global_stats[col] = {"mean": series.mean(), "std": series.std()}

    results = {}
    for date in combined["date"].unique():
        day_df = combined[combined["date"] == date].copy()
        flagged = []
        for col in factor_cols:
            if col not in global_stats:
                continue
            gs = global_stats[col]
            if gs["std"] == 0:
                continue
            z = (day_df[col] - gs["mean"]) / gs["std"]
            mask = z.abs() > threshold
            for sym, zval in zip(day_df.loc[mask, "symbol"], z[mask], strict=False):
                flagged.append(
                    {
                        "date": date,
                        "symbol": sym,
                        "factor": col,
                        "z_score": zval,
                        "raw_value": day_df.loc[day_df["symbol"] == sym, col].values[0],
                    }
                )
        results[date] = pd.DataFrame(flagged)
    return results


def per_date_top_anomalies(
    anomaly_results: dict[str, pd.DataFrame], top_n: int = 5
) -> dict[str, pd.DataFrame]:
    """Get top-N most extreme anomalies per date by |z_score|."""
    out = {}
    for date, df in anomaly_results.items():
        if len(df) == 0:
            out[date] = pd.DataFrame()
            continue
        top = df.copy()
        top["abs_z"] = top["z_score"].abs()
        top = top.sort_values("abs_z", ascending=False).head(top_n)
        out[date] = top
    return out


# ── 4. Sparsity patterns ──────────────────────────────────────────────────────
def compute_sparsity(
    dfs: dict[str, pd.DataFrame], factor_cols: list[str]
) -> pd.DataFrame:
    """
    Compute null-rate per factor per day, then summarize across days.
    """
    records = []
    for date, df in dfs.items():
        total = len(df)
        for col in factor_cols:
            if col not in df.columns:
                continue
            null_pct = df[col].isna().sum() / total * 100
            records.append({"date": date, "factor": col, "null_pct": null_pct})

    long_df = pd.DataFrame(records)
    # Aggregate across days per factor
    agg = (
        long_df.groupby("factor")
        .agg(
            mean_null_pct=("null_pct", "mean"),
            max_null_pct=("null_pct", "max"),
            min_null_pct=("null_pct", "min"),
            days_with_data=("null_pct", lambda x: (x < 100).sum()),
        )
        .reset_index()
    )
    agg["sparsity_group"] = agg["mean_null_pct"].apply(
        lambda x: (
            "Dense (<5%)"
            if x < 5
            else (
                "Sparse (5-50%)"
                if x < 50
                else ("Very Sparse (50-95%)" if x < 95 else "Nearly Empty (>95%)")
            )
        )
    )
    return agg.sort_values("mean_null_pct")


# ── Report Writing ────────────────────────────────────────────────────────────
def fmt_table(df: pd.DataFrame, cols: list[str], max_rows: int = 20) -> str:
    """Format a DataFrame slice as markdown table."""
    display = df[cols].head(max_rows).copy()
    for col in display.select_dtypes(include=np.number).columns:
        display[col] = display[col].apply(
            lambda x: f"{x:.4f}" if abs(x) < 100 else f"{x:.2f}"
        )
    return display.to_markdown(index=False)


def write_report(
    dist_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    anomaly_results: dict[str, pd.DataFrame],
    top_anomalies: dict[str, pd.DataFrame],
    sparsity_df: pd.DataFrame,
    dfs: dict[str, pd.DataFrame],
    ordered_dates: list[str],
    factor_cols: list[str],
    factor_corr_result: dict | None = None,
    factor_groups: dict[str, list[str]] | None = None,
):
    """Assemble the full markdown report."""

    lines = []
    W = "=" * 80

    def h1(text):
        lines.append(f"\n## {text}\n")

    def h2(text):
        lines.append(f"\n### {text}\n")

    def h3(text):
        lines.append(f"\n#### {text}\n")

    def p(text):
        lines.append(f"{text}\n")

    def code_block(content):
        lines.append(f"```\n{content}\n```\n")

    # ── Header ─────────────────────────────────────────────────────────────────
    lines.append("# Factor Analysis Report: Weekly Multi-Date Deep Dive\n")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"**Dates analyzed:** {', '.join(ordered_dates)}\n")
    lines.append(f"**Total trading days:** {len(ordered_dates)}\n")
    n_stocks = {d: len(dfs[d]) for d in ordered_dates}
    lines.append(
        "**Stock count per day:** "
        + ", ".join(f"{d}={n}" for d, n in n_stocks.items())
        + "\n"
    )

    # ── Section 1: Data Overview ─────────────────────────────────────────────
    h1("1. Data Overview")
    total_cols = len(get_factor_cols(list(dfs.values())[0]))
    lines.append(f"Total factor columns per day: **{total_cols}**\n")
    # Symbols overlap
    all_symbols = set()
    for df in dfs.values():
        all_symbols |= set(df["symbol"])
    lines.append(f"Total unique symbols across all days: **{len(all_symbols)}**\n")

    # ── Section 2: Factor Distributions ─────────────────────────────────────
    h1("2. Factor Distributions per Day")

    # Pick a representative set of key factors that exist in the data
    sample_factors = [f for f in KEY_FACTORS if f in dist_df["factor"].unique()][:30]
    if len(sample_factors) < 10:
        sample_factors = dist_df["factor"].unique()[:30]

    for factor in sample_factors[:15]:
        factor_data = dist_df[dist_df["factor"] == factor]
        if len(factor_data) == 0:
            continue
        h3(f"**{factor}**")
        tbl = factor_data[
            ["date", "count", "mean", "std", "min", "max", "null_pct"]
        ].copy()
        tbl["mean"] = tbl["mean"].apply(lambda x: f"{x:.4f}")
        tbl["std"] = tbl["std"].apply(lambda x: f"{x:.4f}")
        tbl["min"] = tbl["min"].apply(lambda x: f"{x:.4f}")
        tbl["max"] = tbl["max"].apply(lambda x: f"{x:.4f}")
        tbl["null_pct"] = tbl["null_pct"].apply(lambda x: f"{x:.2f}%")
        lines.append(tbl.to_markdown(index=False) + "\n")

    # Stability summary across days
    h2("Cross-factor stability (mean std across days)")
    stability_summary = (
        dist_df.groupby("factor")
        .agg(
            cv=("std", "mean"),
            mean_mean=("mean", "mean"),
            mean_null_pct=("null_pct", "mean"),
            n_days=("date", "count"),
        )
        .reset_index()
    )
    # CV = coefficient of variation = std/mean (for scale-free comparison)
    stability_summary["cv"] = stability_summary.apply(
        lambda r: r["cv"] / abs(r["mean_mean"]) if r["mean_mean"] != 0 else np.nan,
        axis=1,
    )
    stability_summary = stability_summary.sort_values("cv")
    lines.append(
        "*(CV = coefficient of variation = mean(std)/|mean(mean)|; lower = more stable)*\n"
    )
    lines.append(
        stability_summary[["factor", "mean_mean", "cv", "mean_null_pct", "n_days"]]
        .head(25)
        .to_markdown(index=False)
        + "\n"
    )

    # ── Section 3: Cross-Day Stability ─────────────────────────────────────────
    h1("3. Cross-Day Spearman Correlation (Rank Stability)")

    lines.append(
        "Spearman rank correlation between consecutive trading days measures how "
        "stable the factor's cross-sectional ranking is. "
        "Values near 1.0 = identical rankings; near 0 = rankings shuffled; negative = inverted.\n"
    )

    h2("3.1 Per-pair correlations (sample factors)")
    sample_for_corr = [f for f in sample_factors if f in corr_df["factor"].unique()][
        :20
    ]
    corr_sample = corr_df[corr_df["factor"].isin(sample_for_corr)][
        ["date_pair", "factor", "n_overlap", "spearman_rho", "p_value"]
    ].copy()
    corr_sample["spearman_rho"] = corr_sample["spearman_rho"].apply(
        lambda x: f"{x:.4f}"
    )
    lines.append(corr_sample.head(40).to_markdown(index=False) + "\n")

    h2("3.2 Aggregate stability per factor (across all pairs)")
    lines.append(
        "Interpretation:\n"
        "- **OK**: min rho >= 0.5 — rankings stay stable across all pairs\n"
        "- **LOW**: min rho in [0, 0.5) — some day-pairs show degraded stability\n"
        "- **NEGATIVE**: min rho < 0 — ranking inversions detected (potential data issue)\n"
    )

    # Show most unstable
    unstable = stability_df[stability_df["stability_flag"].isin(["NEGATIVE", "LOW"])]
    if len(unstable) > 0:
        h3("Factors with LOW or NEGATIVE stability")
        lines.append(
            unstable[
                [
                    "factor",
                    "mean_rho",
                    "min_rho",
                    "max_rho",
                    "count_pairs",
                    "stability_flag",
                ]
            ].to_markdown(index=False)
            + "\n"
        )

    h3("Top 20 most stable factors")
    stable = stability_df[stability_df["stability_flag"] == "OK"].head(20)
    lines.append(
        stable[["factor", "mean_rho", "min_rho", "max_rho", "count_pairs"]].to_markdown(
            index=False
        )
        + "\n"
    )

    # Day-to-day transition analysis
    h2("3.3 Day-of-week effect on stability")
    # Annotate dates with day of week
    dow_map = {}
    for d in ordered_dates:
        dow = pd.Timestamp(d).day_name()
        dow_map[d] = dow
    corr_df["dow_from"] = corr_df["date_pair"].apply(
        lambda x: dow_map.get(x.split(" → ")[0], "")
    )
    corr_df["dow_to"] = corr_df["date_pair"].apply(
        lambda x: dow_map.get(x.split(" → ")[1], "")
    )

    dow_effect = (
        corr_df.groupby("date_pair")
        .agg(
            median_rho=("spearman_rho", "median"),
            mean_rho=("spearman_rho", "mean"),
            n=("factor", "count"),
        )
        .reset_index()
    )
    dow_effect["dow_from"] = dow_effect["date_pair"].apply(
        lambda x: dow_map.get(x.split(" → ")[0], "")
    )
    dow_effect["dow_to"] = dow_effect["date_pair"].apply(
        lambda x: dow_map.get(x.split(" → ")[1], "")
    )
    lines.append(
        dow_effect[
            ["date_pair", "dow_from", "dow_to", "median_rho", "mean_rho", "n"]
        ].to_markdown(index=False)
        + "\n"
    )
    lines.append(
        "*(Note: Mon→Tue spans the weekend — typically more regime shift than intraday transitions)*\n"
    )

    # ── Section 4: Anomaly Detection ───────────────────────────────────────────
    h1("4. Anomaly Detection (z-score > 3 or < -3 vs 7-day mean)")

    total_anomalies = sum(len(df) for df in anomaly_results.values())
    lines.append(
        f"Total anomaly-flagged (symbol, factor) pairs across all days: **{total_anomalies}**\n"
    )

    h2("4.1 Anomaly count per date")
    anom_counts = pd.DataFrame(
        [(d, len(df)) for d, df in anomaly_results.items()],
        columns=["date", "anomaly_count"],
    )
    lines.append(anom_counts.to_markdown(index=False) + "\n")

    h2("4.2 Top 5 most extreme anomalies per date")
    for date in ordered_dates:
        top = top_anomalies.get(date)
        if top is None or len(top) == 0:
            lines.append(f"**{date}**: No anomalies detected.\n")
            continue
        lines.append(f"\n**{date}**\n")
        top_d = top[["symbol", "factor", "z_score", "raw_value"]].copy()
        top_d["raw_value"] = top_d["raw_value"].apply(lambda x: f"{x:.4f}")
        top_d["z_score"] = top_d["z_score"].apply(lambda x: f"{x:.4f}")
        lines.append(top_d.to_markdown(index=False) + "\n")

    h2("4.3 Most frequently anomalous factors (across all days)")
    all_anomalies = pd.concat(list(anomaly_results.values()), ignore_index=True)
    freq_anom = (
        all_anomalies.groupby("factor")
        .agg(
            n_anomalies=("factor", "count"),
            mean_abs_z=("z_score", lambda x: x.abs().mean()),
        )
        .reset_index()
        .sort_values("n_anomalies", ascending=False)
    )
    lines.append(freq_anom.head(20).to_markdown(index=False) + "\n")

    # ── Section 5: Sparsity Patterns ──────────────────────────────────────────
    h1("5. Factor Sparsity Patterns")

    for group_name, group_df in sparsity_df.groupby("sparsity_group"):
        lines.append(f"\n**Group: {group_name}** ({len(group_df)} factors)\n")
        lines.append(
            group_df[["factor", "mean_null_pct", "max_null_pct", "days_with_data"]]
            .head(15)
            .to_markdown(index=False)
            + "\n"
        )

    h2("5.1 Sparsity summary statistics")
    lines.append(
        f"Total factors analyzed: {len(sparsity_df)}\n\n"
        f"- Dense (<5% null):   {(sparsity_df['sparsity_group'] == 'Dense (<5%)').sum()} factors\n"
        f"- Sparse (5-50%):     {(sparsity_df['sparsity_group'] == 'Sparse (5-50%)').sum()} factors\n"
        f"- Very Sparse (50-95%): {(sparsity_df['sparsity_group'] == 'Very Sparse (50-95%)').sum()} factors\n"
        f"- Nearly Empty (>95%): {(sparsity_df['sparsity_group'] == 'Nearly Empty (>95%)').sum()} factors\n"
    )

    # ── Section 6: Key Observations ────────────────────────────────────────────
    h1("6. Key Observations & Insights")

    # 6a. Factor families that move together
    h2("6.1 Factor families that co-move")
    # Use the last day pair to identify families
    last_pair = corr_df[corr_df["date_pair"] == corr_df["date_pair"].iloc[-1]].copy()
    # Correlate factor means across days
    mean_by_day = (
        dist_df.groupby(["date", "factor"]).agg(m=("mean", "first")).reset_index()
    )
    pivot_mean = mean_by_day.pivot(index="factor", columns="date", values="m")
    # Keep factors with low sparsity
    dense_factors = sparsity_df[sparsity_df["sparsity_group"] == "Dense (<5%)"][
        "factor"
    ].tolist()
    pivot_dense = pivot_mean.loc[
        [f for f in dense_factors if f in pivot_mean.index]
    ].dropna()
    if len(pivot_dense) > 5:
        # Compute correlation of means across days between all dense factors
        corr_matrix = pivot_dense.T.corr().abs()
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.9:
                    high_corr_pairs.append(
                        (
                            corr_matrix.columns[i],
                            corr_matrix.columns[j],
                            corr_matrix.iloc[i, j],
                        )
                    )
        if high_corr_pairs:
            lines.append(
                "Factor pairs with >0.9 mean-correlation across days "
                "(suggesting they are near-duplicates):\n"
            )
            pair_df = pd.DataFrame(
                high_corr_pairs, columns=["factor_a", "factor_b", "corr"]
            )
            lines.append(pair_df.to_markdown(index=False) + "\n")
        else:
            lines.append("No near-duplicate factor pairs (corr > 0.9) detected.\n")
    else:
        lines.append("Insufficient dense factors for family analysis.\n")

    # 6b. Day-of-week effect
    h2("6.2 Day-of-week effects")
    # Aggregate mean per factor per day, then look at Monday vs other days
    dist_pivot = dist_df.pivot(index="date", columns="factor", values="mean")
    monday_dates = [d for d in ordered_dates if dow_map.get(d) == "Monday"]
    other_dates = [d for d in ordered_dates if dow_map.get(d) != "Monday"]
    if monday_dates:
        monday_means = dist_pivot.loc[monday_dates].mean()
        other_means = dist_pivot.loc[other_dates].mean()
        dow_effect = (
            ((monday_means - other_means) / other_means.abs())
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        strongest_dow = dow_effect.abs().sort_values(ascending=False).head(10)
        lines.append(
            "Factors with strongest Monday-vs-other-days relative difference:\n"
        )
        lines.append(
            pd.DataFrame(
                {
                    "factor": strongest_dow.index,
                    "monday_diff_pct": strongest_dow.values,
                }
            ).to_markdown(index=False)
            + "\n"
        )

    # 6c. Weekend effect on stability
    h2("6.3 Weekend gap effect on cross-day stability")
    weekend_pairs = [
        f"{d1} → {d2}"
        for d1, d2 in zip(ordered_dates[:-1], ordered_dates[1:], strict=False)
        if dow_map.get(d1) in ("Friday", "Thursday")
        and dow_map.get(d2) in ("Monday", "Tuesday")
    ]
    weekday_pairs = [
        f"{d1} → {d2}"
        for d1, d2 in zip(ordered_dates[:-1], ordered_dates[1:], strict=False)
        if dow_map.get(d1) not in ("Friday", "Thursday")
        and dow_map.get(d2) not in ("Monday", "Tuesday")
    ]
    weekend_corr = corr_df[corr_df["date_pair"].isin(weekend_pairs)]["spearman_rho"]
    weekday_corr = corr_df[corr_df["date_pair"].isin(weekday_pairs)]["spearman_rho"]
    lines.append(
        f"- Weekend-transition pairs (e.g. Fri→Mon): mean rho = **{weekend_corr.mean():.4f}** "
        f"(n={len(weekend_corr)})\n"
    )
    lines.append(
        f"- Intraday/weekly pairs: mean rho = **{weekday_corr.mean():.4f}** "
        f"(n={len(weekday_corr)})\n"
    )
    if len(weekend_corr) > 0 and len(weekday_corr) > 0:
        stat, pval = stats.mannwhitneyu(weekend_corr, weekday_corr, alternative="less")
        lines.append(
            f"- Mann-Whitney U test (weekend < weekday): stat={stat:.1f}, p={pval:.4f}\n"
        )

    # 6d. AI factors behavior
    h2("6.4 AI-reg factors stability")
    ai_factors = [f for f in factor_cols if f.startswith("ai_")]
    ai_stability = stability_df[stability_df["factor"].isin(ai_factors)]
    if len(ai_stability) > 0:
        lines.append(f"Analyzed {len(ai_factors)} AI factors.\n")
        lines.append(
            ai_stability[["factor", "mean_rho", "stability_flag"]]
            .head(20)
            .to_markdown(index=False)
            + "\n"
        )
        ai_unstable = ai_stability[ai_stability["stability_flag"] != "OK"]
        if len(ai_unstable) > 0:
            lines.append(
                f"**{len(ai_unstable)} AI factors show LOW/NEGATIVE stability** — "
                "these AI probabilities may be recalculated daily with model updates.\n"
            )
    else:
        lines.append("No AI factor columns detected in this dataset.\n")

    # 6e. Growth/Sentiment factors behavior
    h2("6.5 Growth & Sentiment (gs_*) factor behavior")
    gs_factors = [f for f in factor_cols if f.startswith("gs_")]
    gs_dist = dist_df[dist_df["factor"].isin(gs_factors)]
    if len(gs_dist) > 0:
        gs_summary = (
            gs_dist.groupby("factor")
            .agg(
                overall_mean=("mean", "mean"),
                overall_std=("std", "mean"),
                cross_day_cv=(
                    "mean",
                    lambda x: x.std() / abs(x.mean()) if x.mean() != 0 else np.nan,
                ),
            )
            .reset_index()
            .sort_values("overall_std", ascending=False)
        )
        lines.append(
            gs_summary[["factor", "overall_mean", "overall_std"]]
            .head(15)
            .to_markdown(index=False)
            + "\n"
        )

    # ── Footer ────────────────────────────────────────────────────────────────
    h1("7. Appendix: Methodology")
    lines.append(
        "- **Spearman correlation**: rank-correlation across overlapping symbols between consecutive days\n"
        "- **z-score anomaly**: (value - 7-day global mean) / 7-day global std; flagged if |z| > 3\n"
        "- **Sparsity**: null_pct = null count / total rows per day\n"
        "- **CV (coefficient of variation)**: mean(std across days) / |mean(mean across days)|\n"
        "- **Factor correlation**: daily cross-sectional Spearman, then time-averaged\n"
        "- **Data source**: `data_cache/factors/YYYY/MM-DD/factors.parquet`\n"
    )

    # ── Section 8: Factor Correlations ────────────────────────────────────────
    if factor_corr_result:
        h1("8. Factor Correlation Analysis (Intra-Group & Inter-Group)")

        lines.append(
            f"Analyzed **{factor_corr_result['overall']['n_factors']}** factors over "
            f"**{factor_corr_result['overall']['n_dates']}** trading days.\n"
        )

        h2("8.1 Overall Statistics")
        lines.append(
            f"- Mean absolute correlation: **{factor_corr_result['overall']['mean_abs_corr']:.4f}**\n"
            f"- Mean correlation: **{factor_corr_result['overall']['mean_corr']:.4f}**\n"
            f"- Max correlation: **{factor_corr_result['overall']['max_corr']:.4f}**\n"
            f"- Min correlation: **{factor_corr_result['overall']['min_corr']:.4f}**\n"
            f"- Pairs with |corr| > 0.7: **{factor_corr_result['overall']['high_corr_pairs_0.7']}**\n"
            f"- Pairs with |corr| > 0.5: **{factor_corr_result['overall']['high_corr_pairs_0.5']}**\n"
        )

        h2("8.2 Intra-Group Correlation (within each group)")
        lines.append(
            "High intra-group correlation indicates factors in the same group are redundant.\n"
        )
        intra_df = pd.DataFrame(
            [
                {
                    "group": g,
                    "n_factors": d["n_factors"],
                    "mean": d["mean"],
                    "mean_abs": d["mean_abs"],
                    "max": d["max"],
                    "min": d["min"],
                    "high_pairs_0.7": d["high_corr_pairs"],
                }
                for g, d in factor_corr_result.get("intra_group", {}).items()
            ]
        )
        if len(intra_df) > 0:
            intra_df = intra_df.sort_values("mean_abs", ascending=False)
            lines.append(intra_df.to_markdown(index=False) + "\n")

        h2("8.3 Inter-Group Correlation (between groups)")
        lines.append(
            "High inter-group correlation suggests different groups capture similar signals.\n"
        )
        inter_matrix = factor_corr_result.get("inter_group", {}).get("matrix")
        if inter_matrix is not None:
            lines.append(
                f"Mean inter-group correlation: **{factor_corr_result['inter_group']['mean']:.4f}**\n\n"
            )
            lines.append("**Correlation Matrix:**\n")
            lines.append(inter_matrix.to_markdown() + "\n")

        h2("8.4 High Correlation Pairs (|corr| > 0.7)")
        high_pairs = factor_corr_result.get("high_pairs", [])
        if high_pairs:
            # Build lookup for factor groups (passed from caller)
            lookup: dict[str, str] = {}
            if factor_groups:
                for g, fs in factor_groups.items():
                    for f in fs:
                        lookup[f] = g
                        lookup[f.lower()] = g

            pair_rows = []
            for f1, f2, corr in high_pairs:
                # Determine which group each factor belongs to
                g1 = lookup.get(f1, lookup.get(f1.lower(), "unknown"))
                g2 = lookup.get(f2, lookup.get(f2.lower(), "unknown"))
                pair_rows.append(
                    {
                        "factor_a": f1,
                        "group_a": g1,
                        "factor_b": f2,
                        "group_b": g2,
                        "corr": corr,
                    }
                )
            pair_df = pd.DataFrame(pair_rows)
            lines.append(pair_df.to_markdown(index=False) + "\n")
        else:
            lines.append("No pairs with |corr| > 0.7 found.\n")

        h2("8.5 Key Observations")
        # Identify most problematic groups
        if intra_df is not None and len(intra_df) > 0:
            most_redundant = intra_df.nlargest(3, "mean_abs")
            lines.append(
                "**Most redundant groups (highest intra-group correlation):**\n"
            )
            for _, row in most_redundant.iterrows():
                lines.append(
                    f"- **{row['group']}**: mean |corr| = {row['mean_abs']:.3f}, {row['high_pairs_0.7']} high-corr pairs\n"
                )

            # Identify cross-group correlations
            if inter_matrix is not None:
                # Find max off-diagonal values
                max_vals = []
                for g1 in inter_matrix.index:
                    for g2 in inter_matrix.columns:
                        if g1 != g2:
                            v = inter_matrix.loc[g1, g2]
                            if not np.isnan(v):
                                max_vals.append((g1, g2, v))
                max_vals.sort(key=lambda x: -abs(x[2]))
                if max_vals:
                    lines.append("\n**Highest inter-group correlations:**\n")
                    for g1, g2, v in max_vals[:5]:
                        lines.append(f"- **{g1}** <-> **{g2}**: {v:.3f}\n")

    report_text = "\n".join(lines)
    out_path = OUTPUT_PATH / "factor_analysis_weekly.md"
    out_path.write_text(report_text)
    print(f"Report written to: {out_path}")
    return out_path


# ── 5. Factor Correlations (intra-group & inter-group) ──────────────────────
def compute_factor_correlations(
    dfs: dict[str, pd.DataFrame],
    factor_groups: dict[str, list[str]],
) -> dict:
    """
    Compute intra-group and inter-group factor correlations.
    For each date, compute cross-sectional Spearman correlation for all factors,
    then average over time. Supports case-insensitive factor name matching.
    """
    results: dict = {"overall": {}, "intra_group": {}, "inter_group": {}}

    # Build factor-to-group lookup (case-insensitive)
    factor_to_group: dict[str, str] = {}
    for group_name, factors in factor_groups.items():
        for f in factors:
            factor_to_group[f] = group_name
            factor_to_group[f.lower()] = group_name

    # Collect all factors from data
    all_data_factors: set[str] = set()
    for df in dfs.values():
        all_data_factors.update(get_factor_cols(df))

    # Map data factors to their groups (case-insensitive)
    data_to_group: dict[str, str] = {}
    for f in all_data_factors:
        if f in factor_to_group:
            data_to_group[f] = factor_to_group[f]
        elif f.lower() in factor_to_group:
            data_to_group[f] = factor_to_group[f.lower()]

    # Map data factors to their groups (case-insensitive)
    data_to_group: dict[str, str] = {}
    for f in all_data_factors:
        if f in factor_to_group:
            data_to_group[f] = factor_to_group[f]
        elif f.lower() in factor_to_group:
            data_to_group[f] = factor_to_group[f.lower()]

    # Get grouped factors that exist in data
    grouped_in_data = [f for f in all_data_factors if f in data_to_group]

    print(
        f"    Grouped factors in data: {len(grouped_in_data)}/{len(all_data_factors)}"
    )

    # === 新策略：按组处理，每个组单独构建面板 ===
    # 对于每个因子，记录它有数据的日期
    factor_dates: dict[str, set[str]] = {}
    for factor in grouped_in_data:
        dates_with_data = set()
        for date, df in dfs.items():
            if factor in df.columns and df[factor].notna().any():
                dates_with_data.add(date)
        factor_dates[factor] = dates_with_data

    # 按组统计
    groups_stats: dict[str, dict] = {}
    for group_name, factors in factor_groups.items():
        avail = [f for f in factors if factor_dates.get(f)]
        n_dates = [len(factor_dates[f]) for f in avail]
        groups_stats[group_name] = {
            "n_factors": len(avail),
            "avg_dates": sum(n_dates) / len(n_dates) if n_dates else 0,
            "min_dates": min(n_dates) if n_dates else 0,
        }

    # 按组过滤：至少 2 个因子有数据
    groups_with_data = {
        g: [f for f in fs if f in factor_dates and len(factor_dates[f]) >= 1]
        for g, fs in factor_groups.items()
    }
    groups_with_data = {g: fs for g, fs in groups_with_data.items() if len(fs) >= 2}

    print(f"    Groups with 2+ factors: {len(groups_with_data)}")

    if len(groups_with_data) < 2:
        print("    WARNING: <2 groups with data, skipping correlation")
        return results

    # === 构建所有可用的因子面板 ===
    # 对每个因子，只用有数据的日期
    factor_panels: dict[str, pd.DataFrame] = {}
    for factor in grouped_in_data:
        if factor not in data_to_group:
            continue
        panels = []
        for date in factor_dates.get(factor, set()):
            if date not in dfs:
                continue
            df = dfs[date]
            if factor not in df.columns:
                continue
            day_df = df.set_index("symbol")[[factor]].dropna()
            if len(day_df) > 0:
                day_df = day_df.rename(columns={factor: date})
                panels.append(day_df)
        if panels:
            combined = pd.concat(panels, axis=1)
            factor_panels[factor] = combined.T  # date x symbol

    print(f"    Factor panels built: {len(factor_panels)}")
    if len(factor_panels) < 2:
        print("    WARNING: <2 factor panels, skipping correlation")
        return results

    # === 计算每日相关性 ===
    # 获取所有有数据的日期
    all_dates = set()
    for panel in factor_panels.values():
        all_dates.update(panel.index)
    all_dates = sorted(all_dates)
    print(f"    Total dates with data: {len(all_dates)}")

    # 对每个日期，计算该日期有数据的因子之间的相关性
    daily_corrs = []
    daily_info = []
    for date in all_dates:
        values = {}
        for factor, panel in factor_panels.items():
            if date in panel.index:
                row = panel.loc[date]
                values[factor] = row

        if len(values) < 2:
            continue

        df = pd.DataFrame(values)
        # Drop symbols with too many NaNs
        df = df.dropna(thresh=max(2, len(df.columns) * 0.5))
        if len(df) < 10:
            continue

        corr = df.corr(method="spearman")
        daily_corrs.append(corr)
        daily_info.append(
            {"date": date, "n_factors": len(values), "n_symbols": len(df)}
        )

    if not daily_corrs:
        print("    WARNING: No valid daily correlations, skipping")
        return results

    print(f"    Daily correlations computed: {len(daily_corrs)}")

    # Average correlation matrix
    avg_corr = sum(daily_corrs) / len(daily_corrs)
    avg_corr = avg_corr.fillna(0)
    np.fill_diagonal(avg_corr.values, 1.0)

    # Overall statistics (基于有交集的因子对)
    upper = np.triu_indices(len(avg_corr), k=1)
    corr_vals = avg_corr.values[upper]
    valid_vals = corr_vals[~np.isnan(corr_vals)]

    results["overall"] = {
        "mean_corr": float(np.nanmean(valid_vals)),
        "mean_abs_corr": float(np.nanmean(np.abs(valid_vals))),
        "max_corr": float(np.nanmax(valid_vals)),
        "min_corr": float(np.nanmin(valid_vals)),
        "high_corr_pairs_0.7": int(np.sum(np.abs(valid_vals) > 0.7)),
        "high_corr_pairs_0.5": int(np.sum(np.abs(valid_vals) > 0.5)),
        "n_factors": len(factor_panels),
        "n_dates": len(all_dates),
    }

    # Group factors by category (from data)
    groups_in_data: dict[str, list[str]] = {}
    for f in factor_panels:
        g = data_to_group.get(f, "unknown")
        if g not in groups_in_data:
            groups_in_data[g] = []
        groups_in_data[g].append(f)

    # Intra-group correlations (only groups with 2+ factors)
    for group_name, factors in groups_in_data.items():
        if group_name == "unknown" or len(factors) < 2:
            continue
        avail = [f for f in factors if f in avg_corr.index]
        if len(avail) < 2:
            continue
        sub = avg_corr.loc[avail, avail]
        upper_sub = np.triu_indices(len(sub), k=1)
        vals = sub.values[upper_sub]
        valid = vals[~np.isnan(vals)]

        if len(valid) > 0:
            results["intra_group"][group_name] = {
                "n_factors": len(avail),
                "mean": float(np.nanmean(vals)),
                "mean_abs": float(np.nanmean(np.abs(vals))),
                "max": float(np.nanmax(vals)),
                "min": float(np.nanmin(vals)),
                "high_corr_pairs": int(np.sum(np.abs(vals) > 0.7)),
            }

    # Inter-group correlations
    real_groups = [g for g in groups_in_data if g != "unknown"]
    inter_matrix = pd.DataFrame(index=real_groups, columns=real_groups, dtype=float)

    for g1 in real_groups:
        for g2 in real_groups:
            f1 = [f for f in groups_in_data[g1] if f in avg_corr.index]
            f2 = [f for f in groups_in_data[g2] if f in avg_corr.index]

            if len(f1) == 0 or len(f2) == 0:
                inter_matrix.loc[g1, g2] = np.nan
                continue

            vals = []
            for a in f1:
                for b in f2:
                    if a != b:
                        try:
                            vals.append(avg_corr.loc[a, b])
                        except KeyError:
                            pass
            inter_matrix.loc[g1, g2] = np.nanmean(vals) if vals else np.nan

    results["inter_group"]["matrix"] = inter_matrix
    results["inter_group"]["mean"] = (
        float(np.nanmean(inter_matrix.values)) if not inter_matrix.empty else 0.0
    )

    # High correlation pairs
    high_pairs = []
    for i in range(len(avg_corr)):
        for j in range(i + 1, len(avg_corr)):
            corr_val = avg_corr.iloc[i, j]
            if not np.isnan(corr_val) and abs(corr_val) > 0.7:
                high_pairs.append(
                    (avg_corr.index[i], avg_corr.columns[j], float(corr_val))
                )

    high_pairs.sort(key=lambda x: -abs(x[2]))
    results["high_pairs"] = high_pairs[:30]

    return results


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("Loading parquet files...")
    dfs = {}
    for date in DATES:
        path = BASE_PATH / date / "factors.parquet"
        if path.exists():
            dfs[date] = load_day(date)
            print(f"  {date}: {len(dfs[date])} rows, {len(dfs[date].columns)} cols")
        else:
            print(f"  {date}: MISSING — skipping")

    if not dfs:
        print("ERROR: No parquet files found!")
        return

    # 构建因子分组（从 FactorRegistry 动态加载）
    print("\n[0] Loading factor categories from FactorRegistry...")
    FACTOR_GROUPS = _build_factor_groups()
    print(f"  Loaded {len(FACTOR_GROUPS)} groups: {list(FACTOR_GROUPS.keys())}")

    ordered_dates = [d for d in DATES if d in dfs]
    first_df = list(dfs.values())[0]
    factor_cols = get_factor_cols(first_df)
    print(f"\nTotal factor columns: {len(factor_cols)}")

    # Combine for anomaly detection
    combined = pd.concat(list(dfs.values()), ignore_index=True)

    print("\n[1/5] Computing factor distributions...")
    dist_df = compute_distributions(dfs, factor_cols)
    print(f"  Distribution records: {len(dist_df)}")

    print("\n[2/5] Computing cross-day Spearman correlations...")
    corr_df = compute_cross_day_correlations(dfs, ordered_dates, factor_cols)
    print(f"  Correlation records: {len(corr_df)}")

    print("\n[3/5] Computing stability aggregates...")
    stability_df = aggregate_pairwise_stability(corr_df)
    print(f"  Factors assessed: {len(stability_df)}")

    print("\n[4/5] Detecting anomalies (z-score > 3)...")
    anomaly_results = detect_anomalies(combined, factor_cols, threshold=3.0)
    total_anom = sum(len(df) for df in anomaly_results.values())
    print(f"  Total anomalies found: {total_anom}")

    print("\n[5/5] Computing sparsity patterns...")
    sparsity_df = compute_sparsity(dfs, factor_cols)
    print(f"  Sparsity records: {len(sparsity_df)}")

    print("\n[6/6] Computing factor correlations (intra-group & inter-group)...")
    corr_result = compute_factor_correlations(dfs, FACTOR_GROUPS)
    print(
        f"  Groups: {len(FACTOR_GROUPS)}, Overall mean |corr|: {corr_result['overall'].get('mean_abs_corr', 'N/A')}"
    )
    print(
        f"  High-corr pairs (>0.7): {corr_result['overall'].get('high_corr_pairs_0.7', 0)}"
    )

    print("\nWriting report...")
    top_anomalies = per_date_top_anomalies(anomaly_results, top_n=5)
    report_path = write_report(
        dist_df,
        corr_df,
        stability_df,
        anomaly_results,
        top_anomalies,
        sparsity_df,
        dfs,
        ordered_dates,
        factor_cols,
        factor_corr_result=corr_result,
        factor_groups=FACTOR_GROUPS,
    )

    # Also save raw data as JSON for programmatic use
    all_anomalies = pd.concat(list(anomaly_results.values()), ignore_index=True)
    for name, df in [
        ("distributions", dist_df),
        ("correlations", corr_df),
        ("stability", stability_df),
        ("anomalies", all_anomalies),
        ("sparsity", sparsity_df),
    ]:
        json_path = OUTPUT_PATH / f"factor_analysis_{name}.json"
        df.to_json(json_path, orient="records", date_format="iso")
        print(f"  Saved {name} to {json_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
