#!/usr/bin/env python3
"""事件密度因子 — 证明 W 底形态的事件聚合能预测市场方向

核心思路：
  横截面因子证明 W 底无效（IC≈0），但事件密度时序信号有预测能力。
  先不搞抽象层，直接计算+验证。

流程:
  1. 拉 CSI500/HS300 全池日线
  2. 每只股票 detect_w_pattern
  3. 聚合到日度密度: n_signals[t], weighted_density[t]
  4. 滚动窗口: density_5d, density_20d
  5. 算 CSI500 指数 forward returns
  6. 相关性分析 + 制度分析 + Bootstrap 显著性
  7. 按年切片

用法:
  uv run python scripts/factors_custom/event_density_factor.py
      --pool csi500         # csi500 | hs300 | csi1000 | union
      --start 2018-01-01
      --end 2026-06-30
      --use-best-config     # 用已知最优参数 (no_vol_expand, pullback)
      --output data_cache/temp/reports/event_density/

输出:
  data_cache/temp/reports/event_density/
    density.csv       每日 density 序列
    correlations.csv  相关性统计 + bootstrap p-value
    report.md         Markdown 报告
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================================
# 1. 数据层 — 复用 DataSourceContext 默认本地 View / validate 的 detect_w_pattern
# ============================================================================


def init_data():
    """初始化本地 parquet 数据源。"""
    from analysis_v2.data.context import DataSourceContext

    return DataSourceContext.get_data_source()


def resolve_pool(ds, pool: str, date: str = "2024-12-31") -> list[str]:
    """解析股票池。"""
    codes = {
        "hs300": "000300.SH",
        "csi500": "000905.SH",
        "csi1000": "000852.SH",
    }
    if pool == "union":
        all_syms = set()
        for p in ["hs300", "csi500"]:
            syms = resolve_pool(ds, p, date)
            all_syms.update(syms)
        return sorted(all_syms)
    if pool in codes:
        try:
            syms = ds.get_index_components(codes[pool], date)
        except Exception:
            syms = ds.get_index_components(codes[pool], "2026-06-22")
        # normalize: remove .SH/.SZ suffix inconsistency
        return [s.lower() for s in syms]
    return []


def get_best_params():
    """已知最优配置 (从 validate 脚本收敛得到的)。"""
    from analysis_v2.indicators.pattern_detection import WPatternParams

    return WPatternParams(
        consolidation_window=60,
        range_pct=0.20,
        vol_short=5,
        vol_long=60,
        vol_ratio=1.5,
        swing_lookback=10,
        wave1_rebound_min=0.05,
        wave2_low_tolerance=0.010,
        wave2_to_entry_max=30,
        entry_mode="pullback",
        entry_buffer=0.0,
        max_waves=2,
        no_vol_expand=True,  # <-- 关键: 不用 vol 扩张, 只靠横盘+形态
        min_listing_days=60,
        skip_limit_up=False,
    )


# ============================================================================
# 2. 核心计算
# ============================================================================


def compute_event_density(
    ds,
    pool: list[str],
    start: str,
    end: str,
    params,
    max_stocks: int | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """计算全池每日事件密度序列。"""
    t0 = time.time()
    syms = pool
    if max_stocks:
        syms = syms[:max_stocks]
    n_sym = len(syms)

    # --- batch fetch ---
    if progress:
        print(f"[*] Fetching {n_sym} stocks ({start} ~ {end})...", file=sys.stderr)
    t1 = time.time()
    df_dict = ds.get_stock_daily(syms, start_date=start, end_date=end)
    fetch_time = time.time() - t1
    n_fetched = len(df_dict)
    if progress:
        print(f"  Fetch done: {fetch_time:.0f}s, {n_fetched} stocks", file=sys.stderr)

    # --- detect W-pattern per stock ---
    from analysis_v2.indicators.pattern_detection import detect_w_pattern

    all_signals: list[pd.DataFrame] = []
    n_done = 0
    n_empty = 0
    t1 = time.time()
    for sym in syms:
        df = df_dict.get(sym)
        if df is None or df.empty or len(df) < 150:
            n_empty += 1
            continue
        df2 = df.sort_index()
        df2.attrs["symbol"] = sym
        sigs = detect_w_pattern(df2, params)
        if sigs is None or sigs.empty:
            n_empty += 1
            continue
        sigs["symbol"] = sym
        all_signals.append(
            sigs[
                [
                    "date",
                    "symbol",
                    "vol_ratio",
                    "range_pct",
                    "wave1_low",
                    "wave_n_low",
                    "close",
                ]
            ]
        )
        n_done += 1
        if progress and n_done % 50 == 0:
            print(
                f"  .. {n_done}/{n_sym} done, {time.time() - t1:.0f}s", file=sys.stderr
            )
    detect_time = time.time() - t1
    if progress:
        print(
            f"  Detection done: {n_done} with signals, {n_empty} empty, {detect_time:.0f}s",
            file=sys.stderr,
        )

    if not all_signals:
        return {"error": "no signals found"}

    # --- aggregate to daily density ---
    all_sigs_df = pd.concat(all_signals, ignore_index=True)
    all_sigs_df["date"] = pd.to_datetime(all_sigs_df["date"])
    all_sigs_df = all_sigs_df.sort_values("date")

    # Daily counts
    daily = (
        all_sigs_df.groupby("date")
        .agg(
            n_signals=("symbol", "count"),
            avg_vol_ratio=("vol_ratio", "mean"),
            avg_range_pct=("range_pct", "mean"),
            symbols_with_signal=(
                "symbol",
                lambda x: ",".join(sorted(set(x))),
            ),
        )
        .reset_index()
    )
    daily = daily.set_index("date")

    # Strength-weighted density (vol_ratio * range_compress as strength)
    all_sigs_df["strength"] = (all_sigs_df["vol_ratio"] / 3.0).clip(0, 1) * 0.5 + (
        1.0 - all_sigs_df["range_pct"] / 0.50
    ).clip(0, 1) * 0.5
    strength_daily = all_sigs_df.groupby("date")["strength"].sum()
    daily["weighted_density"] = strength_daily

    # Rolling windows
    daily["density_5d"] = daily["n_signals"].rolling(5, min_periods=1).sum()
    daily["density_10d"] = daily["n_signals"].rolling(10, min_periods=1).sum()
    daily["density_20d"] = daily["n_signals"].rolling(20, min_periods=1).sum()
    daily["density_3d_weighted"] = (
        daily["weighted_density"].rolling(3, min_periods=1).sum()
    )

    total_time = time.time() - t0
    return {
        "daily": daily,
        "all_signals": all_sigs_df,
        "n_stocks": n_done,
        "n_signals": len(all_sigs_df),
        "n_days": len(daily),
        "time_s": total_time,
        "fetch_time_s": fetch_time,
        "detect_time_s": detect_time,
    }


def load_index(
    ds, code: str = "000905.SH", start: str = "2018-01-01", end: str = "2026-06-30"
) -> pd.DataFrame:
    """加载指数日线并计算 forward returns。"""
    idx = ds.get_index_daily(code, start_date=start, end_date=end)
    if idx is None or idx.empty:
        print(f"[!] Index {code} empty, trying raw parquet...", file=sys.stderr)
        from pathlib import Path

        parts = sorted(Path("data_cache/market_data/daily/index_daily").iterdir())
        idx_dfs = []
        for p in parts:
            df = pd.read_parquet(p, filters=[("index_code", "=", code)])
            if not df.empty:
                idx_dfs.append(df)
        if idx_dfs:
            idx = pd.concat(idx_dfs, ignore_index=True)
        else:
            return pd.DataFrame()
    idx = idx.sort_index() if "date" not in idx.index.names else idx
    if "date" in idx.columns:
        idx = idx.set_index("date") if idx.index.name != "date" else idx
    idx.index = pd.to_datetime(idx.index)

    # Filter range
    idx = idx.loc[(idx.index >= start) & (idx.index <= end)].copy()
    if idx.empty:
        return idx

    close = idx["close"]
    for p in [5, 10, 20, 60]:
        idx[f"fwd_{p}d"] = close.pct_change(p).shift(-p)
        idx[f"ret_{p}d"] = close.pct_change(p)

    # Volatility ratio for index itself
    ret = close.pct_change()
    idx["idx_vol_5"] = ret.rolling(5).std()
    idx["idx_vol_20"] = ret.rolling(20).std()
    idx["idx_vol_ratio"] = idx["idx_vol_5"] / idx["idx_vol_20"].replace(0, np.nan)

    return idx


# ============================================================================
# 3. 分析
# ============================================================================


def cross_correlation(
    density: pd.Series,  # indexed by date
    forward_ret: pd.Series,  # same index, values are fwd returns
    label: str = "density_5d",
) -> dict[str, float]:
    """时间序列相关系数。"""
    valid = pd.concat([density, forward_ret], axis=1).dropna()
    if len(valid) < 20:
        return {"pearson": float("nan"), "spearman": float("nan"), "n": 0}
    r_pearson = valid.iloc[:, 0].corr(valid.iloc[:, 1])
    r_spearman = valid.iloc[:, 0].rank().corr(valid.iloc[:, 1].rank())
    return {
        "pearson": float(r_pearson) if pd.notna(r_pearson) else float("nan"),
        "spearman": float(r_spearman) if pd.notna(r_spearman) else float("nan"),
        "n": len(valid),
    }


def regime_analysis(
    df: pd.DataFrame,
    density_col: str = "density_5d",
    fwd_col: str = "fwd_20d",
    thresholds: list[int] | None = None,
) -> pd.DataFrame:
    """按密度分档看 forward return。"""
    if thresholds is None:
        thresholds = [1, 2, 3, 5, 10, 20]
    rows = []
    all_valid = df[[density_col, fwd_col]].dropna()
    for th in thresholds:
        high = all_valid[all_valid[density_col] >= th]
        low = all_valid[all_valid[density_col] < th]
        none_mask = (all_valid[density_col] == 0) | all_valid[density_col].isna()
        none_sig = all_valid[none_mask]

        def _summ(s):
            if len(s) == 0:
                return {"n": 0, "mean": float("nan"), "win_rate": float("nan")}
            return {
                "n": len(s),
                "mean": float(s[fwd_col].mean()),
                "median": float(s[fwd_col].median()),
                "win_rate": float((s[fwd_col] > 0).mean()),
                "std": float(s[fwd_col].std()),
            }

        rows.append({"regime": f"density >= {th}", **_summ(high)})
        rows.append({"regime": f"density < {th}", **_summ(low)})
    # Full sample
    rows.append({"regime": "all", **_summ(all_valid)})
    return pd.DataFrame(rows)


def bootstrap_significance(
    df: pd.DataFrame,
    density_col: str = "density_5d",
    fwd_col: str = "fwd_20d",
    n_iter: int = 1000,
    random_state: int = 42,
) -> dict[str, float]:
    """Bootstrap 显著性: 随机化信号日期, 重复计算相关系数, 看观测值在分布中的位置。"""
    valid = df[[density_col, fwd_col]].dropna()
    if len(valid) < 30:
        return {"p_value": float("nan"), "n_iter": 0, "n_valid": len(valid)}
    observed_corr = valid[density_col].corr(valid[fwd_col])
    rng = np.random.default_rng(random_state)
    n_valid = len(valid)
    boot_corrs = np.empty(n_iter)
    density_vals = valid[density_col].values
    fwd_vals = valid[fwd_col].values
    for i in range(n_iter):
        shuffled = rng.permutation(density_vals)
        boot_corrs[i] = np.corrcoef(shuffled, fwd_vals)[0, 1] if n_valid > 2 else 0.0
    # Two-tailed p-value
    if observed_corr >= 0:
        p_val = float(np.mean(boot_corrs >= observed_corr))
    else:
        p_val = float(np.mean(boot_corrs <= observed_corr))
    # Also estimate 95% CI
    ci_low = float(np.percentile(boot_corrs, 2.5))
    ci_high = float(np.percentile(boot_corrs, 97.5))
    return {
        "observed_corr": float(observed_corr),
        "p_value": p_val,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "n_iter": n_iter,
        "n_valid": n_valid,
    }


def top_events_analysis(
    all_signals: pd.DataFrame,
    daily: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """找出密度最高的 N 个交易日及其后表现。"""
    daily_sorted = daily.sort_values("density_5d", ascending=False).head(top_n * 3)
    # Filter to non-overlapping windows (at least 20 days apart)
    result_dates = []
    for dt in daily_sorted.index:
        if not result_dates or (dt - result_dates[-1]).days >= 20:
            result_dates.append(dt)
        if len(result_dates) >= top_n:
            break
    return daily.loc[result_dates].copy()


# ============================================================================
# 4. 输出
# ============================================================================


def format_report(
    daily: pd.DataFrame,
    idx: pd.DataFrame,
    all_signals: pd.DataFrame,
    analysis: dict[str, Any],
    pool_name: str,
    start: str,
    end: str,
    params,
) -> str:
    """生成中文 Markdown 报告。"""
    lines = [
        "# 事件密度时序信号 — 验证报告",
        "",
        f"- **股票池**: {pool_name}",
        f"- **时间区间**: {start} ~ {end}",
        f"- **配置**: range_pct={params.range_pct}, no_vol_expand={params.no_vol_expand}, "
        f"entry_mode={params.entry_mode}, wave2_tol={params.wave2_low_tolerance}",
        f"- **总信号数**: {analysis['n_signals']}",
        f"- **有信号的股票数**: {analysis['n_stocks']}",
        f"- **密度天数**: {analysis['n_days']}",
        "",
        "---",
        "## 1. 描述统计",
        "",
    ]
    # Density stats
    for col in ["n_signals", "density_5d", "density_20d"]:
        if col in daily.columns:
            s = daily[col]
            lines.append(
                f"- **{col}**: mean={s.mean():.2f}, median={s.median():.2f}, max={s.max():.0f}, "
                f"min={s.min():.0f}, std={s.std():.2f}"
            )
    lines.append("")

    # By year
    daily_y = daily.copy()
    daily_y["year"] = daily_y.index.year
    yearly = daily_y.groupby("year")["n_signals"].agg(["sum", "mean", "max", "count"])
    lines.append("### 按年统计信号数")
    lines.append("| 年份 | 总信号 | 日均信号 | 单日最高 | 交易日数 |")
    lines.append("|---|---|---|---|---|")
    for yr, row in yearly.iterrows():
        lines.append(
            f"| {yr} | {int(row['sum'])} | {row['mean']:.1f} | {int(row['max'])} | {int(row['count'])} |"
        )
    lines.append("")

    # --- Correlation ---
    corr = analysis.get("correlations", {})
    lines.append("---")
    lines.append("## 2. 时间序列相关性")
    lines.append("")
    lines.append("| 密度指标 | 前向周期 | Pearson | Spearman | 样本日 |")
    lines.append("|---|---|---|---|---|")
    for key, vals in corr.items():
        dens_col, fwd_period = key.split("__")
        lines.append(
            f"| {dens_col} vs {fwd_period} | {vals.get('pearson', 'N/A'):+.4f} | "
            f"{vals.get('spearman', 'N/A'):+.4f} | {vals.get('n', 0)} |"
        )
    lines.append("")

    # Bootstrap
    bs = analysis.get("bootstrap", {})
    if bs.get("p_value"):
        lines.append(
            f"- **Bootstrap 显著性**: observed_corr={bs['observed_corr']:+.4f}, "
            f"p_value={bs['p_value']:.4f} ({'显著' if bs['p_value'] < 0.05 else '不显著'})"
        )
        lines.append(
            f"- **95% CI**: [{bs.get('ci_95_low', 'N/A'):+.4f}, {bs.get('ci_95_high', 'N/A'):+.4f}]"
        )
        lines.append("")

    # --- Regime analysis ---
    regime = analysis.get("regime", pd.DataFrame())
    if not regime.empty:
        lines.append("---")
        lines.append("## 3. 制度分析 — 按密度分档")
        lines.append("")
        lines.append("| 制度 | 样本日 | 均值 | 中位数 | 胜率 | 标准差 |")
        lines.append("|---|---|---|---|---|---|")
        for _, row in regime.iterrows():
            lines.append(
                f"| {row['regime']} | {int(row['n'])} | {row['mean']:+.2%} | "
                f"{row['median']:+.2%} | {row['win_rate']:.1%} | {row['std']:.2%} |"
            )
        lines.append("")

    # --- Yearly breakdown ---
    if "fwd_20d" in idx.columns:
        df_all = daily.join(idx[["fwd_20d", "ret_10d"]], how="inner")
        df_all["year"] = df_all.index.year
        lines.append("---")
        lines.append("## 4. 按年分解")
        lines.append("")
        lines.append(
            "| 年份 | N 日 | 密度均值 | fwd_20d 均值 | fwd_20d 胜率 | 有无信号差距 |"
        )
        lines.append("|---|---|---|---|---|---|")
        for yr, sub in df_all.groupby("year"):
            sub_valid = sub[["density_5d", "fwd_20d"]].dropna()
            if len(sub_valid) < 5:
                continue
            dens_high = sub_valid[sub_valid["density_5d"] >= 3]
            dens_low = sub_valid[sub_valid["density_5d"] < 3]
            gap = (
                dens_high["fwd_20d"].mean() - dens_low["fwd_20d"].mean()
                if len(dens_high) > 0 and len(dens_low) > 0
                else float("nan")
            )
            lines.append(
                f"| {yr} | {len(sub_valid)} | {sub_valid['density_5d'].mean():.1f} | "
                f"{sub_valid['fwd_20d'].mean():+.2%} | {(sub_valid['fwd_20d'] > 0).mean():.1%} | "
                f"{gap:+.2%} |"
            )
        lines.append("")

    # --- Top events ---
    top = analysis.get("top_events", pd.DataFrame())
    if not top.empty:
        lines.append("---")
        lines.append("## 5. 密度最高交易日及后 20d 收益")
        lines.append("")
        lines.append("| 日期 | 密度(5d) | 信号数 | fwd_10d | fwd_20d | fwd_60d |")
        lines.append("|---|---|---|---|---|---|")
        for dt, row in top.iterrows():
            f10 = idx.loc[dt, "fwd_10d"] if dt in idx.index else float("nan")
            f20 = (
                idx.loc[dt, "fwd_20d"]
                if dt in idx.index and "fwd_20d" in idx.columns
                else float("nan")
            )
            f60 = (
                idx.loc[dt, "fwd_60d"]
                if dt in idx.index and "fwd_60d" in idx.columns
                else float("nan")
            )
            lines.append(
                f"| {dt.date()} | {row['density_5d']:.0f} | {row['n_signals']:.0f} | "
                f"{f10:+.2%} | {f20:+.2%} | {f60:+.2%} |"
            )
        lines.append("")

    # --- Summary conclusion ---
    lines.append("---")
    lines.append("## 6. 关键发现")
    lines.append("")
    reg_df = regime
    if not reg_df.empty:
        for _, row in reg_df.iterrows():
            if "density >= 3" in row["regime"]:
                lines.append(
                    f"- 高密度日 (density_5d ≥ 3, {int(row['n'])} 日): "
                    f"fwd_20d 均值 = {row['mean']:+.2%}, 胜率 = {row['win_rate']:.1%}"
                )
            if "density < 3" in row["regime"]:
                lines.append(
                    f"- 低密度日 ({int(row['n'])} 日): "
                    f"fwd_20d 均值 = {row['mean']:+.2%}, 胜率 = {row['win_rate']:.1%}"
                )
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 5. CLI
# ============================================================================


def load_index_parquet(
    code: str = "000905.SH", start: str = "2018-01-01", end: str = "2026-06-30"
) -> pd.DataFrame:
    """直接从 parquet 分区加载指数日线, 避免 schema 冲突。"""
    from pathlib import Path

    base = Path("data_cache/market_data/daily/index_daily")
    if not base.exists():
        return pd.DataFrame()

    parts = sorted(base.iterdir())
    dfs = []
    for p in parts:
        try:
            df = pd.read_parquet(p, filters=[("index_code", "=", code)])
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame()
    idx = pd.concat(dfs, ignore_index=True)
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.sort_values("date").set_index("date")
    idx = idx.loc[(idx.index >= start) & (idx.index <= end)].copy()
    if idx.empty:
        return idx

    close = idx["close"]
    for p in [5, 10, 20, 60]:
        idx[f"fwd_{p}d"] = close.pct_change(p).shift(-p)
        idx[f"ret_{p}d"] = close.pct_change(p)
    ret = close.pct_change()
    idx["idx_vol_5"] = ret.rolling(5).std()
    idx["idx_vol_20"] = ret.rolling(20).std()
    idx["idx_vol_ratio"] = idx["idx_vol_5"] / idx["idx_vol_20"].replace(0, float("nan"))
    return idx


# ============================================================================
# 6. Factor computation — compute density for a given date or date range
# ============================================================================


def compute_factor_for_date(
    pool_name: str = "csi500",
    date: str = "2026-06-30",
    lookback_days: int = 120,
) -> dict:
    """Compute event density factor for a single date.

    Returns dict with:
      - density_5d: rolling 5-day sum of W-pattern signals
      - density_surge: pct change of density_5d over 5 days
      - hi_density: whether density_5d >= 16 (best static threshold)
      - hi_surge: whether density_surge >= 50%
      - n_signals: raw count for today
    """
    ds = init_data()
    params = get_best_params()

    # Resolve pool
    syms = resolve_pool(ds, pool_name, date)
    if not syms:
        return {"error": f"pool {pool_name} empty"}

    # Get data
    from datetime import timedelta

    dt = pd.Timestamp(date)
    start = (dt - timedelta(days=lookback_days + 60)).strftime("%Y-%m-%d")
    end = date

    df_dict = ds.get_stock_daily(syms, start_date=start, end_date=end)
    if not isinstance(df_dict, dict):
        return {"error": "no data"}

    # Detect W-pattern per stock
    from analysis_v2.indicators.pattern_detection import detect_w_pattern

    all_sigs = []
    for sym, df in df_dict.items():
        if df is None or df.empty or len(df) < 100:
            continue
        df2 = df.sort_index()
        df2.attrs["symbol"] = sym
        sigs = detect_w_pattern(df2, params)
        if sigs is not None and not sigs.empty:
            all_sigs.append(sigs)

    if not all_sigs:
        return {
            "date": date,
            "pool": pool_name,
            "n_signals": 0,
            "density_5d": 0,
            "density_surge": 0.0,
            "hi_density_16": False,
            "hi_surge_50": False,
            "n_stocks_with_signal": 0,
        }

    sigs_all = pd.concat(all_sigs, ignore_index=True)
    sigs_all["date"] = pd.to_datetime(sigs_all["date"])

    # Daily counts for last 60 days
    daily = sigs_all.groupby(sigs_all["date"].dt.date).size()
    daily = daily.reindex(
        pd.date_range(end=dt.date(), periods=60, freq="B"), fill_value=0
    )
    daily.name = "n_signals"

    density_5d_val = daily.rolling(5).sum().iloc[-1]
    density_10d_val = daily.rolling(10).sum().iloc[-1]
    density_5d_prev = daily.rolling(5).sum().iloc[-6] if len(daily) >= 6 else 0
    surge = (density_5d_val / density_5d_prev - 1) if density_5d_prev > 0 else 0.0

    today_count = (
        int(sigs_all["date"].dt.date.value_counts().loc[dt.date()])
        if dt.date() in sigs_all["date"].dt.date.values
        else 0
    )

    return {
        "date": date,
        "pool": pool_name,
        "n_signals": int(daily.iloc[-1]),
        "density_5d": int(density_5d_val) if not pd.isna(density_5d_val) else 0,
        "density_10d": int(density_10d_val) if not pd.isna(density_10d_val) else 0,
        "density_surge": float(surge) if not pd.isna(surge) else 0.0,
        "hi_density_16": bool(density_5d_val >= 16)
        if not pd.isna(density_5d_val)
        else False,
        "hi_density_20": bool(density_5d_val >= 20)
        if not pd.isna(density_5d_val)
        else False,
        "hi_surge_50": bool(surge >= 0.50) if not pd.isna(surge) else False,
        "hi_surge_100": bool(surge >= 1.00) if not pd.isna(surge) else False,
        "n_stocks_with_signal": today_count,
    }


def cmd_factor(args):
    """因子计算子命令。"""
    import json

    result = compute_factor_for_date(
        pool_name=args.pool,
        date=args.date or args.end,
        lookback_days=args.lookback,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="事件密度因子")
    sub = parser.add_subparsers(dest="command")

    # validate command (original main)
    p_validate = sub.add_parser(
        "validate", help="验证事件密度与 CSI500 forward 收益的关系"
    )
    p_validate.add_argument(
        "--pool", default="csi500", choices=["hs300", "csi500", "csi1000", "union"]
    )
    p_validate.add_argument("--start", default="2018-01-01")
    p_validate.add_argument("--end", default="2026-06-30")
    p_validate.add_argument("--output", default="data_cache/temp/reports/event_density")
    p_validate.add_argument("--max-stocks", type=int, default=None)
    p_validate.add_argument("--bootstrap-iter", type=int, default=1000)
    p_validate.add_argument("--no-save", action="store_true")

    # factor command
    p_factor = sub.add_parser("factor", help="计算单日事件密度因子值")
    p_factor.add_argument(
        "--pool", default="csi500", choices=["hs300", "csi500", "csi1000", "union"]
    )
    p_factor.add_argument("--date", default=None, help="计算哪天的因子 (默认用 --end)")
    p_factor.add_argument("--end", default="2026-06-30")
    p_factor.add_argument("--lookback", type=int, default=120, help="回溯天数")

    args = parser.parse_args()

    if args.command == "validate":
        # Original validate flow
        ds = init_data()
        params = get_best_params()
        print(f"[*] Resolving pool: {args.pool}", file=sys.stderr)
        pool = resolve_pool(ds, args.pool, args.end)
        if not pool:
            print(
                f"[!] Pool {args.pool} empty, falling back to csi500", file=sys.stderr
            )
            pool = resolve_pool(ds, "csi500", args.end)
        print(f"  Pool size: {len(pool)} stocks", file=sys.stderr)

        result = compute_event_density(
            ds, pool, args.start, args.end, params, max_stocks=args.max_stocks
        )
        if "error" in result:
            print(f"[!] {result['error']}", file=sys.stderr)
            sys.exit(1)

        daily = result["daily"]
        all_signals = result["all_signals"]
        print(
            f"\n[*] Density stats: total={int(daily['n_signals'].sum())}, "
            f"mean={daily['n_signals'].mean():.1f}/d, max={int(daily['n_signals'].max())}",
            file=sys.stderr,
        )

        idx = load_index_parquet("000905.SH", args.start, args.end)
        if idx.empty:
            print("[!] Index empty", file=sys.stderr)
            sys.exit(1)

        df_all = daily.join(
            idx[
                ["fwd_5d", "fwd_10d", "fwd_20d", "fwd_60d", "ret_10d", "idx_vol_ratio"]
            ],
            how="inner",
        )
        correlations = {}
        for dens_col in [
            "n_signals",
            "density_5d",
            "density_10d",
            "density_20d",
            "weighted_density",
        ]:
            for fwd_period in ["fwd_10d", "fwd_20d", "fwd_60d"]:
                if dens_col not in daily.columns or fwd_period not in idx.columns:
                    continue
                correlations[f"{dens_col}__{fwd_period}"] = cross_correlation(
                    daily[dens_col], idx[fwd_period], dens_col
                )

        regime_df = regime_analysis(df_all, density_col="density_5d", fwd_col="fwd_20d")
        bs = bootstrap_significance(
            df_all,
            density_col="density_5d",
            fwd_col="fwd_20d",
            n_iter=args.bootstrap_iter,
        )
        top = top_events_analysis(all_signals, daily, top_n=15)

        analysis = {
            "n_signals": result["n_signals"],
            "n_stocks": result["n_stocks"],
            "n_days": result["n_days"],
            "correlations": correlations,
            "regime": regime_df,
            "bootstrap": bs,
            "top_events": top,
        }
        report = format_report(
            daily, idx, all_signals, analysis, args.pool, args.start, args.end, params
        )

        if not args.no_save:
            out_dir = Path(args.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            daily.to_csv(out_dir / "density.csv")
            regime_df.to_csv(out_dir / "regime.csv", index=False)
            top.to_csv(out_dir / "top_events.csv")
            with open(out_dir / "report.md", "w") as f:
                f.write(report)
            print(f"\n[✓] Results saved to {out_dir.resolve()}", file=sys.stderr)
        else:
            print(report)

    elif args.command == "factor":
        cmd_factor(args)

    else:
        parser.print_help()
