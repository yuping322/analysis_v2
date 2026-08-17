#!/usr/bin/env python3
"""
动量因子最优窗口扫描 — A 股全市场。

对每个回看窗口 w ∈ [5, 10, 15, 20, 25, 30, 40, 60]：
  1. 计算 t 日动量得分 = (年化收益) × (R² 拟合优度)
  2. 截面 IC(动量, forward_ret_d)
  3. 汇总：mean IC, IC IR, t-stat, hit rate

子期间：2018-2020, 2020-2022, 2022-2024, 2024-2026
市值分层：large (top 300), mid (300-800), small (800+)
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────
WINDOWS = [5, 10, 15, 20, 25, 30, 40, 60]
FORWARD_DAYS = [1, 3, 5, 10, 20]
FULL_START, FULL_END = "2018-01-01", "2026-06-30"
SUB_PERIODS = {
    "2018-2020": ("2018-01-01", "2020-12-31"),
    "2020-2022": ("2020-01-01", "2022-12-31"),
    "2022-2024": ("2022-01-01", "2024-12-31"),
    "2024-2026": ("2024-01-01", "2026-06-30"),
}
MAX_SYMBOLS = 9999  # 限制全市场数量（0 = 不限）
OUTPUT_DIR = Path("data_cache/temp/research")

# ── Momentum Score ──────────────────────────────────────────────


def compute_momentum_panel(close_panel: pd.DataFrame, window: int) -> pd.DataFrame:
    """向量化计算动量得分面板。

    对每只股票的过去 window 个交易日做 log(close) ~ time 的 OLS 回归：
      - slope × 252 = 年化对数收益
      - R² = 趋势稳定性
    score = annual_return × R²

    使用 rolling + 数值向量化公式（避免 per-element linregress）。
    返回 date × symbol 的 DataFrame。
    """
    if window < 5:
        msg = "window too short"
        raise ValueError(msg)

    log_close = np.log(close_panel.astype(np.float64))
    n_dates = len(log_close)
    n_win = min(window, n_dates - 1)

    # Time index 0..n_win (constant per window)
    t = np.arange(n_win + 1, dtype=np.float64)
    t_mean = t.mean()
    t_var = ((t - t_mean) ** 2).sum()

    log_arr = log_close.values  # (n_dates, n_symbols)
    n_sym = log_arr.shape[1]

    result = np.full(log_arr.shape, np.nan, dtype=np.float64)

    # For each ending index i in [n_win, n_dates):
    for i in range(n_win, n_dates):
        y = log_arr[i - n_win : i + 1]  # (n_win+1, n_sym)
        # Slope = sum((t-t_mean) * (y - y_mean)) / sum((t-t_mean)^2)
        y_mean = y.mean(axis=0, keepdims=True)
        y_centered = y - y_mean
        t_centered = (t - t_mean)[:, None]  # (n_win+1, 1)
        slope = (t_centered * y_centered).sum(axis=0) / t_var

        # R² = 1 - SS_res / SS_tot
        y_pred = y_mean + slope[None, :] * t_centered
        ss_res = ((y - y_pred) ** 2).sum(axis=0)
        ss_tot = (y_centered**2).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / ss_tot, 0.0)
        r2 = np.clip(r2, 0.0, 1.0)

        # annual_return = slope * 252
        annual_return = slope * 252.0
        score = annual_return * r2
        score = np.where(np.isnan(y_mean.flatten()), np.nan, score)
        result[i] = score

    return pd.DataFrame(result, index=close_panel.index, columns=close_panel.columns)


# ── IC analysis ─────────────────────────────────────────────────


def cross_sectional_ic(
    factor: pd.Series, forward_ret: pd.Series, method: str = "spearman"
) -> float:
    valid = pd.concat([factor, forward_ret], axis=1).dropna()
    if len(valid) < 30:
        return np.nan
    if method == "spearman":
        return valid.iloc[:, 0].corr(valid.iloc[:, 1], method="spearman")
    return valid.iloc[:, 0].corr(valid.iloc[:, 1], method="pearson")


def compute_ic_series(
    momentum_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
) -> pd.Series:
    """逐日截面 IC 序列。"""
    common_dates = momentum_panel.index.intersection(fwd_ret_panel.index)
    ic_values = []
    for dt in common_dates:
        ic = cross_sectional_ic(momentum_panel.loc[dt], fwd_ret_panel.loc[dt])
        ic_values.append(ic)
    return pd.Series(ic_values, index=common_dates)


def ic_summary(ic_series: pd.Series) -> dict:
    ic_series = ic_series.dropna()
    if len(ic_series) < 5:
        return {
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "t_stat": np.nan,
            "hit_rate": np.nan,
        }
    mean_ic = ic_series.mean()
    std_ic = ic_series.std(ddof=1)
    ic_ir = mean_ic / std_ic if std_ic > 1e-10 else 0.0
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series))) if std_ic > 1e-10 else 0.0
    hit_rate = (ic_series > 0).mean()
    return {
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "t_stat": t_stat,
        "hit_rate": hit_rate,
        "n_dates": len(ic_series),
    }


# ── Market cap stratification ───────────────────────────────────


def get_market_cap_tiers(
    close_panel: pd.DataFrame,
    cache: FactorCache,
    ref_date: str = "2023-06-01",
) -> dict[str, list[str]]:
    """基于参考日期的流通市值分三层。

    返回 {tier_name: [symbols]}。
    """
    try:
        daily_basic_dir = (
            Path("data_cache")
            / "market_data"
            / "daily"
            / "daily_basic"
            / f"date={ref_date[:10]}"
        )
        files = list(daily_basic_dir.glob("*.parquet"))
        if files:
            df = pd.read_parquet(files[0])
        else:
            # 尝试邻近日期
            for offset in range(-5, 6):
                from datetime import datetime, timedelta

                d = (
                    datetime.strptime(ref_date[:10], "%Y-%m-%d")
                    + timedelta(days=offset)
                ).strftime("%Y-%m-%d")
                alt = (
                    Path("data_cache")
                    / "market_data"
                    / "daily"
                    / "daily_basic"
                    / f"date={d}"
                )
                if alt.exists():
                    files = list(alt.glob("*.parquet"))
                    if files:
                        df = pd.read_parquet(files[0])
                        break
            else:
                logger.warning(
                    "No daily_basic data found near %s, using equal weight", ref_date
                )
                return _fallback_tiers(close_panel)
    except Exception as e:
        logger.warning("Failed to load daily_basic: %s, using equal weight", e)
        return _fallback_tiers(close_panel)

    df["symbol"] = df["symbol"].str.lower()
    df["circ_mv"] = pd.to_numeric(df["circ_mv"], errors="coerce")
    df = df.dropna(subset=["circ_mv"]).sort_values("circ_mv", ascending=False)

    all_symbols = [c.lower() for c in close_panel.columns]
    available = df[df["symbol"].isin(all_symbols)]
    count = len(available)
    third = count // 3
    large = available.iloc[:third]["symbol"].tolist()
    mid = available.iloc[third : 2 * third]["symbol"].tolist()
    small = available.iloc[2 * third :]["symbol"].tolist()
    return {"large": large, "mid": mid, "small": small}


def _fallback_tiers(close_panel: pd.DataFrame) -> dict[str, list[str]]:
    symbols = list(close_panel.columns)
    np.random.seed(42)
    np.random.shuffle(symbols)
    third = len(symbols) // 3
    return {
        "large": symbols[:third],
        "mid": symbols[third : 2 * third],
        "small": symbols[2 * third :],
    }


# ── Main analysis ───────────────────────────────────────────────


def analyze_period(
    close_panel: pd.DataFrame,
    period_name: str,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """对一个时间区间+股票子集跑所有窗口扫描。

    返回 {(window, fwd): ic_stats_dict} 形状的汇总表。
    """
    if symbols is not None:
        avail = [s for s in symbols if s in close_panel.columns]
        close = close_panel[avail]
    else:
        close = close_panel

    t0 = time.time()
    close = close.astype(np.float64)
    logger.info(
        "  %s: %d dates × %d symbols",
        period_name,
        len(close),
        len(close.columns),
    )

    # 预计算全部前向收益
    from analysis_v2.core.factor_cache import FactorCache as FC

    temp_cache = FC()
    fwd_ret_panels = temp_cache.forward_returns(close, periods=FORWARD_DAYS)

    rows = []
    for w in WINDOWS:
        logger.info("    window=%d...", w)
        mom = compute_momentum_panel(close, w)

        for fwd in FORWARD_DAYS:
            fwd_ret = fwd_ret_panels[fwd]
            ic_series = compute_ic_series(mom, fwd_ret)
            summary = ic_summary(ic_series)
            rows.append(
                {
                    "period": period_name,
                    "window": w,
                    "forward": fwd,
                    **summary,
                }
            )

    elapsed = time.time() - t0
    logger.info("  %s done in %.0fs", period_name, elapsed)
    return pd.DataFrame(rows)


def format_ic_heatmap(df: pd.DataFrame, metric: str = "mean_ic") -> str:
    """将 IC 结果渲染为类似热力图的 Markdown 表格。"""
    sub = df[df["period"] == "full"].copy()
    pivot = sub.pivot_table(
        index="window", columns="forward", values=metric, aggfunc="first"
    )
    pivot.index.name = "win\\fwd"

    lines = [f"### {metric} by (window, forward_days)\n"]
    lines.append("| " + " | ".join([""] + [str(c) for c in pivot.columns]) + " |")
    lines.append("|" + "|".join(["---"] * (len(pivot.columns) + 1)) + "|")

    for win in pivot.index:
        vals = pivot.loc[win]
        formatted = []
        for v in vals:
            if pd.isna(v):
                formatted.append("—")
            else:
                formatted.append(f"{v:.4f}")
        lines.append("| " + " | ".join([str(win), *formatted]) + " |")

    return "\n".join(lines)


def format_comparison_table(
    results: pd.DataFrame,
    metric: str = "mean_ic",
    group_col: str = "period",
) -> str:
    """按分组列展示(窗口×前向)的最优窗口。"""
    lines = []
    groups = results[group_col].unique()

    for fwd in FORWARD_DAYS:
        lines.append(f"\n**Forward={fwd}d**")
        lines.append(
            f"| {group_col} | best_window | {metric} | ic_ir | t_stat | hit_rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for grp in groups:
            sub = results[(results["forward"] == fwd) & (results[group_col] == grp)]
            if sub.empty:
                continue
            best_idx = sub[metric].idxmax()
            best = sub.loc[best_idx]
            lines.append(
                f"| {grp} | {int(best['window'])} | {best[metric]:.4f} | "
                f"{best['ic_ir']:.3f} | {best['t_stat']:.1f} | "
                f"{best['hit_rate']:.1%} |"
            )
    return "\n".join(lines)


# ── Entry point ─────────────────────────────────────────────────


def main():
    print("=" * 72)
    print("  动量因子最优窗口扫描 — A 股全市场")
    print(f"  期间: {FULL_START} ~ {FULL_END}")
    print(f"  窗口: {WINDOWS}")
    print(f"  前向收益: {FORWARD_DAYS}d")
    print("=" * 72)

    cache = FactorCache()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载全市场收盘数据
    print("\n[1] 加载行情...")
    t0 = time.time()
    panels = cache.load_market_panel(
        start=FULL_START,
        end=FULL_END,
        columns=["close"],
        min_symbols=500,
    )
    close = panels.get("close", pd.DataFrame())
    if close.empty:
        print("ERROR: 无法加载收盘数据")
        return
    elapsed = time.time() - t0
    print(
        f"    加载 {len(close):,} 日 × {len(close.columns):,} 只股票 ({elapsed:.0f}s)"
    )

    # 2. 全周期分析
    print("\n[2] 全周期分析...")
    all_results = analyze_period(close, "full")
    all_results.to_parquet(OUTPUT_DIR / "momentum_full.parquet")

    # 3. 子期间分析
    print("\n[3] 子期间分析...")
    period_results = []
    for name, (s, e) in SUB_PERIODS.items():
        sub_close = close.loc[s:e]
        if sub_close.empty:
            continue
        res = analyze_period(sub_close, name)
        period_results.append(res)
    period_df = pd.concat([all_results, *period_results], ignore_index=True)
    period_df.to_parquet(OUTPUT_DIR / "momentum_subperiods.parquet")

    # 4. 市值分层
    print("\n[4] 市值分层分析...")
    tiers = get_market_cap_tiers(close, cache)
    tier_results = []
    for tier_name, symbols in tiers.items():
        logger.info("  Tier %s: %d stocks", tier_name, len(symbols))
        res = analyze_period(close, tier_name, symbols=symbols)
        tier_results.append(res)
    tier_df = pd.concat(tier_results, ignore_index=True)
    tier_df.to_parquet(OUTPUT_DIR / "momentum_tiers.parquet")

    # ── 生成报告 ──
    print("\n[5] 生成报告...")
    lines = []

    # 标题
    lines.append("# 动量因子最优窗口扫描报告")
    lines.append(f"\n- **时间范围**: {FULL_START} ~ {FULL_END}")
    lines.append(f"- **回看窗口**: {WINDOWS}")
    lines.append(f"- **前向收益**: {FORWARD_DAYS}")
    lines.append(f"- **全市场股票**: {len(close.columns):,} 只")
    lines.append(f"- **交易日数**: {len(close):,} 天")
    lines.append("")

    # 表1: 全周期 IC 热力图
    lines.append("## 1. 全周期 IC 热力图 (mean IC)")
    lines.append("")
    lines.append(format_ic_heatmap(all_results, "mean_ic"))
    lines.append("")

    lines.append("## 2. 全周期 IC IR 热力图")
    lines.append("")
    lines.append(format_ic_heatmap(all_results, "ic_ir"))
    lines.append("")

    lines.append("## 3. 全周期 Hit Rate 热力图")
    lines.append("")
    lines.append(format_ic_heatmap(all_results, "hit_rate"))
    lines.append("")

    # 表2: 每 forward 的最优窗口
    lines.append("## 4. 每前向周期最优窗口")
    lines.append("")
    lines.append("| forward | best_window | mean_ic | ic_ir | t_stat | hit_rate |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fwd in FORWARD_DAYS:
        sub = all_results[all_results["forward"] == fwd]
        if sub.empty:
            continue
        best_idx = sub["mean_ic"].idxmax()
        best = sub.loc[best_idx]
        lines.append(
            f"| {fwd}d | {int(best['window'])} | {best['mean_ic']:.4f} | "
            f"{best['ic_ir']:.3f} | {best['t_stat']:.1f} | "
            f"{best['hit_rate']:.1%} |"
        )
    lines.append("")

    # 表3: 子期间最优窗口对比
    lines.append("## 5. 子期间最优窗口对比")
    lines.append("")
    lines.append(format_comparison_table(period_df, "mean_ic", "period"))
    lines.append("")

    # 表4: 市值分层最优窗口对比
    lines.append("## 6. 市值分层最优窗口对比")
    lines.append("")
    lines.append(format_comparison_table(tier_df, "mean_ic", "period"))
    lines.append("")

    # 表5: 完整数据表（全周期）
    lines.append("## 7. 全周期详细数据")
    lines.append("")
    lines.append("| window | forward | mean_ic | ic_ir | t_stat | hit_rate | n_dates |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in all_results.sort_values(["window", "forward"]).iterrows():
        lines.append(
            f"| {int(row['window'])} | {int(row['forward'])}d | "
            f"{row['mean_ic']:.4f} | {row['ic_ir']:.3f} | "
            f"{row['t_stat']:.1f} | {row['hit_rate']:.1%} | "
            f"{int(row['n_dates'])} |"
        )
    lines.append("")

    # 结论
    lines.append("## 8. 核心结论")
    lines.append("")

    # 关键观察：所有 IC 是否为负
    all_negative = (all_results["mean_ic"] < 0).all()
    if all_negative:
        lines.append(
            "> ⚠️ **关键发现**：所有 (window, forward) 组合的 mean_ic 均为负值，"
            "说明 A 股个股动量在 1d~20d 前向区间内表现为 **反转效应** "
            "（过去涨得越多，未来反而跌得越多）。这与 ETF 策略中 20-30d 正动量的结论截然不同。"
        )
        lines.append("")

    # 找到整体最优窗口（按 |mean_ic| × |ic_ir| 排序——更强的信号）
    all_results["signal_strength"] = all_results["mean_ic"].abs() * all_results[
        "ic_ir"
    ].abs().clip(0, 2)
    for fwd in FORWARD_DAYS:
        sub = all_results[all_results["forward"] == fwd]
        best = sub.loc[sub["signal_strength"].idxmax()]
        sign = "反转" if best["mean_ic"] < 0 else "动量"
        lines.append(
            f"- **{fwd}d 前向**: 信号最强窗口 **{int(best['window'])}d**"
            f" ({sign}效应, mean_ic={best['mean_ic']:.4f}, "
            f"IR={best['ic_ir']:.3f}, hit={best['hit_rate']:.1%})"
        )

    lines.append("")

    # 如要做多动量的反向（即 reversal long-only），找"最不反转"的窗口
    lines.append("### 若要构造正向动量策略（least reversal）")
    lines.append("")
    lines.append("| forward | best_window | mean_ic | ic_ir | hit_rate |")
    lines.append("|---|---:|---:|---:|---:|")
    for fwd in FORWARD_DAYS:
        sub = all_results[all_results["forward"] == fwd]
        # 最接近 0 的 IC = 反转最弱
        best = sub.loc[sub["mean_ic"].idxmax()]
        lines.append(
            f"| {fwd}d | {int(best['window'])}d | "
            f"{best['mean_ic']:.4f} | {best['ic_ir']:.3f} | "
            f"{best['hit_rate']:.1%} |"
        )
    lines.append("")

    # 跨子期的稳定性 — 按信号强度排序
    lines.append("### 子期间稳定性（按信号强度 |IC×IR| 选最优）")
    lines.append("")
    for fwd in FORWARD_DAYS:
        best_wins = []
        for pname in ["2018-2020", "2020-2022", "2022-2024", "2024-2026"]:
            sub = period_df[
                (period_df["period"] == pname) & (period_df["forward"] == fwd)
            ].copy()
            if not sub.empty:
                sub["ss"] = sub["mean_ic"].abs() * sub["ic_ir"].abs().clip(0, 2)
                bw = int(sub.loc[sub["ss"].idxmax(), "window"])
                best_wins.append(f"{pname}={bw}d")
        lines.append(f"- **{fwd}d 前向**: 各期最强信号 = {' | '.join(best_wins)}")

    lines.append("")
    lines.append("### 市值分层差异（按信号强度选最优）")
    lines.append("")
    for fwd in FORWARD_DAYS:
        parts = []
        for tier_name in ["large", "mid", "small"]:
            sub = tier_df[
                (tier_df["period"] == tier_name) & (tier_df["forward"] == fwd)
            ].copy()
            if not sub.empty:
                sub["ss"] = sub["mean_ic"].abs() * sub["ic_ir"].abs().clip(0, 2)
                bw = int(sub.loc[sub["ss"].idxmax(), "window"])
                parts.append(f"{tier_name}={bw}d")
        lines.append(f"- **{fwd}d 前向**: {' | '.join(parts)}")

    report_text = "\n".join(lines)

    # Save report
    report_path = OUTPUT_DIR / "momentum_window_scan_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n报告已保存: {report_path}")

    # Print summary
    print("\n" + "=" * 72)
    print("  核心结论摘要")
    print("=" * 72)
    for line in lines[-24:-6]:
        if line.strip():
            print(line)
    print("=" * 72)


if __name__ == "__main__":
    main()
