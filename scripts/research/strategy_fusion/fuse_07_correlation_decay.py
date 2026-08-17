#!/usr/bin/env python3
"""Fuse-07 因子相关性衰减分析 — 验证因子间相关性随时间衰减对叠加效果的影响。

研究问题:
  1. 哪些因子长期高相关 (R>0.5)? 哪些低相关 (R<0.2)?
  2. 相关性随时间如何变化 (2024-01 → 2026-06)?
  3. 换月时相关性变化幅度有多大?
  4. 低相关4因子组合 vs 全部8因子等权, 谁的 MDD 更小、Sharpe 更高?

方法:
  - 每60天滚动计算因子间截面相关系数均值 (rank-based Spearman)
  - 从8因子中选与其余因子平均相关最低的4个 → 等权低相关组合
  - 对比 vs 8因子等权组合: Sharpe / MDD / 年化收益

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_07_correlation_decay.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── 配置 ────────────────────────────────────────────────────────────
START, END = "2024-01-01", "2026-06-01"
ROLL_WINDOW = 60  # 滚动窗口 (交易日)

# 8个因子: 从不同因子族中选取, 全部带 ffill_days=5 后覆盖完整时间区间
FACTORS = [
    "liquidity_amihud",  # Amihud 非流动性 (流动性族)
    "amt_1m_3m",  # 成交额比 (资金流族)
    "bias_20",  # 20日乖离率 (均线/动量族)
    "rsi_14",  # 14日 RSI (动量族)
    "bias_6",  # 6日乖离率 (短期均线族)
    "amount_ratio",  # 成交额比 (量价族)
    "atr_14",  # 14日 ATR (波动族)
    "a_vroc_6",  # 6日量变化率 (量能族)
]


# ── 工具函数 ─────────────────────────────────────────────────────────


def cross_section_rank(panel: pd.DataFrame) -> pd.DataFrame:
    """逐日截面 rank (pct), 用于 Spearman-style 相关性计算。"""
    return panel.rank(axis=1, pct=True)


def daily_factor_returns(factor_panel: pd.DataFrame) -> pd.Series:
    """单一因子的日收益: 取截面 top-quantile 组合等权日收益。

    简化版: 用 factor rank 的 z-score 作为日信号, 信号 × cross_section 计算每日"因子收益"。
    这里采用更简单的方式: 因子的截面均值变化作为代理。
    """
    # 因子日变化 (均值) 作为该因子的"日收益"代理 — 用于相关性时序分析
    return factor_panel.mean(axis=1).diff()


def compute_correlation_panel(factor_returns: pd.DataFrame) -> pd.DataFrame:
    """基于因子日收益时序计算相关系数矩阵。"""
    return factor_returns.corr(method="spearman")


def rolling_corr_panel(factor_returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """滚动窗口相关系数 (每交易日滚动输出) → DataFrame (date, pair, corr)。

    每天以过去 window 天窗口算 Spearman 相关系数矩阵, 提取所有上三角因子对 R。
    """
    n = factor_returns.shape[1]
    cols = factor_returns.columns.tolist()
    pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

    dates_out: list[pd.Timestamp] = []
    pair_out: list[str] = []
    corr_out: list[float] = []
    arr = factor_returns.to_numpy()
    idx = factor_returns.index
    for end_pos in range(window, len(factor_returns) + 1):
        window_data = arr[end_pos - window : end_pos]
        if np.isnan(window_data).all():
            continue
        try:
            wdf = pd.DataFrame(window_data)
            ranked = wdf.rank()
            corr_mat = ranked.corr(method="pearson").to_numpy()
        except Exception:
            continue
        date = idx[end_pos - 1]
        for i, j in pair_indices:
            r = corr_mat[i, j]
            if np.isnan(r):
                continue
            dates_out.append(date)
            pair_out.append(f"{cols[i]}|{cols[j]}")
            corr_out.append(float(r))

    return pd.DataFrame({"date": dates_out, "pair": pair_out, "corr": corr_out})


def monthly_avg_corr(rolling_df: pd.DataFrame) -> pd.DataFrame:
    """按月聚合所有 pair 的平均相关系数 → 月份时间序列。"""
    df = rolling_df.copy()
    df["month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("month")["corr"].agg(["mean", "std", "min", "max"])
    monthly.index = monthly.index.astype(str)
    return monthly.rename(
        columns={
            "mean": "avg_corr",
            "std": "std_corr",
            "min": "min_corr",
            "max": "max_corr",
        }
    )


def month_to_month_corr_change(monthly: pd.DataFrame) -> pd.DataFrame:
    """换月时相关性变化幅度 (月度差分)。"""
    changes = monthly.diff().dropna()
    abs_change = changes["avg_corr"].abs()
    return pd.DataFrame(
        {
            "month": changes.index,
            "delta_avg_corr": changes["avg_corr"].round(4),
            "abs_change": abs_change.round(4),
        }
    ).set_index("month")


def text_heatmap(
    corr_mat: pd.DataFrame,
    width: int = 8,
    threshold_high: float = 0.5,
    threshold_low: float = 0.2,
) -> None:
    """文本版相关矩阵热图 (上三角显示数值, 高相关标 *, 低相关标 .)。"""
    cols = corr_mat.columns.tolist()
    # 表头
    header_str = " " * 22 + " ".join(f"{c[:8]:>8s}" for c in cols)
    print(header_str)
    for i, row_name in enumerate(cols):
        cells = []
        for j, _col_name in enumerate(cols):
            if j < i:
                cells.append(" " * width)
            else:
                val = corr_mat.iloc[i, j]
                if pd.isna(val):
                    cells.append("   N/A  ")
                else:
                    val_str = f"{val:+.3f}"
                    if i == j:
                        cells.append(f" {val_str} ".center(width))
                    else:
                        marker = ""
                        if abs(val) > threshold_high:
                            marker = "*"
                        elif abs(val) < threshold_low:
                            marker = "."
                        cells.append(f"{val_str}{marker}".center(width))
        print(f"  {row_name[:20]:<20s} " + "".join(cells))
    print()
    print(f"  (* = |R| > {threshold_high},  . = |R| < {threshold_low})")


def select_low_corr_factors(corr_mat: pd.DataFrame, k: int = 4) -> list[str]:
    """贪心选出与其余因子平均相关最低的k个因子。

    简化策略: 计算每个因子与其余7个因子的平均|corr|, 选最低k个。
    """
    abs_corr = corr_mat.abs()
    # 排除对角线 (自身相关=1) 后取均值
    n = abs_corr.shape[0]
    avg_abs = (abs_corr.sum(axis=1) - 1.0) / (n - 1)
    sorted_factors = avg_abs.sort_values(ascending=True)
    return sorted_factors.head(k).index.tolist()


def equal_weight_portfolio_returns(
    factor_panels: dict[str, pd.DataFrame],
    selected_factors: list[str],
    close: pd.DataFrame,
    holding_days: int = 5,
) -> pd.Series:
    """等权持有 selected_factors 的日收益序列。

    每个因子: 每日截面 top-20% 多头等权持仓, 持有 holding_days 天调仓。
    组合: 取各 single-factor portfolio 的等权平均。
    """
    # Forward returns
    fwd_1d = close.pct_change().shift(-1)
    # 调仓日期: 每月首次 preprocess
    all_dates = close.index
    rebalance_mask = np.zeros(len(all_dates), dtype=bool)
    for i in range(0, len(all_dates), holding_days):
        rebalance_mask[i] = True
    rebalance_dates = all_dates[rebalance_mask]

    port_returns_per_factor: dict[str, pd.Series] = {}
    for name in selected_factors:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        # 信号方向: 假定原值大 → 多头 (rank 截面)
        rank_panel = panel.rank(axis=1, pct=True)
        # Top-20% mask
        top_mask = rank_panel > 0.8
        # Daily portfolio return: 当日持仓信号 × 当日收益 (D+1)
        # 简化: 用 rebalance 日的 top-20% 等权, 持有 holding_days
        daily_ret_series = pd.Series(0.0, index=all_dates)
        for rd in rebalance_dates:
            holdings = top_mask.loc[rd] if rd in top_mask.index else None
            if holdings is None or holdings.sum() == 0:
                continue
            # 找到下一个 rebalance 之前的日期范围
            rd_idx = all_dates.get_loc(rd)
            end_idx = min(rd_idx + holding_days, len(all_dates))
            hold_dates = all_dates[rd_idx:end_idx]
            # 在 hold_dates 上按时价等权
            for hd in hold_dates:
                # 使用 rd 的持仓 + hd 的收益 (近似: 不做动态调整)
                if hd not in fwd_1d.index:
                    continue
                next_ret = fwd_1d.loc[hd]
                # align holdings (from rd) with returns columns
                common = holdings.index.intersection(next_ret.index)
                selected_returns = next_ret.loc[common][holdings.loc[common]]
                if len(selected_returns) > 0:
                    daily_ret_series.loc[hd] = float(selected_returns.mean())
        port_returns_per_factor[name] = daily_ret_series

    if not port_returns_per_factor:
        return pd.Series(dtype=float)

    # 等权各因子的 portfolio
    portfolio_df = pd.DataFrame(port_returns_per_factor)
    return portfolio_df.mean(axis=1).dropna()


def compute_perf_metrics(returns: pd.Series, freq: int = 252) -> dict[str, float]:
    """计算 Sharpe / 年化收益 / MDD。"""
    if returns is None or returns.empty or returns.std() == 0:
        return {"ann_ret": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0}
    ann_ret = float(returns.mean() * freq)
    ann_vol = float(returns.std() * np.sqrt(freq))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    # Max drawdown
    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    drawdown = (cum - rolling_max) / rolling_max
    mdd = float(drawdown.min())
    return {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "mdd": round(mdd, 4),
        "n_days": int(returns.shape[0]),
    }


# ── 主流程 ───────────────────────────────────────────────────────────


def main():
    header("Factor Correlation Decay Analysis (Fuse-07)")
    kv("窗口", ROLL_WINDOW, indent=2)
    kv("区间", f"{START} → {END}", indent=2)
    kv("因子数", len(FACTORS), indent=2)

    cache = FactorCache()

    # ── 1. 加载 8 个因子面板 ────────────────────────────────────────
    header("Step 1: 加载因子面板", "-", 50)
    factor_panels: dict[str, pd.DataFrame] = {}
    for name in FACTORS:
        panel = cache.get(name, START, END, ffill_days=5, ohlcv_fallback=False)
        if panel is not None and not panel.empty:
            factor_panels[name] = panel
            kv(name, f"{len(panel)}d × {len(panel.columns)}s", indent=4)
        else:
            logger.warning("Factor %s not available", name)
    if len(factor_panels) < 2:
        print("  ✗ 因子数量不足 (<2), 无法计算相关性")
        return

    # 加载 close 用于 portfolio backtest
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("  ✗ 无 close 数据")
        return
    logger.info("Close: %d dates × %d symbols", len(close), len(close.columns))

    # ── 2. 因子日收益时序 ───────────────────────────────────────────
    # 用截面 rank 均值的变化作为因子"日收益"代理
    # 由于8个因子原始数据覆盖区间不同, rank_means 在很多日期会有 NaN。
    # 策略: 先取所有因子都有数据的日期 (公共日期), 用于精确计算相关性;
    #       再做内部 ffill 扩展用于滚动分析 (放宽到 60d 窗口)。
    rank_means = pd.DataFrame(
        {
            name: panel.rank(axis=1, pct=True).mean(axis=1)
            for name, panel in factor_panels.items()
        }
    )
    # 报告公共日期
    common_dates_set = rank_means.dropna().index
    n_strict = len(common_dates_set)
    logger.info("Strict common dates (all 8 non-NaN): %d", n_strict)

    # 放宽: 对每个因子分别 ffill, 给滚动分析更长的时序
    rank_means_filled = rank_means.ffill().dropna()
    logger.info(
        "Filled rank means (per-factor ffill): %d dates", len(rank_means_filled)
    )

    if len(rank_means_filled) < ROLL_WINDOW + 10:
        logger.warning(
            "Only %d dates after ffill — rolling window %d may be insufficient",
            len(rank_means_filled),
            ROLL_WINDOW,
        )
        # 退化到不带 ffill 的版本
        rank_means_filled = rank_means.dropna()

    # 日变化 (用于相关性计算, 去除自相关)
    factor_returns = rank_means_filled.diff().dropna()
    logger.info("Factor returns: %d dates × %d factors", *factor_returns.shape)

    # ── 3. 全样本相关矩阵 ───────────────────────────────────────────
    header("Step 2: 全样本相关矩阵")
    full_corr = compute_correlation_panel(factor_returns)
    text_heatmap(full_corr)

    # ── 4. 高/低相关分类 ────────────────────────────────────────────
    subheader("相关分类 (avg |R| across all pairs)")
    abs_corr = full_corr.abs()
    n = abs_corr.shape[0]
    avg_abs = ((abs_corr.sum(axis=1) - 1.0) / (n - 1)).sort_values()
    avg_df = avg_abs.round(3).to_frame("avg_abs_corr")
    avg_df["category"] = avg_df["avg_abs_corr"].apply(
        lambda x: (
            "LOW (<0.2)" if x < 0.2 else ("HIGH (>0.5)" if x > 0.5 else "MID (0.2~0.5)")
        )
    )
    print_table(avg_df, title="每个因子与其余因子的平均绝对相关")

    high_corr_pairs = []
    low_corr_pairs = []
    cols = full_corr.columns.tolist()
    for i in range(n):
        for j in range(i + 1, n):
            r = full_corr.iloc[i, j]
            if pd.isna(r):
                continue
            pair_lbl = f"{cols[i]} ~ {cols[j]}"
            if abs(r) > 0.5:
                high_corr_pairs.append((pair_lbl, round(float(r), 3)))
            elif abs(r) < 0.2:
                low_corr_pairs.append((pair_lbl, round(float(r), 3)))

    subheader(f"长期高相关对 (|R|>0.5): {len(high_corr_pairs)}")
    for p, r in sorted(high_corr_pairs, key=lambda x: -abs(x[1])):
        print(f"    {p:55s}  R = {r:+.3f}")
    subheader(f"长期低相关对 (|R|<0.2): {len(low_corr_pairs)}")
    for p, r in sorted(low_corr_pairs, key=lambda x: x[1]):
        print(f"    {p:55s}  R = {r:+.3f}")

    # ── 5. 滚动相关性 ────────────────────────────────────────────────
    header("Step 3: 滚动相关性 (60d窗口)")
    rolling_df = rolling_corr_panel(factor_returns, ROLL_WINDOW)
    if rolling_df.empty:
        print("  ✗ 滚动相关性数据为空 (因子历史过短)")
        return
    logger.info("Rolling pairs: %d rows", len(rolling_df))

    monthly = monthly_avg_corr(rolling_df)
    print_table(monthly.round(4), title="月度平均相关性 (avg over all pairs)")

    # ── 6. 换月时相关性变化 ───────────────────────────────────────────
    header("Step 4: 换月时相关性变化幅度")
    m2m = month_to_month_corr_change(monthly)
    print_table(m2m, title="月度平均相关性 Δ (月份差分)")

    subheader("换月变化统计")
    abs_changes = m2m["abs_change"].dropna()
    if not abs_changes.empty:
        summary(
            {
                "平均换月变化": f"{abs_changes.mean():.4f}",
                "最大换月变化": f"{abs_changes.max():.4f}",
                "变化>0.05占比": f"{(abs_changes > 0.05).mean():.1%}",
                "变化>0.10占比": f"{(abs_changes > 0.10).mean():.1%}",
            }
        )

    # ── 7. 趋势: 2024 vs 2026 月均相关 ──────────────────────────────
    header("Step 5: 相关性时间趋势 (区间端点对比)")
    if len(monthly) >= 2:
        first_3 = monthly.head(3)["avg_corr"].mean()
        last_3 = monthly.tail(3)["avg_corr"].mean()
        mid_3 = monthly.iloc[len(monthly) // 2 - 1 : len(monthly) // 2 + 2][
            "avg_corr"
        ].mean()
        summary(
            {
                "2024 H1 平均相关": f"{first_3:+.4f}",
                "中段 平均相关": f"{mid_3:+.4f}",
                "2026 H1 平均相关": f"{last_3:+.4f}",
                "首末差": f"{last_3 - first_3:+.4f}",
            }
        )
        if last_3 > first_3 + 0.05:
            print("  -> 相关性 [上升] (相关结构在增强, 多样化收益在减小)")
        elif last_3 < first_3 - 0.05:
            print("  -> 相关性 [下降] (相关结构在减弱, 多样化收益在增大)")
        else:
            print("  -> 相关性 [平稳] (无明显时间趋势)")

    # ── 8. 低相关4因子组合 vs 全8因子等权 ────────────────────────────
    header("Step 6: 低相关组合 vs 全8因子等权")
    low_corr_4 = select_low_corr_factors(full_corr, k=4)
    subheader(f"低相关4因子: {', '.join(low_corr_4)}")

    # 全8因子等权
    all_returns = equal_weight_portfolio_returns(
        factor_panels, list(factor_panels.keys()), close
    )
    low_returns = equal_weight_portfolio_returns(factor_panels, low_corr_4, close)

    if all_returns.empty or low_returns.empty:
        print("  ✗ 组合收益为空")
        return

    all_metrics = compute_perf_metrics(all_returns)
    low_metrics = compute_perf_metrics(low_returns)

    subheader("绩效对比")
    perf_df = pd.DataFrame(
        {
            "全8因子等权": all_metrics,
            "低相关4因子": low_metrics,
        }
    )
    print_table(perf_df, title=None)

    subheader("关键指标差异 (低相关 - 全因子)")
    sharpe_diff = low_metrics["sharpe"] - all_metrics["sharpe"]
    mdd_diff = low_metrics["mdd"] - all_metrics["mdd"]
    summary(
        {
            "Sharpe 差": f"{sharpe_diff:+.3f}",
            "MDD 差": f"{mdd_diff:+.4f}",
            "MDD 是否更小 (更接近0)": "是" if mdd_diff > 0 else "否",
            "Sharpe 是否更高": "是" if sharpe_diff > 0 else "否",
        }
    )

    # ── 9. 结论 ────────────────────────────────────────────────────
    header("结论")
    if not abs_changes.empty:
        regime_stable = abs_changes.mean() < 0.05
        print(
            f"  1. 换月变化平均 {abs_changes.mean():.4f} -> "
            f"{'相关结构稳定' if regime_stable else '相关结构波动较大'}"
        )
    if len(monthly) >= 2:
        trend_dir = (
            "上升" if last_3 > first_3 else ("下降" if last_3 < first_3 else "平稳")
        )
        print(
            f"  2. 2024->2026 平均相关性 {trend_dir} ({first_3:+.4f} -> {last_3:+.4f})"
        )
    print(
        f"  3. 低相关4因子 Sharpe = {low_metrics['sharpe']:+.3f} vs 全8因子 {all_metrics['sharpe']:+.3f}"
    )
    print(
        f"  4. 低相关4因子 MDD    = {low_metrics['mdd']:+.4f} vs 全8因子 {all_metrics['mdd']:+.4f}"
    )
    if mdd_diff > 0 and sharpe_diff > 0:
        print("  [结论] 低相关组合在 MDD 和 Sharpe 上均优于全因子等权 (多样化有效)")
    elif mdd_diff > 0:
        print("  [结论] 低相关组合 MDD 更小但 Sharpe 略低 (多样化降低风险但未提升收益)")
    elif sharpe_diff > 0:
        print("  [结论] 低相关组合 Sharpe 更高但 MDD 没改善")
    else:
        print("  [结论] 低相关组合未呈现明显优势")

    done()


if __name__ == "__main__":
    main()
