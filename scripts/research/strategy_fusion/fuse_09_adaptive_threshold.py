#!/usr/bin/env python3
"""fuse_09 自适应极端样本阈值研究.

验证不同极端样本阈值 (5%~30%) 对因子 IC 的影响,
并区分高/低波动期看最佳阈值是否随市场状态变化.

思路:
  1. 加载 8 个因子和收益率
  2. 对每个阈值 (5%,10%,15%,20%,25%,30%):
     截断收益率: 只保留 top/bottom pct 样本, 中间置 NaN
     计算全量 IC 和各阈值 IC
     找该阈值下 IC 最高的因子
  3. 额外维度:
     20d 波动率划分高/低波动期
     分别看不同状态下各阈值 IC 表现
  4. 输出:
     阈值 vs IC 曲线 (找拐点)
     高/低波动不同最佳阈值
     建议: 固定 or 自适应阈值

数据: 2024-01-01 → 2026-06-01

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_09_adaptive_threshold.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader, summary

START = "2024-01-01"
END = "2026-06-01"
VOL_WINDOW = 20

FACTOR_NAMES = [
    "close_max_div_min_1m",
    "atr_14",
    "rsi_14",
    "volume_std_20",
    "mom10",
    "macd",
    "bbic",
    "gs_ret_std_20",
]

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def extreme_returns(
    returns: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    result = returns.copy()
    for dt in result.index:
        row = result.loc[dt]
        valid = row.dropna()
        if len(valid) < 100:
            result.loc[dt] = np.nan
            continue
        n_extreme = max(int(len(valid) * threshold), 5)
        sorted_idx = valid.sort_values().index
        keep = sorted_idx[:n_extreme].union(sorted_idx[-n_extreme:])
        mask = pd.Series(False, index=row.index)
        mask[keep] = True
        result.loc[dt] = np.where(mask, row, np.nan)
    return result


def classify_vol_regime(ohlcv: dict[str, pd.DataFrame]) -> pd.Series:
    close = ohlcv["close"]
    daily_ret = close.pct_change()
    vol_20 = daily_ret.rolling(VOL_WINDOW).std()
    cross_median = vol_20.median(axis=1)
    threshold = cross_median.median()
    return (cross_median > threshold).map({True: "high_vol", False: "low_vol"})


def eval_threshold(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    factor_name: str,
    threshold: float,
    eval_: FactorEval,
    regime: pd.Series | None = None,
) -> dict:
    ic_full = eval_.ic(factor, returns)
    sum_full = eval_.ic_summary(ic_full)

    ext_ret = extreme_returns(returns, threshold)
    ic_ext = eval_.ic(factor, ext_ret)
    sum_ext = eval_.ic_summary(ic_ext)

    result = {
        "factor": factor_name,
        "threshold_pct": f"{threshold:.0%}",
        "threshold": threshold,
        "mean_ic_full": sum_full.get("mean_ic", np.nan),
        "ir_full": sum_full.get("ir", np.nan),
        "mean_ic_extreme": sum_ext.get("mean_ic", np.nan),
        "ir_extreme": sum_ext.get("ir", np.nan),
        "ic_diff": (sum_ext.get("mean_ic", 0) or 0) - (sum_full.get("mean_ic", 0) or 0),
        "ir_diff": (sum_ext.get("ir", 0) or 0) - (sum_full.get("ir", 0) or 0),
    }

    if regime is not None:
        for state in ("high_vol", "low_vol"):
            mask = regime.reindex(ic_ext.index).fillna("low_vol") == state
            ic_state = ic_ext[mask.values].dropna()
            if len(ic_state) < 10:
                result[f"ic_{state}"] = np.nan
            else:
                result[f"ic_{state}"] = ic_state.mean()
    return result


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    eval_ = FactorEval()

    header("自适应极端样本阈值研究")
    print(f"  数据范围: {START} → {END}")
    print(f"  因子数量: {len(FACTOR_NAMES)}")
    print(f"  阈值测试: {', '.join(f'{t:.0%}' for t in THRESHOLDS)}")
    print(f"  波动窗口: {VOL_WINDOW}d")

    subheader("加载因子和收益率")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END)
    available = [n for n in FACTOR_NAMES if n in factors]
    missing = [n for n in FACTOR_NAMES if n not in factors]
    if missing:
        print(f"  ⚠ 缺失: {', '.join(missing)}")
    print(
        f"  ✓ {len(available)} 个因子, 收益率: {returns.shape[0]}d × {returns.shape[1]} 标的"
    )
    if not available:
        print("  无可用因子, 退出")
        return

    subheader("计算波动率状态")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    regime = classify_vol_regime(ohlcv)
    n_high = int((regime == "high_vol").sum())
    n_low = int((regime == "low_vol").sum())
    print(f"  high_vol: {n_high} 天  |  low_vol: {n_low} 天")

    subheader("逐因子逐阈值计算 IC")
    all_rows: list[dict] = []
    for threshold in THRESHOLDS:
        for name in available:
            row = eval_threshold(factors[name], returns, name, threshold, eval_, regime)
            all_rows.append(row)

    df = pd.DataFrame(all_rows)

    # ── 1. 整体: 各阈值平均 IC ────────────────────────────
    header("Part A — 阈值 vs IC 曲线")
    agg = (
        df.groupby("threshold")[["mean_ic_full", "mean_ic_extreme", "ic_diff"]]
        .mean()
        .round(5)
    )
    agg.index = [f"{t:.0%}" for t in THRESHOLDS]
    print_table(agg, title="不同阈值下平均 IC (跨因子)")

    best_threshold_row = df.groupby("threshold")["mean_ic_extreme"].mean()
    best_t = best_threshold_row.idxmax()
    print(f"\n  → 最佳阈值: {best_t:.0%} (平均 IC = {best_threshold_row.max():.5f})")

    ic_improved_count = (
        df.groupby("threshold")["ic_diff"]
        .apply(lambda x: (x > 0).sum())
        .to_frame("improve_n")
    )
    ic_improved_count["total_n"] = df.groupby("threshold").size()
    ic_improved_count["improve_pct"] = (
        ic_improved_count["improve_n"] / ic_improved_count["total_n"] * 100
    ).round(1)
    print_table(ic_improved_count, title="各阈值 IC 改善因子数")

    # ── 2. 按波动率状态 ──────────────────────────────────
    header("Part B — 高/低波动下不同最佳阈值")
    by_state: list[dict] = []
    for state, label in [("high_vol", "高波动"), ("low_vol", "低波动")]:
        col = f"ic_{state}"
        if col not in df.columns:
            continue
        state_agg = df.groupby("threshold")[col].mean().round(5)
        best_s = state_agg.idxmax()
        by_state.append(
            {
                "状态": label,
                "最佳阈值": f"{best_s:.0%}",
                "IC": f"{state_agg[best_s]:.5f}",
                f"总体最佳({best_t:.0%})IC": f"{state_agg[best_t]:.5f}",
                "Δ": f"{state_agg[best_s] - state_agg[best_t]:+.5f}",
            }
        )
    if by_state:
        print_table(pd.DataFrame(by_state), title="不同波动状态下的最佳阈值")

    # ── 每个因子最佳阈值 ──────────────────────────────────
    header("Part C — 每因子最佳阈值")
    best_per_factor: list[dict] = []
    for name in available:
        sub = df[df["factor"] == name].copy()
        if sub.empty:
            continue
        best = sub.loc[sub["mean_ic_extreme"].idxmax()]
        best_per_factor.append(
            {
                "因子": name,
                "最佳阈值": best["threshold_pct"],
                "IC": f"{best['mean_ic_extreme']:.5f}",
                "全量IC": f"{best['mean_ic_full']:.5f}",
                "Δ": f"{best['ic_diff']:+.5f}",
            }
        )
    if best_per_factor:
        print_table(pd.DataFrame(best_per_factor), title="各因子最佳阈值")

    # ── 结论 ────────────────────────────────────────────
    header("Part D — 结论与建议")
    overall_improve = (df["ic_diff"] > 0).mean()
    best_threshold_overall = df.groupby("threshold")["mean_ic_extreme"].mean()
    best_global = best_threshold_overall.idxmax()
    best_global_ic = best_threshold_overall.max()

    full_ic_avg = df["mean_ic_full"].mean()
    extreme_ic_avg = df["mean_ic_extreme"].mean()
    print(f"  全量标签平均 IC: {full_ic_avg:.5f}")
    print(f"  极端标签最优平均 IC (阈值 {best_global:.0%}): {best_global_ic:.5f}")
    print(f"  IC 改善因子占比: {overall_improve:.1%}")

    # 看高低波动下阈值是否一致
    if "ic_high_vol" in df.columns and "ic_low_vol" in df.columns:
        high_best = df.groupby("threshold")["ic_high_vol"].mean().idxmax()
        low_best = df.groupby("threshold")["ic_low_vol"].mean().idxmax()
        if high_best != low_best:
            print(f"\n  高波动最佳: {high_best:.0%}  vs  低波动最佳: {low_best:.0%}")
            print("  → 建议使用自适应阈值 (根据波动率切换)")
        else:
            print(f"\n  高/低波动最佳阈值一致: {high_best:.0%}")
            print(f"  → 建议使用固定阈值 {high_best:.0%}")

    print("\n  最佳阈值拐点分析:")
    for _i, t in enumerate(THRESHOLDS):
        ic_val = best_threshold_overall[t]
        print(f"    {t:.0%}: IC={ic_val:.5f}")

    summary(
        {
            "全量平均 IC": f"{full_ic_avg:.5f}",
            f"极端最佳({best_global:.0%}) IC": f"{best_global_ic:.5f}",
            "IC 改善占比": f"{overall_improve:.1%}",
        },
        title="核心结论",
    )

    print(f"\n耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
