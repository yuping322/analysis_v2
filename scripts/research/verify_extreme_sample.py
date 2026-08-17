"""
验证极端样本训练（只保留 Top + Bottom pct 标签）能否提升 ML IC.

对比两种标签方式:
  A) 全量标签: 保留所有样本的未来收益率
  B) 极端标签: 只保留未来收益率排名 top p% + bottom p% 的样本

测试不同极端阈值: 5%, 10%, 15%, 20%
数据范围: 2024-01-01 → 2026-06-01

用法:
    uv run python3 scripts/research/verify_extreme_sample.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader, summary

START = "2024-01-01"
END = "2026-06-01"

# 选取覆盖面广、有代表性的因子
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

THRESHOLDS = [0.05, 0.10, 0.15, 0.20]


def extreme_returns(
    returns: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """逐日截断收益率: 只保留排名 top/bottom threshold 的标签, 中间置 NaN.

    Args:
        returns: date × symbol 收益率面板
        threshold: 每端保留比例 (0.10 = 保留 top 10% + bottom 10%)

    Returns:
        同形状 DataFrame, 中间样本设为 NaN, 极端样本保留原值
    """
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


def compare_labels(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    name: str,
    threshold: float,
    eval_: FactorEval,
) -> dict:
    """对比全量标签 vs 极端标签的 IC 指标.

    Returns:
        {factor, threshold, mean_ic_full, ir_full, t_full,
         mean_ic_extreme, ir_extreme, t_extreme, ic_diff, ir_diff}
    """
    ic_full = eval_.ic(factor, returns)
    sum_full = eval_.ic_summary(ic_full)

    ext_ret = extreme_returns(returns, threshold)
    ic_ext = eval_.ic(factor, ext_ret)
    sum_ext = eval_.ic_summary(ic_ext)

    return {
        "factor": name,
        "threshold": f"{threshold:.0%}",
        "mean_ic_full": sum_full.get("mean_ic", np.nan),
        "ir_full": sum_full.get("ir", np.nan),
        "t_full": sum_full.get("t_stat", np.nan),
        "mean_ic_extreme": sum_ext.get("mean_ic", np.nan),
        "ir_extreme": sum_ext.get("ir", np.nan),
        "t_extreme": sum_ext.get("t_stat", np.nan),
        "ic_diff": (sum_ext.get("mean_ic", 0) or 0) - (sum_full.get("mean_ic", 0) or 0),
        "ir_diff": (sum_ext.get("ir", 0) or 0) - (sum_full.get("ir", 0) or 0),
        "ic_full_n": sum_full.get("n_days", 0),
        "ic_extreme_n": sum_ext.get("n_days", 0),
    }


def main():
    cache = FactorCache()
    eval_ = FactorEval()

    header("极端样本训练 IC 验证")
    print(f"  数据范围: {START} → {END}")
    print(f"  因子数量: {len(FACTOR_NAMES)}")
    print(f"  阈值测试: {', '.join(f'{t:.0%}' for t in THRESHOLDS)}")

    # 加载因子和收益率
    subheader("加载因子数据")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END)
    available = [n for n in FACTOR_NAMES if n in factors]
    missing = [n for n in FACTOR_NAMES if n not in factors]
    if missing:
        print(f"  ⚠ 缺失因子 ({len(missing)}): {', '.join(missing)}")
    print(
        f"  ✓ 加载 {len(available)} 个因子, "
        f"收益率面板: {returns.shape[0]} 天 × {returns.shape[1]} 标的"
    )

    if not available:
        print("  无可用因子, 退出")
        return

    # 逐阈值逐因子计算
    all_rows: list[dict] = []
    for threshold in THRESHOLDS:
        subheader(f"阈值 = {threshold:.0%}")
        for name in available:
            row = compare_labels(
                factors[name],
                returns,
                name,
                threshold,
                eval_,
            )
            all_rows.append(row)
            delta = row["ic_diff"]
            sign = "+" if delta >= 0 else ""
            print(
                f"  {name:30s} "
                f"全量 IC={row['mean_ic_full']:+.4f}  "
                f"极端 IC={row['mean_ic_extreme']:+.4f}  "
                f"Δ={sign}{delta:+.4f}"
            )

    # 汇总表格
    header("汇总对比")
    df = pd.DataFrame(all_rows)

    for threshold in THRESHOLDS:
        subheader(f"阈值 {threshold:.0%}")
        subset = df[df["threshold"] == f"{threshold:.0%}"].copy()
        if subset.empty:
            continue
        show = subset[
            [
                "factor",
                "mean_ic_full",
                "ir_full",
                "mean_ic_extreme",
                "ir_extreme",
                "ic_diff",
                "ir_diff",
            ]
        ].round(4)
        print_table(show)

    # 总体统计
    header("总体统计")
    for threshold in THRESHOLDS:
        subset = df[df["threshold"] == f"{threshold:.0%}"]
        if subset.empty:
            continue
        ic_diffs = subset["ic_diff"].dropna()
        ir_diffs = subset["ir_diff"].dropna()
        improve_ic = (ic_diffs > 0).sum()
        improve_ir = (ir_diffs > 0).sum()
        summary(
            {
                "阈值": f"{threshold:.0%}",
                "因子数": len(subset),
                "IC 改善因子数": f"{improve_ic}/{len(subset)}",
                "平均 IC 提升": f"{ic_diffs.mean():+.4f}",
                "IR 改善因子数": f"{improve_ir}/{len(subset)}",
                "平均 IR 提升": f"{ir_diffs.mean():+.4f}",
            }
        )

    header("结论")
    total_rows = len(df)
    ic_improved = (df["ic_diff"] > 0).sum()
    ir_improved = (df["ir_diff"] > 0).sum()
    avg_ic_improvement = df["ic_diff"].mean()
    first_improved = (
        df.groupby("threshold")["ic_diff"].apply(lambda x: (x > 0).sum())
        if not df.empty
        else pd.Series()
    )
    print(f"  总对比次数: {total_rows}")
    print(
        f"  IC 改善次数: {ic_improved}/{total_rows} ({ic_improved / total_rows * 100:.1f}%)"
    )
    print(
        f"  IR 改善次数: {ir_improved}/{total_rows} ({ir_improved / total_rows * 100:.1f}%)"
    )
    print(f"  平均 IC 变化: {avg_ic_improvement:+.4f}")

    if ic_improved > total_rows * 0.5:
        print(
            f"\n  → 极端样本训练显著提升 IC (改善率 {ic_improved / total_rows * 100:.0f}%)"
        )
    else:
        print(
            f"\n  → 极端样本训练对 IC 无明显提升 (改善率 {ic_improved / total_rows * 100:.0f}%)"
        )


if __name__ == "__main__":
    main()
