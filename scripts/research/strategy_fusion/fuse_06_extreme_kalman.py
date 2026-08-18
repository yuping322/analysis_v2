#!/usr/bin/env python3
"""fuse_06 极端样本训练 + 卡尔曼滤波去噪组合验证.

对比四组的 IC/IR/Sharpe/MDD:
  a) 原始因子 + 全样本训练 (baseline)
  b) 原始因子 + 极端样本训练 (extreme_pct=0.10)
  c) 卡尔曼平滑后因子 (EMA代理) + 全样本
  d) 卡尔曼平滑后因子 + 极端样本

核心问题: 卡尔曼去噪是否让极端样本训练更有效?

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_06_extreme_kalman.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

START, END = "2024-01-01", "2026-06-01"
EXTREME_PCT = 0.10
KALMAN_ALPHA = 0.3  # EMA平滑系数 (卡尔曼代理: alpha高≈快适应, alpha低≈更平滑)

FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]

GROUPS = [
    "a) 原始+全样本(baseline)",
    "b) 原始+极端",
    "c) 卡尔曼+全样本",
    "d) 卡尔曼+极端",
]


def kalman_smooth(panel: pd.DataFrame, alpha: float = KALMAN_ALPHA) -> pd.DataFrame:
    """用EMA近似卡尔曼平滑."""
    return panel.ewm(alpha=alpha, adjust=False).mean()


def extreme_mask(returns: pd.DataFrame, pct: float) -> pd.DataFrame:
    """标记极端收益率样本: 每期取 top/bottom pct."""
    mask = pd.DataFrame(False, index=returns.index, columns=returns.columns)
    for dt in returns.index:
        r = returns.loc[dt].dropna()
        if len(r) < 100:
            continue
        threshold = r.quantile([pct, 1 - pct])
        lower, upper = threshold.iloc[0], threshold.iloc[1]
        mask.loc[dt, r.index] = (r <= lower) | (r >= upper)
    return mask


def composite_ic(factors: dict[str, pd.DataFrame], returns: pd.DataFrame) -> pd.Series:
    """等权融合 + 截面秩标准化."""
    names = [k for k, v in factors.items() if not v.empty]
    if not names:
        return pd.Series(dtype=float)
    common_symbols = list(set.intersection(*(set(factors[n].columns) for n in names)))
    common_dates = sorted(
        set.intersection(*(set(factors[n].index) for n in names), set(returns.index))
    )
    if len(common_dates) < 10 or len(common_symbols) < 50:
        return pd.Series(dtype=float)
    ranks = []
    for n in names:
        p = factors[n].loc[common_dates, common_symbols]
        ranks.append(p.rank(axis=1, pct=True))
    composite = pd.concat(ranks, axis=0).groupby(level=0).mean()
    if isinstance(composite, pd.Series):
        composite = composite.to_frame("c")
    else:
        composite.columns = ["c"] if composite.shape[1] == 1 else composite.columns
    return FactorEval.ic(composite, returns.loc[common_dates, common_symbols])


def run_cum_sharpe(ic_series: pd.Series) -> float:
    """将IC序列视为日内收益计算累积Sharpe (IR的另一种表达)."""
    clean = ic_series.dropna()
    if len(clean) < 10:
        return np.nan
    return float(clean.mean() / clean.std() * np.sqrt(252)) if clean.std() > 0 else 0.0


def rolling_ic_sharpe(ic_series: pd.Series, window: int = 60) -> pd.Series:
    """滚动窗口的IC Sharpe."""
    rm = ic_series.rolling(window, min_periods=window // 2).mean()
    rs = ic_series.rolling(window, min_periods=window // 2).std()
    return rm / rs.replace(0, np.nan) * np.sqrt(252)


def max_drawdown(series: pd.Series) -> float:
    """计算累积IC序列的最大回撤."""
    cum = series.dropna().cumsum()
    if len(cum) < 5:
        return np.nan
    running_max = cum.expanding().max()
    dd = (cum - running_max) / running_max.abs().replace(0, np.nan)
    return float(dd.min())


def main():
    header("fuse_06 — Extreme + Kalman Fusion Study")
    print(f"  区间: {START} ~ {END}")
    print(f"  extreme_pct: {EXTREME_PCT}")
    print(f"  kalman_alpha (EMA): {KALMAN_ALPHA}")
    print(f"  因子: {', '.join(FACTOR_NAMES)}")
    print()

    cache = FactorCache()
    eval_obj = FactorEval()

    subheader("加载因子面板")
    panels = cache.get_many(FACTOR_NAMES, START, END, return_format="dict")
    panels = {k: v for k, v in panels.items() if not v.empty}
    print(f"  成功加载 {len(panels)}/{len(FACTOR_NAMES)} 个因子")

    subheader("加载收益率")
    returns = cache.daily_returns(START, END)
    print(f"  returns: {len(returns)} dates × {len(returns.columns)} symbols")

    subheader("计算卡尔曼平滑因子 (EMA代理)")
    kalman_panels = {k: kalman_smooth(v) for k, v in panels.items()}
    print(f"  平滑完成: {len(kalman_panels)} 个因子")

    subheader("计算极端样本掩码")
    mask = extreme_mask(returns, EXTREME_PCT)
    n_extreme = int(mask.sum().sum())
    n_total = mask.size
    print(
        f"  极端样本: {n_extreme}/{n_total} ({100 * n_extreme / max(n_total, 1):.1f}%)"
    )

    subheader("计算四种融合策略 IC")
    results = {}
    for label, factor_dict, use_extreme in [
        (GROUPS[0], panels, False),
        (GROUPS[1], panels, True),
        (GROUPS[2], kalman_panels, False),
        (GROUPS[3], kalman_panels, True),
    ]:
        r = returns.copy()
        if use_extreme:
            r = r.where(mask, other=np.nan)
        ic = composite_ic(factor_dict, r)
        summary_stats = eval_obj.ic_summary(ic)
        cum_sharpe = run_cum_sharpe(ic)
        mdd = max_drawdown(ic)
        results[label] = {
            "mean_ic": summary_stats["mean_ic"],
            "ir": summary_stats["ir"],
            "pos_pct": summary_stats["pos_pct"],
            "n_dates": summary_stats["n_days"],
            "cum_sharpe": round(cum_sharpe, 4),
            "mdd": round(mdd, 4),
        }
        ic_stat = f"mean_ic={summary_stats['mean_ic']:.4f}  ir={summary_stats['ir']:.2f}  n={summary_stats['n_days']}"
        print(f"  {label}: {ic_stat}")

    df = pd.DataFrame(results).T
    df.index.name = "version"
    print_table(df.round(4), "四组对比 (IC-based 指标)")

    subheader("关键发现")
    baseline_ic = results[GROUPS[0]]["mean_ic"]
    baseline_ir = results[GROUPS[0]]["ir"]
    for g in GROUPS[1:]:
        ic_ = results[g]["mean_ic"]
        ir_ = results[g]["ir"]
        if not np.isnan(ic_) and not np.isnan(baseline_ic):
            ic_improve = (ic_ - baseline_ic) / abs(baseline_ic) * 100
            ir_improve = (
                (ir_ - baseline_ir) / abs(baseline_ir) * 100 if baseline_ir != 0 else 0
            )
            print(f"  {g}:")
            print(f"    IC 变化: {ic_improve:+.1f}%  (IR 变化: {ir_improve:+.1f}%)")

    kalman_extreme_ic = results[GROUPS[3]]["mean_ic"]
    raw_extreme_ic = results[GROUPS[1]]["mean_ic"]
    if not np.isnan(kalman_extreme_ic) and not np.isnan(raw_extreme_ic):
        synergy = (kalman_extreme_ic - raw_extreme_ic) / abs(raw_extreme_ic) * 100
        print(f"\n  卡尔曼+极端 vs 原始+极端 IC 变化: {synergy:+.1f}%")
        if synergy > 0:
            print("  ✅ 卡尔曼去噪确实让极端样本训练更有效")
        else:
            print("  ❌ 卡尔曼+极端并不优于纯极端训练")

    print()


if __name__ == "__main__":
    main()
