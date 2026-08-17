#!/usr/bin/env python3
"""
Fusion #05: 排序中位数融合 (Rank Median Fusion)

对比三种融合方案:
  A. Baseline: 每个因子等权平均 (value-weighted mean)
  B. Rank-Mean: 每个因子截面 rank(0-1), 取 mean
  C. Rank-Median: 每个因子截面 rank(0-1), 取 median (= 目标)

目标: 抗异常值, 提升融合得分的稳健性
原理: 中位数对单个因子的极端值不敏感, 比均值更鲁棒

选取 8+1 个互补因子（4 估值 + 2 动量 + 2 波动率 + 1 流动性）:
  - pb_ratio (估值)
  - pe_ratio (估值)
  - ps_ratio (估值)
  - pcf_ratio (估值)
  - rsi_14 (动量/反转)
  - rsi_6 (短期动量)
  - boll_pct_b (波动率位置)
  - boll_width (波动率宽度)
  + turnover_ratio (流动性)

数据范围: 2024-01-01 → 2026-06-01
"""

from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

FACTOR_NAMES = [
    # 4 估值因子
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    # 2 动量/反转因子
    "rsi_14",
    "rsi_6",
    # 2 波动率因子
    "boll_pct_b",
    "boll_width",
    # 1 流动性因子
    "turnover_ratio",
]

START = "2024-01-01"
END = "2026-06-01"


def _common_index(panels: dict[str, pd.DataFrame]) -> tuple[pd.Index, pd.Index]:
    if not panels:
        return pd.Index([]), pd.Index([])
    dates = list(panels.values())[0].index
    syms = list(panels.values())[0].columns
    for p in panels.values():
        dates = dates.intersection(p.index)
        syms = syms.intersection(p.columns)
    return dates, syms


def _align_all(
    panels: dict[str, pd.DataFrame],
    dates: pd.Index,
    syms: pd.Index,
) -> list[pd.DataFrame]:
    aligned = []
    for _name, p in panels.items():
        if p.empty:
            continue
        aligned.append(p.reindex(index=dates, columns=syms))
    return aligned


def compute_rank_median(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """每个股票取所有因子 rank 的中位数作为融合得分。"""
    dates, syms = _common_index(panels)
    if len(dates) == 0 or len(syms) == 0:
        return pd.DataFrame()
    aligned = _align_all(panels, dates, syms)
    if not aligned:
        return pd.DataFrame()
    all_ranks = [a.rank(axis=1, pct=True) for a in aligned]
    stacked = np.stack([r.values for r in all_ranks], axis=-1)
    median = np.nanmedian(stacked, axis=-1)
    return pd.DataFrame(median, index=dates, columns=syms)


def compute_rank_mean(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """每个股票取所有因子 rank 的均值作为融合得分。"""
    dates, syms = _common_index(panels)
    if len(dates) == 0 or len(syms) == 0:
        return pd.DataFrame()
    aligned = _align_all(panels, dates, syms)
    if not aligned:
        return pd.DataFrame()
    all_ranks = [a.rank(axis=1, pct=True) for a in aligned]
    stacked = np.stack([r.values for r in all_ranks], axis=-1)
    mean = np.nanmean(stacked, axis=-1)
    return pd.DataFrame(mean, index=dates, columns=syms)


def compute_value_mean(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """每个股票取所有因子原始值 z-score 后等权均值作为融合得分（baseline）。"""
    dates, syms = _common_index(panels)
    if len(dates) == 0 or len(syms) == 0:
        return pd.DataFrame()
    aligned = _align_all(panels, dates, syms)
    if not aligned:
        return pd.DataFrame()
    all_scaled = []
    for a in aligned:
        col_mean = a.mean(axis=1)
        col_std = a.std(axis=1).replace(0, np.nan)
        z = a.sub(col_mean, axis=0).div(col_std, axis=0)
        all_scaled.append(z)
    stacked = np.stack([s.values for s in all_scaled], axis=-1)
    mean = np.nanmean(stacked, axis=-1)
    return pd.DataFrame(mean, index=dates, columns=syms)


def compute_ls_stats(ls: pd.Series, label: str) -> dict:
    ic_summary = FactorEval.ic_summary(ls)
    mean_ret = float(ls.mean())
    std_ret = float(ls.std())
    sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0.0
    cum = float(np.cumprod(1 + ls).prod() - 1)
    pos_pct = float((ls > 0).mean())
    return {
        "method": label,
        "mean_daily_return": round(mean_ret * 100, 4),
        "std_daily_return": round(std_ret * 100, 4),
        "sharpe": round(sharpe, 4),
        "cum_return": round(cum * 100, 2),
        "pos_pct": round(pos_pct, 4),
        "t_stat": ic_summary["t_stat"],
        "p_value": ic_summary["p_value"],
        "n_days": ic_summary["n_days"],
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print("Fusion #05: 排序中位数融合 (Rank Median Fusion)")
    print(f"{START} → {END}")
    print("=" * 70)

    cache = FactorCache()
    eval_ = FactorEval()

    print(f"\n[1] 加载 {len(FACTOR_NAMES)} 个因子...")
    panels, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=3)
    available = list(panels.keys())
    print(f"    可用因子: {len(available)}/{len(FACTOR_NAMES)} → {available}")
    print(f"    Returns shape: {returns.shape}")

    print("\n[2] 计算三种融合方案...")

    fused_base = compute_value_mean(panels)
    fused_rank_mean = compute_rank_mean(panels)
    fused_rank_median = compute_rank_median(panels)

    common_dates = fused_base.index.intersection(returns.index)
    returns_aligned = returns.loc[common_dates]

    base_ls = eval_.long_short(
        fused_base.loc[common_dates], returns_aligned, n_groups=10
    )
    rank_mean_ls = eval_.long_short(
        fused_rank_mean.loc[common_dates], returns_aligned, n_groups=10
    )
    rank_median_ls = eval_.long_short(
        fused_rank_median.loc[common_dates], returns_aligned, n_groups=10
    )

    results = [
        compute_ls_stats(base_ls, "Baseline (Value-Mean)"),
        compute_ls_stats(rank_mean_ls, "Rank-Mean"),
        compute_ls_stats(rank_median_ls, "Rank-Median"),
    ]

    df = pd.DataFrame(results)
    print("\n[3] Long-Short 十分位对比:")
    print(df.to_string(index=False))

    if rank_median_ls.notna().sum() > 0 and base_ls.notna().sum() > 0:
        aligned = pd.concat(
            [base_ls, rank_mean_ls, rank_median_ls], axis=1, join="inner"
        )
        aligned.columns = ["Baseline", "RankMean", "RankMedian"]
        corr = aligned.corr()
        print("\n[4] L-S 收益相关性:")
        print(corr.round(4).to_string())

    print(f"\n耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
