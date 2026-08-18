#!/usr/bin/env python3
"""
Fusion #06: Trimmed-Mean 融合

对比四种融合方案:
  A. Baseline: 截面 z-score 等权均值
  B. Trimmed-Mean(trim=1): 去掉最高和最低值后取均值
  C. Trimmed-Mean(trim=2): 去掉最高两个和最低两个后取均值
  D. Median: 取中位数（对照）

目标: 抗离群值, 比中位数更充分利用信息
原理: trimmed-mean 在去极端值后保留更多有效信号, 比 median 方差更小

选取 8+1 个互补因子（4 估值 + 2 动量 + 2 波动率 + 1 流动性）:
  - pb_ratio, pe_ratio, ps_ratio, pcf_ratio
  - rsi_14, rsi_6
  - boll_pct_b, boll_width
  + turnover_ratio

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
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    "rsi_14",
    "rsi_6",
    "boll_pct_b",
    "boll_width",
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
    return [
        p.reindex(index=dates, columns=syms) for p in panels.values() if not p.empty
    ]


def _zscore_scale(panels: dict[str, pd.DataFrame]) -> list[pd.DataFrame]:
    dates, syms = _common_index(panels)
    aligned = _align_all(panels, dates, syms)
    scaled = []
    for a in aligned:
        col_mean = a.mean(axis=1)
        col_std = a.std(axis=1).replace(0, np.nan)
        z = a.sub(col_mean, axis=0).div(col_std, axis=0)
        scaled.append(z)
    return scaled


def compute_value_mean(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    datas, syms = _common_index(panels)
    scaled = _zscore_scale(panels)
    stacked = np.stack([s.values for s in scaled], axis=-1)
    mean = np.nanmean(stacked, axis=-1)
    return pd.DataFrame(mean, index=datas, columns=syms)


def compute_trimmed_mean(panels: dict[str, pd.DataFrame], trim: int) -> pd.DataFrame:
    dates, syms = _common_index(panels)
    scaled = _zscore_scale(panels)
    stacked = np.stack([s.values for s in scaled], axis=-1)
    n_factors = stacked.shape[-1]
    k = min(trim, n_factors // 2)
    sorted_ = np.sort(stacked, axis=-1)
    if k > 0:
        trimmed = sorted_[..., k:-k]
    else:
        trimmed = sorted_
    result = np.nanmean(trimmed, axis=-1)
    return pd.DataFrame(result, index=dates, columns=syms)


def compute_median(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    dates, syms = _common_index(panels)
    scaled = _zscore_scale(panels)
    stacked = np.stack([s.values for s in scaled], axis=-1)
    med = np.nanmedian(stacked, axis=-1)
    return pd.DataFrame(med, index=dates, columns=syms)


def _compute_ls_stats(ls: pd.Series, label: str) -> dict:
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
        "n_days": int(ls.dropna().shape[0]),
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print("Fusion #06: Trimmed-Mean 融合")
    print(f"{START} → {END}")
    print("=" * 70)

    cache = FactorCache()
    eval_ = FactorEval()

    print(f"\n[1] 加载 {len(FACTOR_NAMES)} 个因子...")
    panels, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=3)
    available = list(panels.keys())
    print(f"    可用因子: {len(available)}/{len(FACTOR_NAMES)} → {available}")
    print(f"    Returns shape: {returns.shape}")

    print("\n[2] 计算融合方案 (Baseline / Trimmed-1 / Trimmed-2 / Median)...")

    fused_base = compute_value_mean(panels)
    fused_t1 = compute_trimmed_mean(panels, trim=1)
    fused_t2 = compute_trimmed_mean(panels, trim=2)
    fused_med = compute_median(panels)

    common_dates = fused_base.index.intersection(returns.index)
    returns_aligned = returns.loc[common_dates]

    base_ls = eval_.long_short(
        fused_base.loc[common_dates], returns_aligned, n_groups=10
    )
    t1_ls = eval_.long_short(fused_t1.loc[common_dates], returns_aligned, n_groups=10)
    t2_ls = eval_.long_short(fused_t2.loc[common_dates], returns_aligned, n_groups=10)
    med_ls = eval_.long_short(fused_med.loc[common_dates], returns_aligned, n_groups=10)

    ic_base = eval_.ic(fused_base.loc[common_dates], returns_aligned)
    ic_t1 = eval_.ic(fused_t1.loc[common_dates], returns_aligned)
    ic_t2 = eval_.ic(fused_t2.loc[common_dates], returns_aligned)
    ic_med = eval_.ic(fused_med.loc[common_dates], returns_aligned)

    ic_rows = []
    for label, ic_s in [
        ("Baseline", ic_base),
        ("Trimmed-1", ic_t1),
        ("Trimmed-2", ic_t2),
        ("Median", ic_med),
    ]:
        s = eval_.ic_summary(ic_s)
        ic_rows.append(
            {
                "method": label,
                "mean_ic": s["mean_ic"],
                "std_ic": s["std_ic"],
                "ir": s["ir"],
                "t_stat": s["t_stat"],
                "p_value": s["p_value"],
                "pos_pct": s["pos_pct"],
                "n_days": s["n_days"],
            }
        )

    ls_results = [
        _compute_ls_stats(base_ls, "Baseline"),
        _compute_ls_stats(t1_ls, "Trimmed-1"),
        _compute_ls_stats(t2_ls, "Trimmed-2"),
        _compute_ls_stats(med_ls, "Median"),
    ]

    print("\n[3] IC 对比:")
    ic_df = pd.DataFrame(ic_rows)
    print(ic_df.to_string(index=False))

    print("\n[4] Long-Short 十分位收益对比:")
    ls_df = pd.DataFrame(ls_results)
    print(ls_df.to_string(index=False))

    if base_ls.notna().sum() > 0:
        aligned_ls = pd.concat([base_ls, t1_ls, t2_ls, med_ls], axis=1, join="inner")
        aligned_ls.columns = ["Baseline", "Trimmed1", "Trimmed2", "Median"]
        corr = aligned_ls.corr()
        print("\n[5] L-S 收益相关性:")
        print(corr.round(4).to_string())

    combined = ic_df.merge(ls_df, on="method", suffixes=("_ic", "_ls"))
    print("\n[6] 合并对比 (IC + L-S):")
    print(combined.to_string(index=False))

    print(f"\n耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
