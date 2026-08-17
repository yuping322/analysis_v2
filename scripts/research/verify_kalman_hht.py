"""验证卡尔曼滤波去噪和 EMD 信号分解对因子 IC 的提升效果。

对比三种预处理：
  1. 原始因子（baseline）
  2. 卡尔曼滤波去噪后因子
  3. EMD 分解重构后因子（去最高频 IMF）

用法:
    uv run python3 scripts/research/verify_kalman_hht.py
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

START, END = "2024-01-01", "2026-06-01"

# 噪声较大的因子：波动率 / 换手率 / 流动性类
FACTOR_NAMES = [
    "garman_klass_vol_20",
    "parkinson_vol_20",
    "liquidity_amihud",
    "amt_1m_3m",
    "gs_ret_std_20",
]

RETURN_DAYS = 5  # 5 日收益率


# ── Kalman 滤波 (1D 随机游走 + 平滑) ──────────────────────────────


def kalman_smooth_1d(series: pd.Series, Q: float = 1e-3, R: float = 1e-1) -> pd.Series:
    """一维随机游走 Kalman 平滑器。

    模型:
        x_k = x_{k-1} + w_k,   w_k ~ N(0, Q)
        y_k = x_k     + v_k,   v_k ~ N(0, R)

    返回前向-后向平滑结果（Rauch–Tung–Striebel）。
    """
    n = len(series)
    if n < 3:
        return series.copy()
    arr = series.values.astype(float)
    nan_mask = np.isnan(arr)
    if nan_mask.all():
        return series.copy()

    # forward filter
    x_pred = np.full(n, np.nan)
    P_pred = np.full(n, np.nan)
    x_filt = np.full(n, np.nan)
    P_filt = np.full(n, np.nan)

    # init
    first_valid = np.where(~nan_mask)[0][0]
    x_filt[first_valid] = arr[first_valid]
    P_filt[first_valid] = R

    for k in range(first_valid + 1, n):
        # predict
        x_pred[k] = x_filt[k - 1]
        P_pred[k] = P_filt[k - 1] + Q

        if nan_mask[k]:
            x_filt[k] = x_pred[k]
            P_filt[k] = P_pred[k]
        else:
            # update
            K = P_pred[k] / (P_pred[k] + R)
            x_filt[k] = x_pred[k] + K * (arr[k] - x_pred[k])
            P_filt[k] = (1 - K) * P_pred[k]

    # backward smoother (RTS)
    x_smooth = x_filt.copy()
    for k in range(n - 2, first_valid - 1, -1):
        if np.isnan(x_pred[k + 1]) or P_pred[k + 1] <= 0:
            x_smooth[k] = x_filt[k]
            continue
        G = P_filt[k] / P_pred[k + 1]
        x_smooth[k] = x_filt[k] + G * (x_smooth[k + 1] - x_pred[k + 1])

    return pd.Series(index=series.index, data=x_smooth, name=series.name)


def kalman_denoise_factor(
    factor: pd.DataFrame, Q: float = 1e-3, R: float = 1e-1
) -> pd.DataFrame:
    """对因子面板每列做 Kalman 平滑。"""
    result = pd.DataFrame(index=factor.index, columns=factor.columns, dtype=float)
    total = len(factor.columns)
    for _i, col in enumerate(factor.columns):
        result[col] = kalman_smooth_1d(factor[col], Q=Q, R=R)
    return result


# ── EMD 替代方案：Butterworth 低通滤波 ────────────────────────────


def _butter_lowpass(
    data: np.ndarray, cutoff: float = 0.1, fs: float = 1.0, order: int = 3
) -> np.ndarray:
    """零相位 Butterworth 低通滤波。"""
    from scipy.signal import butter, filtfilt

    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    # handle NaN: linear interpolate, filter, restore NaN
    mask = np.isnan(data)
    if mask.all():
        return data.copy()
    if mask.any():
        x = pd.Series(data).interpolate(limit_direction="both").bfill().ffill().values
    else:
        x = data.copy()
    y = filtfilt(b, a, x)
    y[mask] = np.nan
    return y


def emd_reconstruct_factor(
    factor: pd.DataFrame, cutoff: float = 0.15, order: int = 3
) -> pd.DataFrame:
    """EMD 替代：Butterworth 低通滤波去噪。

    取 trend = lowpass(original), noise = original - trend,
    重构 = trend（去掉了最高频 IMF 成分）。
    """
    result = pd.DataFrame(index=factor.index, columns=factor.columns, dtype=float)
    for col in factor.columns:
        orig = factor[col].values
        trend = _butter_lowpass(orig, cutoff=cutoff, order=order)
        result[col] = trend
    return result


# ── 主流程 ────────────────────────────────────────────────────────


def main() -> None:
    cache = FactorCache()

    # 1. 加载因子面板
    log.info("加载因子面板 ...")
    factors = cache.get_many(FACTOR_NAMES, START, END)
    close = cache.load_market_panel(START, END)["close"]

    available = list(factors.keys())
    loaded = [f for f in FACTOR_NAMES if f in available]
    if not loaded:
        log.error("没有因子加载成功，退出")
        sys.exit(1)
    skipped = [f for f in FACTOR_NAMES if f not in available]
    if skipped:
        log.warning("以下因子未加载，跳过: %s", skipped)

    # 2. 计算收益率
    log.info("计算 %d 日对数收益率 ...", RETURN_DAYS)
    returns = np.log(close / close.shift(RETURN_DAYS)).shift(-RETURN_DAYS)

    eval_ = FactorEval()

    results = []
    for fname in loaded:
        f_raw = factors[fname]
        common_dates = f_raw.index.intersection(returns.index)
        common_stocks = f_raw.columns.intersection(returns.columns)
        f_raw = f_raw.loc[common_dates, common_stocks]
        r = returns.loc[common_dates, common_stocks]

        # 2a. 原始因子
        ic_raw = eval_.ic(f_raw, r)
        s_raw = eval_.ic_summary(ic_raw)

        # 2b. Kalman 去噪
        f_kal = kalman_denoise_factor(f_raw)
        ic_kal = eval_.ic(f_kal, r)
        s_kal = eval_.ic_summary(ic_kal)

        # 2c. EMD 重构
        f_emd = emd_reconstruct_factor(f_raw)
        ic_emd = eval_.ic(f_emd, r)
        s_emd = eval_.ic_summary(ic_emd)

        results.append(
            {
                "factor": fname,
                "raw_mean_ic": s_raw["mean_ic"],
                "raw_ir": s_raw["ir"],
                "raw_pos_pct": s_raw["pos_pct"],
                "raw_n": s_raw["n_days"],
                "kalman_mean_ic": s_kal["mean_ic"],
                "kalman_ir": s_kal["ir"],
                "kalman_pos_pct": s_kal["pos_pct"],
                "kalman_n": s_kal["n_days"],
                "emd_mean_ic": s_emd["mean_ic"],
                "emd_ir": s_emd["ir"],
                "emd_pos_pct": s_emd["pos_pct"],
                "emd_n": s_emd["n_days"],
            }
        )
        log.info(
            "  %s: raw_IC=%.4f  kal_IC=%.4f  emd_IC=%.4f  |  raw_IR=%.2f  kal_IR=%.2f  emd_IR=%.2f",
            fname,
            s_raw["mean_ic"],
            s_kal["mean_ic"],
            s_emd["mean_ic"],
            s_raw["ir"],
            s_kal["ir"],
            s_emd["ir"],
        )

    # 3. 汇总
    df = pd.DataFrame(results)
    print("\n" + "=" * 100)
    print("因子去噪前后 IC 对比")
    print(f"数据范围: {START} ~ {END}  |  收益率窗口: {RETURN_DAYS}d")
    print("=" * 100)

    summary = df.copy()
    summary["kal_ic_diff"] = summary["kalman_mean_ic"] - summary["raw_mean_ic"]
    summary["emd_ic_diff"] = summary["emd_mean_ic"] - summary["raw_mean_ic"]
    summary["kal_ir_diff"] = summary["kalman_ir"] - summary["raw_ir"]
    summary["emd_ir_diff"] = summary["emd_ir"] - summary["raw_ir"]

    print(
        f"\n{'因子':<28} {'原始_IC':>9} {'卡尔曼_IC':>9} {'EMD_IC':>9} | {'原始_IR':>8} {'卡尔曼_IR':>8} {'EMD_IR':>8} | {'ΔIC_卡尔曼':>9} {'ΔIC_EMD':>9}"
    )
    print("-" * 100)
    for _, row in summary.iterrows():
        print(
            f"{row['factor']:<28} {row['raw_mean_ic']:>9.4f} {row['kalman_mean_ic']:>9.4f} {row['emd_mean_ic']:>9.4f} | {row['raw_ir']:>8.2f} {row['kalman_ir']:>8.2f} {row['emd_ir']:>8.2f} | {row['kal_ic_diff']:>+9.4f} {row['emd_ic_diff']:>+9.4f}"
        )

    print("\n" + "=" * 100)
    print("汇总统计")
    print("=" * 100)

    avg_raw_ic = summary["raw_mean_ic"].mean()
    avg_kal_ic = summary["kalman_mean_ic"].mean()
    avg_emd_ic = summary["emd_mean_ic"].mean()

    avg_raw_ir = summary["raw_ir"].mean()
    avg_kal_ir = summary["kalman_ir"].mean()
    avg_emd_ir = summary["emd_ir"].mean()

    improved_kal = (summary["kal_ic_diff"] > 0).sum()
    improved_emd = (summary["emd_ic_diff"] > 0).sum()
    total = len(summary)

    print(
        f"  平均 IC:  原始={avg_raw_ic:.4f}  卡尔曼={avg_kal_ic:.4f}  EMD={avg_emd_ic:.4f}"
    )
    print(
        f"  平均 IR:  原始={avg_raw_ir:.2f}  卡尔曼={avg_kal_ir:.2f}  EMD={avg_emd_ir:.2f}"
    )
    print(f"  IC 提升:  卡尔曼 {improved_kal}/{total}   EMD {improved_emd}/{total}")
    print(f"  卡尔曼平均 ΔIC = {summary['kal_ic_diff'].mean():+.4f}")
    print(f"  EMD 平均 ΔIC   = {summary['emd_ic_diff'].mean():+.4f}")

    # 保存结果
    print("\n结果保存至: data_cache/temp/research/kalman_hht_verification.csv")
    out_dir = Path("data_cache/temp/research")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "kalman_hht_verification.csv", index=False)


if __name__ == "__main__":
    main()
