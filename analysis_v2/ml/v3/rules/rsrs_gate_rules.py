# ruff: noqa: PLR0915
"""RSRS 择时门控 (报告模板 2 ETF 轮动的 RSRS 信号)。

定位
----
计算 RSRS (Resistance Support Relative Strength) 指标, 输出买入/卖出/中性信号。

RSRS 算法 (报告 §八 模板 2):
    slope, r2 = OLS(high ~ low + const, lookback=18)
    zscore = (slope[-1] - mean(slope)) / std(slope)
    signal = zscore * r2
    BUY  if signal > threshold_buy
    SELL if signal < threshold_sell
    HOLD otherwise

输出 schema (兼容 v3/rules):
    trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level / rsrs_signal / rsrs_zscore / rsrs_r2

    pass_flag = 1 表示 gate 激活 (满足买入条件)
    pass_flag = 0 表示 gate 不激活 (持币/卖出)
    rsrs_signal 列: "buy" | "sell" | "hold"
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_rsrs(
    df: pd.DataFrame,
    *,
    lookback: int = 18,
    threshold_buy: float = 0.7,
    threshold_sell: float = -0.7,
) -> pd.DataFrame:
    """逐日 RSRS 计算, 返回 full DataFrame 追加 rsrs_* 列。

    依赖列:
        high / low / instrument

    对每只 instrument 独立 rolling(lookback) OLS, 计算:
        slope, r2, zscore, signal = zscore * r2

    输出多列: rsrs_slope / rsrs_r2 / rsrs_zscore / rsrs_signal /
              rsrs_direction (str: buy/sell/hold)。

    缺列时全部返回 NaN / "hold"。
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rsrs_slope"] = np.nan
    out["rsrs_r2"] = np.nan
    out["rsrs_zscore"] = np.nan
    out["rsrs_signal"] = np.nan
    out["rsrs_direction"] = "hold"

    if not {"high", "low", "instrument"}.issubset(df.columns):
        logger.warning("compute_rsrs: 缺 high/low/instrument 列")
        return out
    if len(df) < lookback:
        logger.warning("compute_rsrs: 数据不足 %d 日", lookback)
        return out

    out = out.copy()
    for _inst, grp in df.groupby("instrument"):
        high = grp["high"].values.astype(np.float64)
        low = grp["low"].values.astype(np.float64)
        idx = grp.index
        n = len(high)

        slopes = np.full(n, np.nan)
        r2s = np.full(n, np.nan)

        for i in range(lookback - 1, n):
            lo = low[i - lookback + 1 : i + 1]
            hi = high[i - lookback + 1 : i + 1]
            if np.isnan(lo).any() or np.isnan(hi).any():
                continue

            a_mat = np.c_[lo, np.ones(lookback)]
            try:
                beta, *_ = np.linalg.lstsq(a_mat, hi, rcond=None)
            except np.linalg.LinAlgError:
                continue
            slope_i = beta[0]
            hi_pred = a_mat @ beta
            resid = hi - hi_pred
            ss_res = np.sum(resid ** 2)
            ss_tot = np.sum((hi - np.mean(hi)) ** 2)
            r2_i = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

            slopes[i] = slope_i
            r2s[i] = max(r2_i, 0.0)

        # z-score
        slope_series = pd.Series(slopes)
        mean_slope = slope_series.rolling(lookback, min_periods=lookback).mean()
        std_slope = slope_series.rolling(lookback, min_periods=lookback).std()
        zscore = (slopes - mean_slope) / std_slope.replace(0, np.nan)

        signal = zscore * r2s

        if len(idx) > 0:
            out.loc[idx, "rsrs_slope"] = slopes
            out.loc[idx, "rsrs_r2"] = r2s
            out.loc[idx, "rsrs_zscore"] = zscore
            out.loc[idx, "rsrs_signal"] = signal

            dir_mask = pd.Series("hold", index=grp.index)
            buy_mask = (signal > threshold_buy).values
            sell_mask = (signal < threshold_sell).values
            dir_mask.loc[:] = "hold"
            dir_mask.iloc[:] = "hold"
            if buy_mask.any():
                dir_mask.iloc[buy_mask] = "buy"
            if sell_mask.any():
                dir_mask.iloc[sell_mask] = "sell"
            out.loc[idx, "rsrs_direction"] = dir_mask.values

    return out


def apply_rsrs_gate(
    df: pd.DataFrame,
    *,
    lookback: int = 18,
    threshold_buy: float = 0.7,
    threshold_sell: float = -0.7,
) -> pd.DataFrame:
    """RSRS 门控输出 (v3/rules schema)。

    输出列:
        trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level /
        rsrs_signal (float) / rsrs_r2 (float) / rsrs_direction (str: buy/sell/hold)

    如果 sig = zscore * r2 > threshold_buy → pass_flag=1 (激活/买入)
    如果 sig < threshold_sell → pass_flag=0 (不激活/卖出)
    中间 → pass_flag=1 (hold, 保持现有仓位不动)
    """
    rsrs_df = compute_rsrs(
        df,
        lookback=lookback,
        threshold_buy=threshold_buy,
        threshold_sell=threshold_sell,
    )

    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = "rsrs_no_buy_signal"
    out["rule_id"] = "rsrs_gate"
    out["rule_level"] = "L1"
    out["rsrs_direction"] = rsrs_df["rsrs_direction"].values
    out["rsrs_signal"] = rsrs_df["rsrs_signal"].values
    out["rsrs_r2"] = rsrs_df["rsrs_r2"].values

    buy_mask = rsrs_df["rsrs_direction"].values == "buy"
    out.loc[buy_mask, "pass_flag"] = 1
    out.loc[buy_mask, "reject_reason"] = ""

    unknown_mask = rsrs_df["rsrs_direction"].isna()
    out.loc[unknown_mask, "reject_reason"] = "rsrs_insufficient_data"

    return out


__all__ = [
    "apply_rsrs_gate",
    "compute_rsrs",
]
