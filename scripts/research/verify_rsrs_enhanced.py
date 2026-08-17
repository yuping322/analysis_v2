"""
验证 QuantsPlaybook 6 种 RSRS 变体在沪深300上的择时效果。

用法:
    uv run python3 scripts/research/verify_rsrs_enhanced.py

数据范围: 2018-01-01 ~ 2026-06-01
窗口: 18 日 (与原 RSRS 实现一致)
阈值: ±0.5, ±0.7, ±1.0
"""

from __future__ import annotations

import argparse
import glob as glob_mod
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "index_daily"


# =========================================================================
# 1. 数据加载
# =========================================================================


def load_index_ohlcv(
    symbol: str = "000300.SH",
    start: str = "2018-01-01",
    end: str = "2026-06-01",
) -> pd.DataFrame:
    """加载指数 OHLCV 数据."""
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    pattern = str(INDEX_DATA_DIR / "date=*" / "*.parquet")
    for fp in sorted(glob_mod.glob(pattern)):
        try:
            dt = pd.to_datetime(fp.split("/")[-2].replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        try:
            df = pd.read_parquet(
                fp, columns=["index_code", "high", "low", "close", "volume"]
            )
        except Exception:
            continue
        m = df[df["index_code"] == symbol]
        if m.empty:
            continue
        m = m.copy()
        m["date"] = dt
        records.append(m[["date", "high", "low", "close", "volume"]])

    if not records:
        print(f"WARN: no data for {symbol} in {start} ~ {end}")
        return pd.DataFrame()

    result = pd.concat(records, ignore_index=True)
    result = result.sort_values("date").reset_index(drop=True)
    return result.drop_duplicates(subset="date")


# =========================================================================
# 2. 六种 RSRS 变体
# =========================================================================


def compute_rsrs_variants(ohlcv: pd.DataFrame, window: int = 18) -> pd.DataFrame:
    """计算 6 种 RSRS 变体，返回 DataFrame.

    每列对应一种变体的信号值。
    """
    high = ohlcv["high"].values
    low = ohlcv["low"].values
    close = ohlcv["close"].values
    volume = ohlcv["volume"].values
    n = len(ohlcv)

    betas = np.full(n, np.nan)
    rsq = np.full(n, np.nan)
    # WLS: use actual volume as weights (higher volume → higher influence)
    wls_betas = np.full(n, np.nan)
    wls_rsq = np.full(n, np.nan)

    for i in range(window, n):
        hw = high[i - window : i]
        lw = low[i - window : i]
        if np.std(hw) < 1e-10 or np.std(lw) < 1e-10:
            continue
        # OLS
        slope, _, r_val, _, _ = stats.linregress(lw, hw)
        betas[i] = slope
        rsq[i] = r_val * r_val
        # WLS — exponential time decay (recent obs get higher weight)
        w = np.exp(np.linspace(-1, 0, window))
        w = w / w.sum()
        if np.std(lw * w) < 1e-10:
            wls_betas[i] = slope
            wls_rsq[i] = rsq[i]
        else:
            X = np.c_[np.ones(window), lw]
            W = np.diag(w)
            try:
                beta_wls = np.linalg.inv(X.T @ W @ X) @ (X.T @ W @ hw)
                wls_betas[i] = beta_wls[1]
                resid = hw - X @ beta_wls
                ss_res = (w * resid * resid).sum()
                ss_tot = (w * (hw - np.average(hw, weights=w)) ** 2).sum()
                wls_rsq[i] = 1.0 - ss_res / (ss_tot + 1e-10)
            except np.linalg.LinAlgError:
                wls_betas[i] = slope
                wls_rsq[i] = rsq[i]

    # --- 计算各变体 ---

    beta_series = pd.Series(betas)
    r2_series = pd.Series(rsq)
    wls_beta_series = pd.Series(wls_betas)
    wls_r2_series = pd.Series(wls_rsq)

    # rolling z-score
    beta_mean = beta_series.rolling(window=window).mean()
    beta_std = beta_series.rolling(window=window).std()
    z_score = (beta_series - beta_mean) / beta_std

    wls_beta_mean = wls_beta_series.rolling(window=window).mean()
    wls_beta_std = wls_beta_series.rolling(window=window).std()
    wls_z = (wls_beta_series - wls_beta_mean) / wls_beta_std

    # q: return volatility quantile (for passive RSRS)
    returns = pd.Series(np.diff(close, prepend=close[0]) / (close + 1e-10))
    vol_window = 60
    rolling_vol = returns.rolling(window=vol_window).std()
    # quantile of current vol among historical vol
    q_series = pd.Series(index=range(n), dtype=float)
    for i in range(window + vol_window, n):
        hist_vol = rolling_vol.iloc[: i + 1].dropna().values
        if len(hist_vol) < 2:
            continue
        q_series[i] = stats.percentileofscore(hist_vol, rolling_vol.iloc[i]) / 100.0
    q_series = q_series.clip(0.01, 0.99)

    # 1) RSRS_raw: raw beta
    rsrs_raw = beta_series.copy()

    # 2) RSRS_zscore: z(beta)
    rsrs_zscore = z_score.copy()

    # 3) RSRS_corrected: z(beta) * R²
    rsrs_corrected = z_score * r2_series

    # 4) RSRS_right_skew: z(beta) * R² * beta (right-skewed)
    rsrs_right_skew = z_score * r2_series * beta_series

    # 5) RSRS_passive: z(beta) * R²^(2*q) (dull/passive RSRS)
    q_filled = q_series.fillna(0.5)
    rsrs_passive = z_score * (r2_series ** (2 * q_filled))

    # 6) RSRS_wls: WLS version of passive RSRS
    wls_q_filled = q_series.fillna(0.5)
    rsrs_wls = wls_z * (wls_r2_series ** (2 * wls_q_filled))

    return pd.DataFrame(
        {
            "date": ohlcv["date"].values,
            "close": close,
            "RSRS_raw": rsrs_raw,
            "RSRS_zscore": rsrs_zscore,
            "RSRS_corrected": rsrs_corrected,
            "RSRS_right_skew": rsrs_right_skew,
            "RSRS_passive": rsrs_passive,
            "RSRS_wls": rsrs_wls,
        }
    )


# =========================================================================
# 3. 择时回测
# =========================================================================


def backtest_signal(
    df: pd.DataFrame,
    signal_col: str,
    upper_thresh: float = 0.7,
    lower_thresh: float = -0.7,
) -> dict:
    """RSRS 择时回测：信号 > upper → 买入，< lower → 卖出.

    Returns:
        绩效指标 dict.
    """
    sig = df[signal_col].values
    close = df["close"].values
    dates = df["date"].values
    n = len(df)

    # 过滤掉 nan
    valid = ~np.isnan(sig)
    if valid.sum() < 20:
        return {
            "variant": signal_col,
            "upper": upper_thresh,
            "lower": lower_thresh,
            "ann_return": np.nan,
            "sharpe": np.nan,
            "win_rate": np.nan,
            "trade_count": 0,
            "total_trades": 0,
            "max_drawdown": np.nan,
            "n_days": 0,
        }

    sig_v = sig[valid]
    close_v = close[valid]
    dates_v = dates[valid]

    position = 0  # 0: out, 1: in
    trades = []
    daily_returns = []

    for i in range(1, len(sig_v)):
        ret = (close_v[i] - close_v[i - 1]) / close_v[i - 1]
        daily_returns.append(ret * position)

        prev_pos = position

        if position == 0 and sig_v[i] > upper_thresh:
            position = 1
        elif position == 1 and sig_v[i] < lower_thresh:
            position = 0

        if position != prev_pos:
            entry_date = dates_v[i] if position == 1 else dates_v[i - 1]
            trades.append(
                {
                    "entry_date": entry_date if position == 1 else None,
                    "exit_date": dates_v[i] if position == 0 else None,
                    "direction": "buy" if position == 1 else "sell",
                    "price": close_v[i],
                }
            )

    strat_returns = np.array(daily_returns) if daily_returns else np.array([0.0])

    total_ret = np.prod(1 + strat_returns) - 1
    n_days = len(strat_returns)
    ann_return = (1 + total_ret) ** (252 / max(n_days, 1)) - 1
    sharpe = (
        np.mean(strat_returns) / (np.std(strat_returns) + 1e-10) * np.sqrt(252)
        if np.std(strat_returns) > 1e-10
        else 0.0
    )

    # 胜率 (日频)
    win_rate = (strat_returns > 0).sum() / max(n_days, 1)

    # 最大回撤
    cum = np.cumprod(1 + strat_returns)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = dd.min() if len(dd) > 0 else 0.0

    # 实际交易次数
    buy_signals = (sig_v[1:] > upper_thresh).sum()
    sell_signals = (sig_v[1:] < lower_thresh).sum()

    return {
        "variant": signal_col,
        "upper": upper_thresh,
        "lower": lower_thresh,
        "ann_return": ann_return,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "trade_count": min(buy_signals, sell_signals),
        "total_trades": buy_signals + sell_signals,
        "max_drawdown": max_dd,
        "n_days": n_days,
    }


# =========================================================================
# 4. 运行与报告
# =========================================================================

THRESHOLDS = [(0.5, -0.5), (0.7, -0.7), (1.0, -1.0)]


def print_results_table(results: list[dict]):
    """打印结果表格."""
    print(f"\n{'=' * 120}")
    print(
        f"{'变体':<22} {'阈值':<10} {'年化收益':<12} {'夏普':<10} "
        f"{'胜率':<10} {'交易次数':<10} {'最大回撤':<12} {'天数':<8}"
    )
    print(f"{'-' * 120}")

    for r in results:
        if np.isnan(r.get("ann_return", np.nan)):
            continue
        print(
            f"{r['variant']:<22} "
            f"({r['upper']:>+.1f},{r['lower']:>+.1f}) "
            f"{r['ann_return'] * 100:+>7.2f}%  "
            f"{r['sharpe']:+>8.4f}  "
            f"{r['win_rate'] * 100:>7.2f}%  "
            f"{r['trade_count']:>6d}   "
            f"{r['max_drawdown'] * 100:>7.2f}%  "
            f"{r['n_days']:>6d}"
        )

    print(f"{'=' * 120}")


def main():
    parser = argparse.ArgumentParser(
        description="验证 RSRS 6 种变体在沪深300上的择时效果"
    )
    parser.add_argument(
        "--window", type=int, default=18, help="RSRS 回看窗口 (默认 18)"
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 60)
    print("RSRS 6 种变体择时验证 (沪深300)")
    print(f"窗口: {args.window}日 | 数据: 2018-01-01 ~ 2026-06-01")
    print("=" * 60)

    print("\n[1/3] 加载沪深300数据 ...")
    ohlcv = load_index_ohlcv()
    if ohlcv.empty:
        print("ERROR: 无法加载沪深300数据")
        sys.exit(1)
    print(
        f"  → {len(ohlcv)} 个交易日 ({ohlcv['date'].iloc[0].date()} ~ {ohlcv['date'].iloc[-1].date()})"
    )

    print("\n[2/3] 计算 6 种 RSRS 变体 ...")
    df = compute_rsrs_variants(ohlcv, window=args.window)
    variants = [
        "RSRS_raw",
        "RSRS_zscore",
        "RSRS_corrected",
        "RSRS_right_skew",
        "RSRS_passive",
        "RSRS_wls",
    ]
    for v in variants:
        valid_count = df[v].notna().sum()
        print(
            f"  {v:<22} → {valid_count:>5d} 个有效信号 ({valid_count / len(df) * 100:.0f}% 覆盖率)"
        )

    print("\n[3/3] 回测择时效果 ...")
    all_results = []
    for up, low in THRESHOLDS:
        for v in variants:
            r = backtest_signal(df, v, upper_thresh=up, lower_thresh=low)
            all_results.append(r)

    print_results_table(all_results)

    # 各变体最佳表现汇总
    print("\n\n各变体最佳表现:")
    print("-" * 80)
    print(
        f"{'变体':<22} {'最优阈值':<12} {'年化收益':<12} {'夏普':<10} {'胜率':<10} {'交易次数':<10}"
    )
    print("-" * 80)
    for v in variants:
        best = max(
            [r for r in all_results if r["variant"] == v],
            key=lambda x: x["sharpe"] if not np.isnan(x["sharpe"]) else -999,
        )
        print(
            f"{v:<22} "
            f"({best['upper']:>+.1f},{best['lower']:>+.1f})   "
            f"{best['ann_return'] * 100:+>7.2f}%  "
            f"{best['sharpe']:+>8.4f}  "
            f"{best['win_rate'] * 100:>7.2f}%  "
            f"{best['trade_count']:>6d}"
        )
    print("-" * 80)

    print(f"\n耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
