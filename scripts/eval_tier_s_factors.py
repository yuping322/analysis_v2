#!/usr/bin/env python3
"""
Tier S/A 因子评估脚本 — 使用 FactorCache + FactorEval

实现并评估以下因子：

Tier S (微观结构/价量):
  1. 动量分解 (球队硬币): 日内/隔夜分解 + 波动率条件
  2. CPV-like: 日线价量相关性 (高频近似)
  3. Alpha191 扩展子集

Tier A:
  4. CGO (Capital Gain Overhang): 参考价格偏离
  5. GP/A proxy: 市净率倒数的质量代理 (无财报数据时的近似)

用法:
  uv run python3 scripts/eval_tier_s_factors.py
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("eval_tier_s")

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

eval = FactorEval()


# ── 数据加载 ───────────────────────────────────────────


def _forward_returns(close: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Compute forward returns from close prices.

    Returns T+horizon return: shift(-horizon) / shift(0) - 1
    This means date t has the return from t to t+horizon.
    """
    fut = close.shift(-horizon)
    ret = fut / close - 1
    # Drop last horizon days since no forward return available
    return ret.iloc[:-horizon]


def load_data(start: str, end: str) -> dict:
    """Load OHLCV data from FactorCache."""
    logger.info(f"Loading market data: {start} → {end}")
    cache = FactorCache()

    # Load OHLCV panel
    market = cache.load_market_panel(start, end)
    close = market["close"]
    open_ = market["open"]
    high = market["high"]
    low = market["low"]
    volume = market["volume"]
    amount = market["amount"]

    n_dates = len(close)
    n_stocks = close.shape[1]
    logger.info(f"Loaded {n_dates} dates × {n_stocks} stocks")
    logger.info(f"Date range: {close.index[0]} → {close.index[-1]}")

    # Forward returns (T+1)
    fwd_ret = _forward_returns(close, horizon=1)
    logger.info(f"Forward returns shape: {fwd_ret.shape}")

    return {
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "fwd_ret": fwd_ret,
    }


# ── Tier S: 动量分解 (球队硬币) ───────────────────────


def compute_momentum_decomp(data: dict, window: int = 20) -> dict[str, pd.DataFrame]:
    """Compute momentum decomposition factors.

    Based on 方正研报 球队硬币因子:
    - 20日收益分解为日内 (close/open) 和隔夜 (open/prev_close)
    - 日内成分在波动率高的环境下表现出动量 (不是反转)
    - 可知性条件: 用 volatility z-score 切换状态

    Returns dict of factor_name → DataFrame(date×symbol)
    """
    close = data["close"]
    open_ = data["open"]
    volume = data["volume"]

    # 1. 日内收益 (intraday return)
    intraday_ret = close / open_ - 1

    # 2. 隔夜收益 (open / prev_close)
    prev_close = close.shift(1)
    overnight_ret = open_ / prev_close - 1

    # 3. 20日滚动聚合
    intraday_20d = intraday_ret.rolling(window, min_periods=window // 2).sum()
    overnight_20d = overnight_ret.rolling(window, min_periods=window // 2).sum()
    close_ret = close.pct_change()
    total_20d = close_ret.rolling(window, min_periods=window // 2).sum()

    # 4. 波动率 (20日 rolling std of daily returns)
    vol_20d = close_ret.rolling(window, min_periods=window // 2).std()

    # 5. 换手率变化 (volume z-score)
    vol_z = (volume - volume.rolling(window).mean()) / volume.rolling(window).std()

    # 6. 可知性: 高波动 × 日内动量方向
    # 当 vol_20d > 中位数时, 日内动量更可靠
    vol_median = vol_20d.median(axis=1)  # cross-sectional median
    high_vol = vol_20d.ge(vol_median, axis=0)  # high volatility regime

    # Conditioned momentum: 在高波动时取日内部分, 低波动时取隔夜部分
    cond_mom = pd.DataFrame(
        np.where(high_vol, intraday_20d, overnight_20d),
        index=close.index,
        columns=close.columns,
    )

    # 7. 稳定性比率: 过去window天中, 日内收益为正的比例
    pos_intraday = (intraday_ret > 0).astype(float)
    stability_ratio = pos_intraday.rolling(window, min_periods=window // 2).mean()

    # 8. 球队硬币因子: 经过波动率调节的动量
    #   net_mom × mask(条件) 
    team_coin = pd.DataFrame(
        np.where(
            high_vol & (intraday_20d > 0),
            total_20d,  # 高波动 & 日内动量正 → 动量延续
            np.where(
                high_vol & (intraday_20d < 0),
                -total_20d,  # 高波动 & 日内动量负 → 反转
                total_20d * stability_ratio,  # 低波动 → 稳定性折扣
            ),
        ),
        index=close.index,
        columns=close.columns,
    )

    # Shift forward by 1 to avoid look-ahead: use T-1 factor for T's signal
    factors = {
        "momentum_decomp_intraday_20d": intraday_20d.shift(1),
        "momentum_decomp_overnight_20d": overnight_20d.shift(1),
        "momentum_decomp_total_20d": total_20d.shift(1),
        "momentum_decomp_cond_mom": cond_mom.shift(1),
        "momentum_decomp_stability": stability_ratio.shift(1),
        "momentum_decomp_team_coin": team_coin.shift(1),
    }
    return factors


# ── Tier S: CPV-like (日线价量相关性) ─────────────────


def compute_cpv_like(data: dict, window: int = 20) -> dict[str, pd.DataFrame]:
    """Compute CPV-like factor using daily data.

    CPV (高频价量相关性): 分足价格 × 成交量相关性
    Since we don't have minute data, we approximate with daily data:
    - Daily return × volume correlation over 20 days
    - Volume-adjusted return
    - Price-volume trend factor
    """
    close = data["close"]
    volume = data["volume"]
    amount = data["amount"]

    # Daily returns
    ret = close.pct_change()

    # Volume z-score
    vol_z = (volume - volume.rolling(window).mean()) / volume.rolling(window).std()

    # Amount z-score
    amt_z = (amount - amount.rolling(window).mean()) / amount.rolling(window).std()

    # 1. 价量相关性: 20日 rolling correlation of daily return × volume
    pv_corr = pd.DataFrame(
        {
            col: ret[col].rolling(window).corr(vol_z[col])
            for col in close.columns
        },
        index=close.index,
        columns=close.columns,
    )

    # 2. 量价趋势: cumulative product of (1 + ret * vol_z_sign)
    # When high volume agrees with price direction → stronger signal
    vol_z_sign = np.sign(vol_z)
    vol_adj_ret = ret * vol_z_sign
    vol_trend = vol_adj_ret.rolling(window, min_periods=window // 2).sum()

    # 3. 成交额冲击: amount-adjusted return
    amt_ret = ret * np.sign(amt_z)

    factors = {
        "cpv_pv_corr_20d": pv_corr.shift(1),
        "cpv_vol_adj_trend": vol_trend.shift(1),
        "cpv_amt_adj_ret": amt_ret.shift(1),
    }
    return factors


# ── Tier S: Alpha191 扩展子集 ────────────────────────


def compute_alpha191_subset(data: dict) -> dict[str, pd.DataFrame]:
    """Compute selected Alpha191 factors beyond Alpha101.

    These use only daily OHLCV data. Selected for diversity:
    - Short-term reversal (alpha191 style)
    - Volume × price interaction
    """
    close = data["close"]
    open_ = data["open"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]
    amount = data["amount"]

    # Factor A: (close - vwap) / vwap  → 日内均值回归信号
    vwap = amount / volume.replace(0, np.nan)
    vwap_displacement = (close - vwap) / vwap.replace(0, np.nan)

    # Factor B: (high - low) / close * volume  → 波动率×成交量交互
    hl_range = (high - low) / close.replace(0, np.nan)
    vol_attenuated = hl_range * np.log(volume + 1)

    # Factor C: close / rolling_max(high, 20) - 1  → 距最高点距离
    max_20d = high.rolling(20, min_periods=10).max()
    distance_from_high = close / max_20d - 1

    # Factor D: amount / rolling_mean(amount, 20) - 1  → 放量/缩量
    amount_ratio = amount / amount.rolling(20, min_periods=10).mean() - 1

    # Factor E: rank(close_lag_5 / close - 1) × rank(volume_z)  → 动量×量
    close_ret_5d = close.pct_change(5)
    vol_z = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    mom_vol_interact = close_ret_5d * vol_z

    # Factor F: rolling_corr(return, volume, 10)  → 短期价量一致性
    ret = close.pct_change()
    short_term_corr = pd.DataFrame(
        {
            col: ret[col].rolling(10).corr(
                volume[col].pct_change()
            )
            for col in close.columns
        },
        index=close.index,
        columns=close.columns,
    )

    factors = {
        "alpha191_vwap_disp": vwap_displacement.shift(1),
        "alpha191_vol_atten": vol_attenuated.shift(1),
        "alpha191_dist_high": distance_from_high.shift(1),
        "alpha191_amount_ratio": amount_ratio.shift(1),
        "alpha191_mom_vol": mom_vol_interact.shift(1),
        "alpha191_pv_corr_short": short_term_corr.shift(1),
    }
    return factors


# ── Tier A: CGO (Capital Gain Overhang) ─────────────


def compute_cgo(data: dict) -> dict[str, pd.DataFrame]:
    """Compute Capital Gain Overhang factor.

    CGO = (current_price - reference_price) / reference_price
    Where reference_price is approximated as VWAP over the holding period,
    or 52-week high (as used in academic studies).

    Lower CGO → less selling pressure → more likely to rise.
    """
    close = data["close"]
    high = data["high"]

    # 52-week high (252 trading days)
    year_high = high.rolling(252, min_periods=60).max()

    # CGO based on 52-week high
    cgo_52w = (close - year_high) / year_high.replace(0, np.nan)

    # 20-week (100 day) high
    q_high = high.rolling(100, min_periods=30).max()
    cgo_100d = (close - q_high) / q_high.replace(0, np.nan)

    factors = {
        "cgo_52w": -cgo_52w.shift(1),  # negate: higher → more upside
        "cgo_100d": -cgo_100d.shift(1),
    }
    return factors


# ── Tier A: GP/A proxy ──────────────────────────────


def compute_gpa_proxy(data: dict) -> dict[str, pd.DataFrame]:
    """Compute GP/A (Gross Profitability) proxy.

    Since we don't have quarterly financial data in the market panel,
    we use market-derived quality proxies:
    - PB inverse (high PB → lower quality)
    - Market-cap-winsorized versions
    """
    close = data["close"]

    # Simplified quality proxy: higher close vs moving avg = profitability proxy
    ma_200 = close.rolling(200, min_periods=60).mean()
    price_to_ma = close / ma_200

    # Growth proxy: 1-year price change momentum (not just raw mom, but
    # scaled by volatility to normalize)
    ret_1y = close.pct_change(252)
    vol_1y = close.pct_change().rolling(252).std()
    sharpe_ratio = ret_1y / vol_1y.replace(0, np.nan)

    factors = {
        "gpa_proxy_price_ma": price_to_ma.shift(1),
        "gpa_proxy_sharpe": sharpe_ratio.shift(1),
    }
    return factors


# ── 评估函数 ─────────────────────────────────────────


def evaluate_factors(
    factors_dict: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    name: str,
) -> dict:
    """Evaluate a group of factors using FactorEval.

    Returns dict with IC summary + group returns for each factor.
    """
    results = {}
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluating: {name}")
    logger.info(f"{'='*60}")

    # Align dates
    common_dates = returns.index
    returns_aligned = returns

    for factor_name, factor_panel in factors_dict.items():
        # Align: drop NaN-all rows and cols
        aligned_dates = common_dates.intersection(factor_panel.index)
        f = factor_panel.loc[aligned_dates]
        r = returns_aligned.loc[aligned_dates]

        # Cross-sectionally standardize to [0,1] for evaluation
        # (already shifted by 1 to avoid lookahead)
        f_std = f.rank(axis=1, pct=True)

        # IC evaluation
        ic_series = eval.ic(f_std, r, method="rank")
        ic_summary = eval.ic_summary(ic_series)

        # Quality
        quality = eval.quality(f_std)

        # Group returns (long-short)
        try:
            ls = eval.long_short(f_std, r)
            sig = eval.significance(ls)
        except Exception as e:
            ls = pd.Series(dtype=float)
            sig = {"t_stat": 0, "p_value": 1}

        results[factor_name] = {
            "ic_mean": ic_summary["mean_ic"],
            "ic_std": ic_summary["std_ic"],
            "ir": ic_summary["ir"],
            "t_stat": ic_summary["t_stat"],
            "p_value": ic_summary["p_value"],
            "pos_pct": ic_summary["pos_pct"],
            "n_days": ic_summary["n_days"],
            "coverage": quality.get("coverage", 0),
            "ls_t_stat": sig.get("t_stat", 0),
            "ls_p_value": sig.get("p_value", 1),
        }

        n_days = ic_summary["n_days"]
        mean_ic = ic_summary["mean_ic"]
        ir_val = ic_summary["ir"]
        logger.info(
            f"  {factor_name:40s}  IC={mean_ic:.4f}  IR={ir_val:.2f}  "
            f"pos={ic_summary['pos_pct']:.2%}  n={n_days}"
        )

    return results


# ── 主流程 ───────────────────────────────────────────


def main():
    logger.info("=" * 60)
    logger.info("Tier S/A 因子评估")
    logger.info("=" * 60)

    # Load data
    data = load_data("2025-01-01", "2026-07-01")
    fwd_ret = data["fwd_ret"]

    all_results = {}

    # ── Tier S1: 动量分解 ──
    mom_factors = compute_momentum_decomp(data)
    mom_results = evaluate_factors(mom_factors, fwd_ret, "Tier S: 动量分解")
    all_results.update(mom_results)

    # ── Tier S2: CPV-like ──
    cpv_factors = compute_cpv_like(data)
    cpv_results = evaluate_factors(cpv_factors, fwd_ret, "Tier S: CPV-like")
    all_results.update(cpv_results)

    # ── Tier S3: Alpha191 扩展 ──
    alpha_factors = compute_alpha191_subset(data)
    alpha_results = evaluate_factors(alpha_factors, fwd_ret, "Tier S: Alpha191扩展")
    all_results.update(alpha_results)

    # ── Tier A: CGO ──
    cgo_factors = compute_cgo(data)
    cgo_results = evaluate_factors(cgo_factors, fwd_ret, "Tier A: CGO")
    all_results.update(cgo_results)

    # ── Tier A: GP/A proxy ──
    gpa_factors = compute_gpa_proxy(data)
    gpa_results = evaluate_factors(gpa_factors, fwd_ret, "Tier A: GP/A proxy")
    all_results.update(gpa_results)

    # ── 汇总报告 ──
    logger.info("\n" + "=" * 60)
    logger.info("汇总报告")
    logger.info("=" * 60)
    report_lines = []
    report_lines.append(f"# Tier S/A 因子评估报告 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append(f"")
    report_lines.append(f"| # | 因子名称 | 类别 | IC均值 | IR | 正IC占比 | 天数 |")
    report_lines.append(f"|---|----------|------|-------|----|---------|------|")

    # Sort by IC mean descending
    sorted_results = sorted(
        all_results.items(), key=lambda x: abs(x[1].get("ic_mean", 0)), reverse=True
    )

    for i, (name, r) in enumerate(sorted_results):
        cat = "动量分解" if "momentum_decomp" in name else (
            "CPV" if "cpv" in name else (
                "Alpha191" if "alpha191" in name else (
                    "CGO" if "cgo" in name else "GP/A"
                )
            )
        )
        report_lines.append(
            f"| {i+1} | {name} | {cat} | {r.get('ic_mean', 0):.6f} | "
            f"{r.get('ir', 0):.2f} | {r.get('pos_pct', 0):.1%} | {r.get('n_days', 0)} |"
        )

    report = "\n".join(report_lines)
    print(report)

    # Save report
    output_dir = Path("data_cache/temp/mining/tier_s_eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"tier_s_eval_{ts}.md"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info(f"Report saved → {report_path}")

    # Save JSON results
    json_path = output_dir / f"tier_s_eval_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Results saved → {json_path}")


if __name__ == "__main__":
    main()
