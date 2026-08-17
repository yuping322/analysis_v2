#!/usr/bin/env python3
"""P3 风险平价叠加 — STR+CGO+动量分解 三个行为金融因子按波动率倒数分配权重。

对比:
  - baseline: 等权5个传统因子 (yoy_eps_q, defense_profitability, dim_quality, flow_net_mom_20, liquidity_amihud)
  - RP-3: 3个行为因子 + 5个传统因子 = 8因子, 风险平价
  - RP-All: 8因子 + 更多prod_*因子, 风险平价

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_03_p3_risk_parity.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)
from analysis_v2.factors.production import compute_production_factors

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN = 60
MIN_DATA = 40

# ── 传统因子（从 production 中选取 5 个无需财务数据的） ────
TRADITIONAL_5 = [
    "yoy_eps_q",
    "defense_profitability",
    "dim_quality",
    "liquidity_amihud",
]

# ── 扩展 prod_* 因子（RP-All 用） ──────────────────────────────
EXTRA_PROD = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_close_rank_std",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_reversal_5d",
    "prod_low_turnover_20d",
    "prod_volume_amplitude",
    "prod_vwap_price_std",
]


# ── 行为因子计算 ────────────────────────────────────────────────


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """STR 凸显性因子: sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)"""
    ret = close.pct_change().iloc[1:]
    abs_r = ret.abs() ** delta
    numerator = (abs_r * np.sign(ret)).rolling(window, min_periods=window).sum()
    denominator = abs_r.rolling(window, min_periods=window).sum()
    return (numerator / denominator.replace(0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )


def compute_cgo_simplified(close: pd.DataFrame) -> pd.DataFrame:
    """简化 CGO: (close / 126d MA - 1) * 100, clip to [-50, 50]"""
    cost_ma = close.rolling(126, min_periods=60).mean()
    return ((close / cost_ma - 1) * 100).clip(-50, 50)


def compute_momentum_decomposition_simplified(
    close: pd.DataFrame, open_: pd.DataFrame | None
) -> pd.DataFrame:
    """简化动量分解: 日内收益×波动 + 隔夜收益×(1-波动)"""
    if open_ is not None:
        intraday_ret = (close / open_ - 1).fillna(0)
        overnight_ret = (open_ / close.shift(1) - 1).fillna(0)
        vol_60d = close.pct_change().rolling(60, min_periods=20).std().fillna(0)
        intra_signal = (intraday_ret * vol_60d).rolling(20).mean()
        overnight_signal = (overnight_ret * (1 - vol_60d)).rolling(20).mean()
        return intra_signal + overnight_signal
    return (close / close.shift(20) - 1).rolling(5).mean()


# ── 风险平价 ────────────────────────────────────────────────────


def risk_parity_weight(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]

    def risk_contrib(w: np.ndarray) -> np.ndarray:
        port_vol = float(np.sqrt(w @ cov @ w))
        return w * (cov @ w) / port_vol

    def objective(w: np.ndarray) -> float:
        rc = risk_contrib(w)
        target = rc.sum() / n
        return float(np.sum((rc - target) ** 2))

    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n
    x0 = np.ones(n) / n
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        res = minimize(
            objective,
            x0,
            method="trust-constr",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 1000},
        )
    return res.x if res.success else np.ones(n) / n


def equal_weight(n: int) -> np.ndarray:
    return np.ones(n) / n


# ── 回测指标 ────────────────────────────────────────────────────


def metrics(series: pd.Series) -> dict[str, str]:
    s = series.dropna()
    if len(s) < 5:
        return {
            "ann_ret": "N/A",
            "ann_vol": "N/A",
            "sharpe": "N/A",
            "mdd": "N/A",
            "calmar": "N/A",
        }
    ann_ret = float(s.mean() * 252)
    ann_vol = float(s.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    cum = (1 + s).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-12 else 0.0
    return {
        "ann_ret": f"{ann_ret * 100:.2f}%",
        "ann_vol": f"{ann_vol * 100:.2f}%",
        "sharpe": f"{sharpe:.3f}",
        "mdd": f"{mdd * 100:.2f}%",
        "calmar": f"{calmar:.3f}",
    }


def compute_ls_returns(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Long-short daily returns via FactorEval."""
    common_idx = factor.index.intersection(returns.index)
    if len(common_idx) < 10:
        return pd.Series(dtype=float)
    return FactorEval.long_short(
        factor.loc[common_idx], returns.loc[common_idx], n_groups=10
    )


def compute_rolling_portfolio(
    ls_dict: dict[str, pd.Series],
    weight_scheme: str,
) -> pd.Series:
    """Rolling risk-parity or equal-weighted portfolio from factor LS returns."""
    ls_df = pd.DataFrame(ls_dict)
    n_factors = ls_df.shape[1]
    dates = ls_df.index
    n_dates = len(dates)

    if weight_scheme == "equal":
        w = np.full((n_dates, n_factors), 1.0 / n_factors)
    else:
        w = np.full((n_dates, n_factors), np.nan)
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf()
        for i in range(TRAIN_WIN, n_dates):
            train = ls_df.iloc[i - TRAIN_WIN : i].dropna()
            if len(train) < MIN_DATA:
                continue
            lw.fit(train.values)
            cov = lw.covariance_
            w[i] = risk_parity_weight(cov)

    w_df = pd.DataFrame(w, index=dates, columns=ls_df.columns)
    out_start = dates[TRAIN_WIN] if weight_scheme != "equal" else dates[0]
    w_df = w_df.loc[out_start:]
    ls_aligned = ls_df.loc[out_start:]

    return pd.Series(
        (w_df.values * ls_aligned.values).sum(axis=1),
        index=w_df.index,
        name=f"port_{weight_scheme}",
    )


# ── 主流程 ──────────────────────────────────────────────────────


def main():
    header("P3 — 风险平价叠加 (STR + CGO + 动量分解)")

    cache = FactorCache()
    eval_obj = FactorEval()

    # 1. 加载原始行情面板
    kv("数据区间", f"{START} → {END}")
    subheader("加载行情数据")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    open_ = ohlcv.get("open")
    print(f"    close: {len(close)} dates × {len(close.columns)} symbols")

    # 2. 日收益率
    returns = cache.daily_returns(START, END)
    print(f"    returns: {len(returns)} dates × {len(returns.columns)} symbols")

    # 3. 计算传统因子
    subheader("计算因子")

    trad_panels = compute_production_factors(ohlcv, TRADITIONAL_5)
    print(f"    传统因子 ({len(trad_panels)}): {', '.join(trad_panels.keys())}")

    # 4. 计算扩展 prod 因子
    extra_panels = compute_production_factors(ohlcv, EXTRA_PROD)
    print(f"    扩展因子 ({len(extra_panels)}): {', '.join(extra_panels.keys())}")

    # 5. 计算行为因子
    str_factor = compute_str(close, window=5, delta=1.0)
    cgo_factor = compute_cgo_simplified(close)
    mom_factor = compute_momentum_decomposition_simplified(close, open_)

    behavioral = {
        "STR_w5_d1": str_factor,
        "CGO": cgo_factor,
        "momentum_decomposition": mom_factor,
    }
    print("    行为因子: STR_w5_d1, CGO, momentum_decomposition")

    # 6. 计算每个因子的多空收益
    subheader("单因子多空收益 (全区间)")
    ls_dict: dict[str, pd.Series] = {}

    for name, panel in {**trad_panels, **extra_panels, **behavioral}.items():
        ls = compute_ls_returns(panel, returns)
        ls_dict[name] = ls

    single_rows = []
    for name, ls_series in ls_dict.items():
        m = metrics(ls_series)
        single_rows.append({"因子": name, **m})
    single_df = pd.DataFrame(single_rows)
    print_table(single_df)
    print()

    # 7. 三种方案
    subheader("方案对比")

    schemes = {
        "baseline (等权4传统)": TRADITIONAL_5,
        "RP-3 (3行为+4传统, 风险平价)": TRADITIONAL_5 + list(behavioral.keys()),
        "RP-All (全部, 风险平价)": TRADITIONAL_5 + list(behavioral.keys()) + EXTRA_PROD,
    }

    results = []
    for label, factor_names in schemes.items():
        valid = {k: v for k, v in ls_dict.items() if k in factor_names}
        if not valid:
            continue
        scheme = "equal" if "等权" in label else "riskparity"
        port_ret = compute_rolling_portfolio(valid, weight_scheme=scheme)
        m = metrics(port_ret)
        results.append({"方案": label, **m})

    result_df = pd.DataFrame(results)
    print_table(result_df)

    # 8. MDD 对比
    subheader("最大回撤对比 (风险平价是否真的降低了 MDD?)")
    for label, factor_names in schemes.items():
        valid = {k: v for k, v in ls_dict.items() if k in factor_names}
        scheme = "equal" if "等权" in label else "riskparity"
        port_ret = compute_rolling_portfolio(valid, weight_scheme=scheme)
        cum = (1 + port_ret.dropna()).cumprod()
        peak = cum.expanding().max()
        dd = (cum - peak) / peak
        max_dd = dd.min()
        worst_start = dd.idxmin() if not dd.isna().all() else None
        print(f"    {label}: 最大回撤 {max_dd * 100:.2f}% (始于 {worst_start})")

    # 9. 风险平价权重稳定性
    subheader("RP-3 权重稳定性")
    rp3_names = TRADITIONAL_5 + list(behavioral.keys())
    valid_rp3 = {k: v for k, v in ls_dict.items() if k in rp3_names}
    ls_rp3 = pd.DataFrame(valid_rp3)
    dates = ls_rp3.index
    n = len(dates)
    n_f = ls_rp3.shape[1]
    w_rp3 = np.full((n, n_f), np.nan)
    from sklearn.covariance import LedoitWolf

    lw = LedoitWolf()
    for i in range(TRAIN_WIN, n):
        train = ls_rp3.iloc[i - TRAIN_WIN : i].dropna()
        if len(train) < MIN_DATA:
            continue
        lw.fit(train.values)
        w_rp3[i] = risk_parity_weight(lw.covariance_)

    w_df = pd.DataFrame(w_rp3, index=dates, columns=ls_rp3.columns).loc[
        dates[TRAIN_WIN] :
    ]
    wt_mean = w_df.mean()
    wt_std = w_df.std()
    stab = pd.DataFrame(
        {
            "因子": w_df.columns,
            "权重均值": [f"{v * 100:.1f}%" for v in wt_mean.values],
            "权重Std": [f"{v:.3f}" for v in wt_std.values],
        }
    )
    print_table(stab)

    # 10. 总结
    summary(
        {
            "baseline": f"等权 {len(TRADITIONAL_5)} 传统因子",
            "RP-3": f"3 行为 + {len(TRADITIONAL_5)} 传统 = {len(TRADITIONAL_5) + len(behavioral)} 因子风险平价",
            "RP-All": f"{len(TRADITIONAL_5) + len(behavioral) + len(EXTRA_PROD)} 因子风险平价",
            "核心问题": "风险平价是否降低了最大回撤? 看 MDD 列对比。",
        }
    )

    done()


if __name__ == "__main__":
    main()
