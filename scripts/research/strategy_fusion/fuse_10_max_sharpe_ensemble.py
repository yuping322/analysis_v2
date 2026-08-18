#!/usr/bin/env python3
"""最大Sharpe集成 — 求解使组合Sharpe最大的因子权重。

对比等权 / max-sharpe / risk-parity 三种加权方案。
每 60 天训练窗口: Ledoit-Wolf shrunk cov + 凸优化。

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_10_max_sharpe_ensemble.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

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

FACTOR_NAMES = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_close_rank_std",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_reversal_5d",
    "prod_low_turnover_20d",
]
START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN = 60
MIN_DATA = 40


def compute_factor_ls_returns() -> pd.DataFrame:
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    panels = {k: v for k, v in ohlcv.items()}
    factor_panels = compute_production_factors(panels, FACTOR_NAMES)
    returns_panel = cache.daily_returns(START, END)
    common_dates = sorted(
        set.intersection(
            *(set(f.index) for f in factor_panels.values()),
            set(returns_panel.index),
        )
    )
    returns_panel = returns_panel.loc[common_dates]
    ls_dict: dict[str, pd.Series] = {}
    for name in FACTOR_NAMES:
        f = factor_panels[name]
        ls = FactorEval.long_short(f, returns_panel, n_groups=10)
        ls_dict[name] = ls
    return pd.DataFrame(ls_dict)


def max_sharpe_weight(cov: np.ndarray, mu: np.ndarray) -> np.ndarray:
    n = len(mu)

    def neg_sharpe(w: np.ndarray) -> float:
        port_ret = w @ mu
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-12:
            return 0.0
        return -port_ret / port_vol

    cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n
    x0 = np.ones(n) / n
    res = minimize(
        neg_sharpe,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        x0 = np.ones(n) / n
        res = minimize(
            neg_sharpe,
            x0,
            method="trust-constr",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 1000},
        )
    return res.x if res.success else np.ones(n) / n


def risk_parity_weight(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]

    def risk_contrib(w: np.ndarray) -> np.ndarray:
        port_vol = np.sqrt(w @ cov @ w)
        return w * (cov @ w) / port_vol

    def objective(w: np.ndarray) -> float:
        rc = risk_contrib(w)
        target = rc.sum() / n
        return np.sum((rc - target) ** 2)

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
        x0 = np.ones(n) / n
        res = minimize(
            objective,
            x0,
            method="trust-constr",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 1000},
        )
    return res.x if res.success else np.ones(n) / n


def compute_rolling_weights(
    ls_rets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = ls_rets.index
    n_dates, n_factors = len(dates), ls_rets.shape[1]
    ew = np.full((n_dates, n_factors), 1.0 / n_factors)
    ms = np.full((n_dates, n_factors), np.nan)
    rp = np.full((n_dates, n_factors), np.nan)

    lw = LedoitWolf()
    for i in range(TRAIN_WIN, n_dates):
        train = ls_rets.iloc[i - TRAIN_WIN : i].dropna()
        if len(train) < MIN_DATA:
            continue
        mu = train.mean().values
        lw.fit(train.values)
        cov = lw.covariance_
        ms[i] = max_sharpe_weight(cov, mu)
        rp[i] = risk_parity_weight(cov)

    ms_df = pd.DataFrame(ms, index=dates, columns=ls_rets.columns)
    rp_df = pd.DataFrame(rp, index=dates, columns=ls_rets.columns)
    ew_df = pd.DataFrame(ew, index=dates, columns=ls_rets.columns)
    return ew_df, ms_df, rp_df


def portfolio_returns(weights: pd.DataFrame, ls_rets: pd.DataFrame) -> pd.Series:
    aligned = ls_rets.loc[weights.index]
    return pd.Series(
        (weights.values * aligned.values).sum(axis=1),
        index=weights.index,
        name="port_ret",
    )


def metrics(series: pd.Series) -> dict[str, str | float]:
    s = series.dropna()
    if len(s) < 5:
        return {"ann_ret": "N/A", "ann_vol": "N/A", "sharpe": 0.0, "mdd": "N/A"}
    ann_ret = float(s.mean() * 252)
    ann_vol = float(s.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    cum = (1 + s).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    mdd = float(dd.min())
    return {
        "ann_ret": f"{ann_ret * 100:.2f}%",
        "ann_vol": f"{ann_vol * 100:.2f}%",
        "sharpe": round(sharpe, 3),
        "mdd": f"{mdd * 100:.2f}%",
    }


def main() -> None:
    header("最大Sharpe集成 — 因子权重凸优化")

    # 1. 计算因子多空收益
    kv("因子", f"{len(FACTOR_NAMES)} 个: {', '.join(FACTOR_NAMES)}")
    kv("区间", f"{START} → {END}")
    kv("训练窗口", f"{TRAIN_WIN}d, Ledoit-Wolf shrunk cov")
    kv("约束", "w ≥ 0, Σw = 1（禁止做空）")

    ls_rets = compute_factor_ls_returns()
    kv("多空收益天数", str(len(ls_rets)))

    subheader("单因子绩效（全区间）")
    single = []
    for col in ls_rets.columns:
        m = metrics(ls_rets[col])
        single.append(
            {
                "因子": col,
                "ann_ret": m["ann_ret"],
                "ann_vol": m["ann_vol"],
                "sharpe": str(m["sharpe"]),
                "mdd": m["mdd"],
            }
        )
    print_table(pd.DataFrame(single))

    # 2. 滚动权重
    ew_w, ms_w, rp_w = compute_rolling_weights(ls_rets)
    out_start = ls_rets.index[TRAIN_WIN]
    out_sample = ls_rets.loc[out_start:]

    ew_ret = portfolio_returns(ew_w.loc[out_start:], ls_rets)
    ms_ret = portfolio_returns(ms_w.loc[out_start:], ls_rets)
    rp_ret = portfolio_returns(rp_w.loc[out_start:], ls_rets)

    # 3. 对比表
    subheader("方案对比（样本外）")
    ms_m = metrics(ms_ret)
    ew_m = metrics(ew_ret)
    rp_m = metrics(rp_ret)
    comp = pd.DataFrame(
        {
            "指标": ["年化收益", "年化波动", "Sharpe", "最大回撤"],
            "等权": [
                ew_m["ann_ret"],
                ew_m["ann_vol"],
                str(ew_m["sharpe"]),
                ew_m["mdd"],
            ],
            "Max-Sharpe": [
                ms_m["ann_ret"],
                ms_m["ann_vol"],
                str(ms_m["sharpe"]),
                ms_m["mdd"],
            ],
            "Risk-Parity": [
                rp_m["ann_ret"],
                rp_m["ann_vol"],
                str(rp_m["sharpe"]),
                rp_m["mdd"],
            ],
        }
    )
    print_table(comp)

    # 4. Max-Sharpe 权重稳定性
    subheader("Max-Sharpe 权重稳定性分析")
    ms_weights = ms_w.loc[out_start:]
    wt_mean = ms_weights.mean()
    wt_std = ms_weights.std()
    wt_chg = ms_weights.diff().abs().mean()

    stab = pd.DataFrame(
        {
            "因子": ms_weights.columns,
            "平均权重": wt_mean.values,
            "权重Std": wt_std.values,
            "日均变化": wt_chg.values,
        }
    )
    stab["平均权重"] = stab["平均权重"].apply(lambda x: f"{x * 100:.1f}%")
    stab["权重Std"] = stab["权重Std"].apply(lambda x: f"{x:.3f}")
    stab["日均变化"] = stab["日均变化"].apply(lambda x: f"{x:.3f}")
    print_table(stab)

    max_chg = ms_weights.diff().abs().max().max()
    avg_chg = ms_weights.diff().abs().mean().mean()
    summary(
        {
            "平均日均权重变化": f"{avg_chg:.3f}",
            "单日最大权重变化": f"{max_chg:.3f}",
            "权重集中度 (HHI)": f"{(ms_weights**2).sum(axis=1).mean():.3f}",
        }
    )

    # 5. 最优权重判定
    subheader("是否 Max-Sharpe 就是最优叠加?")
    ms_better = ms_m["sharpe"]
    ew_better = ew_m["sharpe"]
    rp_better = rp_m["sharpe"]

    if ms_better > ew_better and ms_better > rp_better:
        verdict = "是 — Max-Sharpe 在样本外同时优于等权和 Risk-Parity"
    elif ms_better > ew_better:
        verdict = "部分 —— Max-Sharpe > 等权，但 Risk-Parity 更优"
    elif ms_better > rp_better:
        verdict = "部分 —— Max-Sharpe > Risk-Parity，但等权更优"
    else:
        verdict = "否 —— 等权或 Risk-Parity 在样本外表现更好"

    kv("结果", verdict)
    kv(
        "注意",
        "60d 窗口+Ledoit-Wolf 对非平稳收益序列可能过拟合; "
        "SHARPE 优化自身就是最大化样本内 Sharpe, 样本外不一定持续",
    )

    done()


if __name__ == "__main__":
    main()
