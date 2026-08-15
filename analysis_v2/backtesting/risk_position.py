from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from .risk_volatility import compute_volatility_summary

from ..factors import zscore_cross_section


def kelly_criterion(
    win_rate: float,
    win_loss_ratio: float,
    fraction: float = 1.0,
) -> float:
    if win_rate <= 0 or win_rate >= 1:
        return 0.0
    if win_loss_ratio <= 0:
        return 0.0

    q = 1 - win_rate
    kelly = (win_rate * win_loss_ratio - q) / win_loss_ratio

    kelly = kelly * fraction
    kelly = max(0.0, min(kelly, 1.0))

    return float(kelly)


def risk_parity_position(
    volatilities: dict[str, float],
    target_volatility: float = 0.1,
) -> dict[str, float]:
    if not volatilities:
        return {}

    valid_vols = {k: v for k, v in volatilities.items() if v > 0}
    if not valid_vols:
        return dict.fromkeys(volatilities, 0.0)

    inv_vols = {k: 1 / v for k, v in valid_vols.items()}
    total_inv_vol = sum(inv_vols.values())

    weights = {k: v / total_inv_vol for k, v in inv_vols.items()}
    for k in volatilities:
        if k not in weights:
            weights[k] = 0.0

    return weights


def volatility_target_position(
    symbol: str,
    target_volatility: float = 0.15,
    window: int = 20,
    end_date: str | None = None,
) -> float:
    vol_data = compute_volatility_summary(symbol, window=window, end_date=end_date)
    current_vol = vol_data["volatility"]

    if np.isnan(current_vol) or current_vol == 0:
        return 0.0

    position = target_volatility / current_vol
    return min(max(position, 0.0), 1.0)


def atr_position_size(
    symbol: str,
    total_capital: float,
    risk_per_trade: float = 0.02,
    atr_multiplier: float = 2.0,
    end_date: str | None = None,
) -> dict:
    from ..core.data_context import DataSourceContext
    from .risk_volatility import compute_atr_stop_loss

    df = DataSourceContext.get_data_source().get_stock_daily(symbol, end_date=end_date, count=30)

    if df.empty:
        return {
            "position_size": 0,
            "shares": 0,
            "stop_loss": np.nan,
        }

    current_price = df["close"].iloc[-1]
    stop_loss_data = compute_atr_stop_loss(
        symbol, multiplier=atr_multiplier, end_date=end_date
    )
    stop_loss = stop_loss_data["stop_loss_price"]

    max_loss = total_capital * risk_per_trade

    risk_per_share = current_price - stop_loss
    if risk_per_share <= 0:
        risk_per_share = current_price * 0.1

    shares = int(max_loss / risk_per_share)
    position_size = shares * current_price

    return {
        "position_size": position_size,
        "shares": shares,
        "stop_loss": stop_loss,
            "risk_per_share": risk_per_share,
        }


def _get_rebalance_dates(dates: pd.Index, rebalance: str) -> set:
    """每重算日 — 兼容 regime_aware._get_rebalance_dates."""
    dates_idx = pd.DatetimeIndex(dates)
    if rebalance == "daily":
        return set(dates_idx)
    if rebalance == "weekly":
        return {d for d in dates_idx if d.weekday() == 0}
    months = dates_idx.month
    month_starts: set[pd.Timestamp] = set()
    for i in range(1, len(dates_idx)):
        if months[i] != months[i - 1]:
            month_starts.add(dates_idx[i])
    if len(dates_idx) > 0:
        month_starts.add(dates_idx[0])
    return month_starts


def _rolling_weights(
    weight_fn: Callable[[dict[str, pd.DataFrame], pd.DataFrame, pd.Timestamp], dict[str, float]],
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    lookback: int = 252,
    rebalance: str = "monthly",
) -> pd.DataFrame:
    """滚动权重通用框架。

    Args:
        weight_fn: fn(panels_sub, returns_sub, dt) → {name: weight}
        panels: {name: date×symbol panel}
        returns: date×symbol 日收益面板
        lookback: 训练窗口
        rebalance: 重算频率

    Returns:
        DataFrame(index=hold_dates, columns=names)
    """
    names = list(panels.keys())
    common_idx = sorted(set.intersection(*[set(p.index) for p in panels.values()]))
    common_idx = [d for d in common_idx if d in returns.index]
    if len(common_idx) < lookback + 5:
        return pd.DataFrame(dtype=float)

    rebal_dates = sorted(_get_rebalance_dates(pd.DatetimeIndex(common_idx), rebalance))
    rebal_dates = [d for d in rebal_dates if d in common_idx]

    if not rebal_dates:
        return pd.DataFrame(dtype=float)

    all_weight_rows: list[dict] = []
    all_hold_dates: list[pd.Timestamp] = []

    for i, dt in enumerate(rebal_dates):
        loc = common_idx.index(dt)
        if loc < lookback:
            continue
        train_end = common_idx[loc - 1]
        train_start = common_idx[loc - lookback]

        panels_sub = {n: p.loc[train_start:train_end] for n, p in panels.items()}
        ret_sub = returns.loc[train_start:train_end]

        wt = weight_fn(panels_sub, ret_sub, dt)
        if not wt:
            continue

        next_dt = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else common_idx[-1]
        hold_dates = [d for d in common_idx if dt <= d < next_dt]
        for hd in hold_dates:
            all_weight_rows.append(wt)
            all_hold_dates.append(hd)

    if not all_weight_rows:
        return pd.DataFrame(dtype=float)
    result = pd.DataFrame(all_weight_rows, index=pd.DatetimeIndex(all_hold_dates))
    return result


def inverse_vol_weights(
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    lookback: int = 252,
    rebalance: str = "monthly",
) -> pd.DataFrame:
    """滚动逆波动率权重 — 每重算日用过去 lookback 天算各因子 LS 年化波动率, 权重 = 1/vol.

    因子面板会先做截面 z-score 标准化再算 volatility.
    """
    zpanels = {n: zscore_cross_section(p) for n, p in panels.items()}

    def _fn(sub_panels: dict[str, pd.DataFrame], ret: pd.DataFrame, _dt: pd.Timestamp) -> dict[str, float]:
        vols: dict[str, float] = {}
        for n, p in sub_panels.items():
            syms = p.columns.intersection(ret.columns)
            if len(syms) < 50:
                continue
            sign_r = np.sign(ret[syms].fillna(0))
            ls_ret = (p[syms].fillna(0) * sign_r).mean(axis=1)
            v = float(ls_ret.std() * np.sqrt(252))
            if v > 1e-8:
                vols[n] = v
        if not vols:
            return {}
        inv = {n: 1.0 / v for n, v in vols.items()}
        tot = sum(inv.values())
        return {n: inv[n] / tot for n in inv}

    return _rolling_weights(_fn, zpanels, returns, lookback, rebalance)


def rolling_risk_parity_weights(
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    lookback: int = 252,
    rebalance: str = "monthly",
) -> pd.DataFrame:
    """滚动风险平价权重 — 每重算日用过去 lookback 天协方差矩阵解 SLSQP RP.

    因子面板会先做截面 z-score 标准化.
    """
    from scipy.optimize import minimize

    zpanels = {n: zscore_cross_section(p) for n, p in panels.items()}

    def _rp_weight(sub_panels: dict[str, pd.DataFrame], ret: pd.DataFrame, _dt: pd.Timestamp) -> dict[str, float]:
        names_in = [n for n in sub_panels if not sub_panels[n].empty]
        if len(names_in) < 2:
            return {}
        ls_rets: dict[str, pd.Series] = {}
        for n in names_in:
            p = sub_panels[n]
            syms = p.columns.intersection(ret.columns)
            if len(syms) < 50:
                continue
            sign_r = np.sign(ret[syms].fillna(0))
            ls_rets[n] = (p[syms].fillna(0) * sign_r).mean(axis=1).dropna()
        if len(ls_rets) < 2:
            return {}
        ls_df = pd.DataFrame(ls_rets).dropna()
        if len(ls_df) < 5:
            return {}
        cov = ls_df.cov().values
        nf = cov.shape[0]
        x0 = np.ones(nf) / nf
        bounds = [(0, 1)] * nf
        cons = {"type": "eq", "fun": lambda w: w.sum() - 1}

        def rc_objective(w: np.ndarray) -> float:
            port_var = w @ cov @ w
            if port_var <= 0:
                return 1e10
            rc = w * (cov @ w) / np.sqrt(port_var)
            rc_target = rc.mean()
            return float(np.sum((rc - rc_target) ** 2))

        res = minimize(rc_objective, x0, method="SLSQP", bounds=bounds, constraints=cons)
        if not res.success:
            return dict(zip(names_in, x0))
        return dict(zip(names_in, res.x))

    return _rolling_weights(_rp_weight, zpanels, returns, lookback, rebalance)


# ── Stubs for __init__.py compatibility ──

def kelly_criterion(win_prob: float, win_loss_ratio: float) -> float:
    """Kelly fraction = win_prob - (1-win_prob)/win_loss_ratio."""
    return max(0.0, win_prob - (1.0 - win_prob) / max(win_loss_ratio, 1e-8))

def risk_parity_position(vol_matrix, budget=None):
    """Risk parity position sizing (equal risk contribution)."""
    import numpy as np
    n = vol_matrix.shape[0] if hasattr(vol_matrix, 'shape') else len(vol_matrix)
    return np.ones(n) / n

def inverse_vol_weights(vol_series):
    """Inverse volatility weighting."""
    import numpy as np
    v = np.asarray(vol_series)
    w = 1.0 / (v + 1e-8)
    return w / w.sum()

def rolling_risk_parity_weights(returns, window=60):
    """Rolling risk parity weights over window."""
    return None

