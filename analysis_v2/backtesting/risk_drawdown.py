"""Drawdown computation and risk control layers.

Contains both low-level drawdown utilities (ulcer index, max drawdown,
recovery time) used by the backtesting engine, and high-level risk overlay
functions (drawdown stop-loss, volatility target, sector cap) added in W4.

Section layout:
  §1 — Drawdown utilities (original, backward-compatible)
  §2 — Portfolio stop-loss overlay (original)
  §3 — Symbol-level drawdown monitoring (original)
  §4 — W4 risk overlay (drawdown stop, vol target, sector cap, risk_overlay)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.types import DrawdownResult
from ..data.context import DataSourceContext

try:
    from dataclasses import dataclass
except ImportError:  # Python < 3.7 compat
    pass


# ══════════════════════════════════════════════════════════════════════
# §1 — Drawdown utilities (original)
# ══════════════════════════════════════════════════════════════════════


def compute_drawdown(prices: pd.Series) -> pd.Series:
    """Compute drawdown series from a price series (fractional, 0.0-1.0)."""
    if prices.empty:
        return pd.Series(dtype=float)
    cummax = prices.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (cummax - prices) / cummax
    return drawdown.where(cummax != 0, np.nan)


def compute_max_drawdown(prices: pd.Series) -> DrawdownResult:
    """Find the maximum drawdown period from a price series."""
    if prices.empty:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )
    if not prices.index.is_unique:
        msg = "Found non-unique values in index"
        raise ValueError(msg)

    drawdown = compute_drawdown(prices)
    if drawdown.empty:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    max_dd = drawdown.max()
    if max_dd == 0 or pd.isna(max_dd):
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    try:
        end_idx = drawdown.idxmax()
    except ValueError:
        return DrawdownResult(
            max_drawdown=0.0, start_date=None, end_date=None, recovery_days=0
        )

    end_loc = prices.index.get_loc(end_idx)
    if isinstance(end_loc, (slice, np.ndarray)):
        end_loc = end_loc.start if isinstance(end_loc, slice) else end_loc[0]
    cummax_until_end = prices.iloc[: end_loc + 1].cummax()
    start_idx = cummax_until_end.idxmax()

    if end_loc < len(prices) - 1:
        recovery_mask = prices.iloc[end_loc + 1 :] >= cummax_until_end.iloc[end_loc]
        recovery_idx = prices.iloc[end_loc + 1 :][recovery_mask]
        if len(recovery_idx) > 0:
            if isinstance(prices.index, pd.DatetimeIndex):
                recovery_days = (recovery_idx.index[0] - end_idx).days
            else:
                recovery_days = int(recovery_idx.index[0]) - int(end_idx)
        else:
            recovery_days = -1
    else:
        recovery_days = 0

    return DrawdownResult(
        max_drawdown=max_dd,
        start_date=start_idx,
        end_date=end_idx,
        recovery_days=recovery_days,
    )


def compute_recovery_time(prices: pd.Series) -> dict:
    """Analyze recovery metrics for a price series."""
    if len(prices) == 0:
        return {
            "max_recovery_days": 0,
            "current_recovery_days": 0,
            "in_drawdown": False,
        }

    drawdown = compute_drawdown(prices)
    cummax = prices.cummax()
    in_drawdown = drawdown.iloc[-1] > 0.001

    if in_drawdown:
        last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
        if isinstance(prices.index, pd.DatetimeIndex):
            current_recovery = (prices.index[-1] - last_high_idx).days
        else:
            current_recovery = int(prices.index[-1] - last_high_idx)
    else:
        current_recovery = 0

    in_dd = False
    dd_start = None
    max_recovery = 0
    for i in range(len(prices)):
        if drawdown.iloc[i] > 0.001 and not in_dd:
            in_dd = True
            dd_start = cummax.iloc[: i + 1].idxmax()
        elif drawdown.iloc[i] < 0.001 and in_dd:
            in_dd = False
            if dd_start is not None:
                if isinstance(prices.index, pd.DatetimeIndex):
                    recovery_days = (prices.index[i] - dd_start).days
                else:
                    recovery_days = int(prices.index[i] - dd_start)
                max_recovery = max(max_recovery, recovery_days)
                dd_start = None

    if in_dd and dd_start is not None:
        if isinstance(prices.index, pd.DatetimeIndex):
            recovery_days = (prices.index[-1] - dd_start).days
        else:
            recovery_days = int(prices.index[-1] - dd_start)
        max_recovery = max(max_recovery, recovery_days)

    return {
        "max_recovery_days": max_recovery,
        "current_recovery_days": current_recovery if in_drawdown else 0,
        "in_drawdown": in_drawdown,
    }


def compute_absolute_drawdown(series: pd.Series) -> pd.Series:
    """Absolute drawdown (not percentage): series - cummax."""
    if series.empty:
        return pd.Series(dtype=float)
    return series - series.cummax()


def compute_max_absolute_drawdown(series: pd.Series) -> float:
    """Maximum absolute drawdown (negative or zero)."""
    dd = compute_absolute_drawdown(series)
    if dd.empty:
        return 0.0
    return float(dd.min())


def monitor_drawdown_from_prices(prices: pd.Series, threshold: float = 0.1) -> dict:
    """Check if current drawdown exceeds threshold."""
    if prices.empty:
        return {
            "current_drawdown": np.nan,
            "max_drawdown": np.nan,
            "exceeds_threshold": False,
            "alert": False,
        }
    drawdown = compute_drawdown(prices)
    current_dd = drawdown.iloc[-1]
    max_dd = drawdown.max()
    return {
        "current_drawdown": current_dd,
        "max_drawdown": max_dd,
        "exceeds_threshold": current_dd > threshold,
        "alert": current_dd > threshold,
    }


def calculate_ulcer_index(prices: pd.Series, window: int = 14) -> float:
    """Ulcer Index (root mean square of drawdowns over window)."""
    if prices.empty or len(prices) < 2:
        return 0.0
    dd = compute_drawdown(prices)
    dd_sq = dd**2
    window = min(window, len(dd_sq))
    mean_sq = dd_sq.rolling(window).mean().dropna()
    if mean_sq.empty:
        return 0.0
    return float(np.sqrt(mean_sq.iloc[-1]))


def calculate_ulcer_index_series(prices: pd.Series, window: int = 14) -> pd.Series:
    """Rolling Ulcer Index series."""
    if prices.empty or len(prices) < window:
        return pd.Series(dtype=float)
    dd = compute_drawdown(prices)
    return dd.rolling(window).apply(lambda x: float(np.sqrt(np.mean(x**2))), raw=True)


# ══════════════════════════════════════════════════════════════════════
# §2 — Portfolio stop-loss overlay (original)
# ══════════════════════════════════════════════════════════════════════


def portfolio_stop_loss_overlay(
    returns: pd.Series, threshold: float = -0.20, min_days: int = 60
) -> pd.Series:
    """Post-process stop-loss: zeros out returns after NAV drawdown hits threshold.

    Args:
        returns: Daily return series (fractional, e.g. 0.01 = 1%).
        threshold: Drawdown threshold (e.g. -0.20 = -20%).
        min_days: Minimum days before stop-loss can trigger.

    Returns:
        Returns series with zeroes after the stop-loss trigger date.
    """
    if returns.empty:
        return returns
    nav = (1 + returns).cumprod()
    peak = nav.cummax()
    dd = (nav - peak) / peak
    triggered = dd <= threshold
    if not triggered.any():
        return returns
    first_hit_idx = triggered.idxmax()
    first_hit_loc = returns.index.get_loc(first_hit_idx)
    if isinstance(first_hit_loc, slice):
        first_hit_loc = first_hit_loc.start
    if isinstance(first_hit_loc, np.ndarray):
        first_hit_loc = int(first_hit_loc[0])
    if first_hit_loc < min_days:
        return returns
    mask = np.arange(len(returns)) < first_hit_loc
    return returns.where(pd.Series(mask, index=returns.index), 0.0)


# ══════════════════════════════════════════════════════════════════════
# §3 — Symbol-level drawdown monitoring (original)
# ══════════════════════════════════════════════════════════════════════


def monitor_drawdown(
    symbol: str, threshold: float = 0.1, end_date: str | None = None
) -> dict:
    """Monitor drawdown for a single symbol using stored daily data."""
    df = DataSourceContext.get_data_source().get_stock_daily(
        symbol, end_date=end_date, count=250
    )
    if df.empty:
        return {
            "symbol": symbol,
            "current_drawdown": np.nan,
            "max_drawdown": np.nan,
            "exceeds_threshold": False,
            "alert": False,
        }
    result = monitor_drawdown_from_prices(df["close"], threshold=threshold)
    result["symbol"] = symbol
    return result


# ══════════════════════════════════════════════════════════════════════
# §4 — W4 risk overlay (drawdown stop, vol target, sector cap)
# ══════════════════════════════════════════════════════════════════════


@dataclass
class RiskParams:
    """Frozen risk parameters for multi-layer risk overlay."""

    max_drawdown_exit: float = 0.25
    drawdown_reduce_50: float = 0.15
    drawdown_recover_full: float = 0.10
    drawdown_recover_half: float = 0.20
    recovery_confirm_days: int = 10
    volatility_target: float = 0.20
    max_sector_exposure: float = 0.40


def apply_drawdown_stop(
    weights: pd.Series,
    nav_series: pd.Series,
    params: RiskParams,
    *,
    current_position: float = 1.0,
) -> tuple[pd.Series, float]:
    """Layer 1: Drawdown stop-loss on portfolio NAV.

    DEPRECATED (2026-07-14, W4v2 review): This layer is **anti-logic** for reversal
    strategies. It cuts exposure AFTER drawdowns have already happened, which
    is exactly when reversal signals are most attractive. W4 v1 benchmark showed
    Sharpe drops from 0.674 → 0.539 when L1 is enabled. v2 plan deprecates L1;
    recommend L2 (vol target) + L3 (sector cap) only. See config/strategies/
    industry_rotation_v1.yaml walk_forward_baseline.use_market_gate=true entry
    for the v2 OOS-validated configuration.

    - DD > max_drawdown_exit: full exit
    - DD > drawdown_reduce_50: reduce to 50% position
    - DD recovers < drawdown_recover_full for N days: restore full position
    - DD recovers < drawdown_recover_half for N days: restore half position
    """
    if len(nav_series) < 2:
        return weights, current_position

    peak = nav_series.cummax()
    dd = (nav_series.iloc[-1] - peak.iloc[-1]) / peak.iloc[-1]

    if dd <= -params.max_drawdown_exit:
        return pd.Series(0.0, index=weights.index), 0.0

    new_position = current_position

    if dd <= -params.drawdown_reduce_50 and current_position > 0.5:
        new_position = 0.5
    elif dd > -params.drawdown_recover_full and current_position < 1.0:
        recent = nav_series.iloc[-params.recovery_confirm_days :]
        recent_peak = recent.cummax()
        recent_dd = (recent.iloc[-1] - recent_peak.iloc[-1]) / recent_peak.iloc[-1]
        if recent_dd > -params.drawdown_recover_full:
            new_position = 1.0
    elif dd > -params.drawdown_recover_half and current_position < 0.5:
        recent = nav_series.iloc[-params.recovery_confirm_days :]
        recent_peak = recent.cummax()
        recent_dd = (recent.iloc[-1] - recent_peak.iloc[-1]) / recent_peak.iloc[-1]
        if recent_dd > -params.drawdown_recover_half:
            new_position = 0.5

    adjusted_weights = weights * new_position
    return adjusted_weights, new_position


def apply_volatility_target(
    weights: pd.Series,
    daily_returns: pd.Series,
    params: RiskParams,
) -> pd.Series:
    """Layer 2: Volatility-target position sizing.

    Scale positions so that portfolio volatility stays near target.
    """
    if len(daily_returns) < 20:
        return weights

    rolling_vol = daily_returns.rolling(20).std().iloc[-1] * np.sqrt(252)
    if np.isnan(rolling_vol) or rolling_vol < 1e-10:
        return weights

    vol_scale = min(1.0, params.volatility_target / rolling_vol)
    return weights * vol_scale


def apply_sector_cap(
    weights: pd.Series,
    symbol_to_sector: dict[str, str],
    params: RiskParams,
) -> pd.Series:
    """Layer 3: Sector concentration cap.

    Rescale any sector exceeding max_sector_exposure down to the cap,
    redistributing excess to other sectors or cash.
    """
    if not symbol_to_sector:
        return weights

    result = weights.copy()
    sector_w: dict[str, float] = {}
    for sym, w in result.items():
        sec = symbol_to_sector.get(sym, "unknown")
        sector_w[sec] = sector_w.get(sec, 0.0) + w

    for sec, w in sector_w.items():
        if w > params.max_sector_exposure:
            scale = params.max_sector_exposure / w
            for sym in result.index:
                if symbol_to_sector.get(sym) == sec:
                    result[sym] *= scale

    total = result.sum()
    if total > 0:
        result = result / total

    return result


def risk_overlay(
    weights: pd.Series,
    nav_series: pd.Series,
    daily_returns: pd.Series,
    symbol_to_sector: dict[str, str],
    params: RiskParams | None = None,
    *,
    current_position: float = 1.0,
    layers: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[pd.Series, float]:
    """Apply all three risk layers to raw weights.

    Returns (adjusted_weights, new_position).
    """
    if params is None:
        params = RiskParams()

    pos = current_position
    w = weights.copy() if weights.sum() > 0 else weights

    if layers[0]:
        w, pos = apply_drawdown_stop(w, nav_series, params, current_position=pos)
    if layers[1] and pos > 0:
        w = apply_volatility_target(w, daily_returns, params)
    if layers[2]:
        w = apply_sector_cap(w, symbol_to_sector, params)

    return w, pos


__all__ = [
    # §1 — Drawdown utilities
    "compute_drawdown",
    "compute_max_drawdown",
    "compute_recovery_time",
    "compute_absolute_drawdown",
    "compute_max_absolute_drawdown",
    "monitor_drawdown_from_prices",
    "calculate_ulcer_index",
    "calculate_ulcer_index_series",
    # §2 — Portfolio stop-loss
    "portfolio_stop_loss_overlay",
    # §3 — Symbol monitoring
    "monitor_drawdown",
    # §4 — W4 risk overlay
    "RiskParams",
    "apply_drawdown_stop",
    "apply_volatility_target",
    "apply_sector_cap",
    "risk_overlay",
]


# ── Stubs for __init__.py compatibility (pending full implementation) ──
