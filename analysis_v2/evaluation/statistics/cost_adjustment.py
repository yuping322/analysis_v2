"""Signal evaluation with gap/slippage cost adjustment.

Implements:
- GapCostModel — configurable gap estimation from OHLCV data
- evaluate_signal_net_of_gap() — subtracts gap cost from gross return
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis_v2.core.metrics import sharpe_ratio

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────


@dataclass
class GapCostConfig:
    """Gap cost model configuration.

    Parameters
    ----------
    gap_bps : int
        Estimated gap in basis points per trade (default 10 = 0.1%).
    slippage_bps : int
        Slippage over gap (default 5 = 0.05%).
    min_cost_bps : int
        Minimum cost per trade (default 1).
    commission_bps : int
        Commission per side (default 10 = 0.1%).
    stamp_bps : int
        Stamp duty per side (default 10 = 0.1%).
    """

    gap_bps: int = 10
    slippage_bps: int = 5
    min_cost_bps: int = 1
    commission_bps: int = 10
    stamp_bps: int = 10

    @property
    def total_fixed_bps(self) -> int:
        return self.commission_bps + self.stamp_bps


# ── GapCostModel ────────────────────────────────────────────────


class GapCostModel:
    """Gap cost estimation model from OHLCV data.

    gap = |open - prev_close| / prev_close * 10000 (in bps)
    total_cost = gap + slippage + commission + stamp

    Example:
        model = GapCostModel()
        gap = model.estimate_gap(close, open_)
        adjusted = model.adjust_returns(raw_returns, gap)
    """

    def __init__(self, config: GapCostConfig | None = None):
        self.config = config or GapCostConfig()

    def estimate_gap(self, close: pd.Series, open_: pd.Series) -> pd.Series:
        """Estimate gap in bps.

        gap = (open - prev_close) / prev_close * 10000

        Parameters
        ----------
        close : pd.Series
            Previous close prices (indexed by date).
        open_ : pd.Series
            Current open prices (indexed by date).

        Returns
        -------
        pd.Series
            Gap in basis points.
        """
        gap = (open_ - close) / close * 10000
        return gap.abs()

    def adjust_returns(self, returns: pd.Series, gap: pd.Series) -> pd.Series:
        """Subtract estimated total cost from raw returns.

        total_cost_bps = max(gap + slippage, min_cost) + fixed_cost
        Returns are adjusted in-place.

        Parameters
        ----------
        returns : pd.Series
            Raw return series (in percent or decimal).
        gap : pd.Series
            Gap in bps.

        Returns
        -------
        pd.Series
            Returns net of cost.
        """
        cfg = self.config
        cost_bps = (
            gap.fillna(cfg.gap_bps)
            .add(cfg.slippage_bps)
            .clip(lower=cfg.min_cost_bps)
            .add(cfg.total_fixed_bps)
        )
        return returns - cost_bps / 10000.0

    def cost_bps_per_trade(self, gap_bps: float = 0.0) -> float:
        """Total cost in bps for a round-trip trade (entry + exit).

        Parameters
        ----------
        gap_bps : float
            Estimated gap for this trade.

        Returns
        -------
        float
            Total cost in bps.
        """
        cfg = self.config
        return max(gap_bps + cfg.slippage_bps, cfg.min_cost_bps) + cfg.total_fixed_bps


# ── evaluate_signal_net_of_gap ─────────────────────────────────


_EVAL_FIELDS = [
    "gross_sharpe",
    "net_sharpe",
    "gross_mean",
    "net_mean",
    "gross_std",
    "net_std",
    "gross_cum",
    "net_cum",
    "avg_cost_bps",
    "alpha_survives",
]


def evaluate_signal_net_of_gap(
    signal_returns: pd.Series,
    entry_dates: pd.DatetimeIndex | None = None,
    gap_model: GapCostModel | None = None,
    close: pd.Series | None = None,
    open_: pd.Series | None = None,
) -> dict[str, float | bool]:
    """Evaluate signal returns net of gap/slippage cost.

    Parameters
    ----------
    signal_returns : pd.Series
        Daily return series of the signal strategy (indexed by date).
    entry_dates : pd.DatetimeIndex, optional
        Specific dates on which trades were entered.  If None, all
        non-zero returns are treated as entry dates.
    gap_model : GapCostModel, optional
        Cost model.  If None, uses defaults.
    close : pd.Series, optional
        Previous close prices for gap estimation (indexed by date).
    open_ : pd.Series, optional
        Open prices for gap estimation (indexed by date).

    Returns
    -------
    dict
        Keys: gross_sharpe, net_sharpe, gross_mean, net_mean,
              gross_std, net_std, gross_cum, net_cum,
              avg_cost_bps, alpha_survives.
    """
    model = gap_model or GapCostModel()
    gross = signal_returns.dropna()

    if len(gross) < 5:
        return {k: 0.0 if k != "alpha_survives" else False for k in _EVAL_FIELDS}

    # Estimate gap per entry date
    if entry_dates is not None:
        trade_dates = gross.index.intersection(entry_dates)
    else:
        trade_dates = gross.index

    if close is not None and open_ is not None:
        gap_series = model.estimate_gap(close, open_)
        entry_gaps = gap_series.reindex(trade_dates).fillna(0)
    else:
        entry_gaps = pd.Series(model.config.gap_bps, index=trade_dates)

    # Build expected cost series for all signal dates
    cost = pd.Series(0.0, index=gross.index)
    for d in trade_dates:
        if d in cost.index:
            g = entry_gaps.get(d, 0.0)
            cost[d] = model.cost_bps_per_trade(g)

    avg_cost = float(cost[cost > 0].mean()) if (cost > 0).any() else 0.0
    net = gross - cost / 10000.0

    periods = 252
    gross_sharpe = sharpe_ratio(gross, periods=periods)
    net_sharpe = sharpe_ratio(net, periods=periods)
    # sharpe_ratio returns 0 on failure; use manual fallback
    if gross_sharpe == 0.0 and gross.std(ddof=1) > 1e-10:
        gross_sharpe = float(np.sqrt(periods) * gross.mean() / gross.std(ddof=1))
    if net_sharpe == 0.0 and net.std(ddof=1) > 1e-10:
        net_sharpe = float(np.sqrt(periods) * net.mean() / net.std(ddof=1))

    return {
        "gross_sharpe": round(gross_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "gross_mean": round(float(gross.mean()), 6),
        "net_mean": round(float(net.mean()), 6),
        "gross_std": round(float(gross.std(ddof=1)), 6),
        "net_std": round(float(net.std(ddof=1)), 6),
        "gross_cum": round(float(gross.sum()), 6),
        "net_cum": round(float(net.sum()), 6),
        "avg_cost_bps": round(avg_cost, 2),
        "alpha_survives": bool(net_sharpe > gross_sharpe * 0.5),
    }
