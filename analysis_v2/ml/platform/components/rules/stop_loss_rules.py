"""Stop-loss rules — individual and portfolio drawdown protection.

Core logic (zero offset from Strat11 source):
    1. Individual stop-loss: per-stock entry price drawdown > threshold → sell.
    2. Portfolio stop-loss: NAV drawdown from peak > threshold → clear all.

Both are CORE lifecycle components that publish stop signals to context.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)

DEFAULT_INDIVIDUAL_STOP_LOSS = -0.15
DEFAULT_PORTFOLIO_STOP_LOSS = -0.20

# ── Pure functions (testable, reusable) ─────────────────────────


def individual_stop_loss_mask(
    entry_prices: dict[str, float],
    current_prices: pd.Series,
    threshold: float = DEFAULT_INDIVIDUAL_STOP_LOSS,
) -> pd.Series:
    """返回每只股票是否触发个股止损的布尔掩码。

    Args:
        entry_prices: {symbol: entry_price}
        current_prices: Series(symbol → price)
        threshold: 止损阈值，默认 -15%.

    Returns:
        boolean Series(True=触发止损)
    """
    if not entry_prices:
        return pd.Series(False, index=current_prices.index)
    rows = {}
    for sym in current_prices.index:
        ep = entry_prices.get(sym)
        cp = current_prices.get(sym)
        if ep is None or cp is None or pd.isna(cp) or pd.isna(ep) or ep == 0:
            rows[sym] = False
            continue
        dd = (cp - ep) / ep
        rows[sym] = bool(dd <= threshold)
    return pd.Series(rows, index=current_prices.index)


def portfolio_stop_loss_triggered(
    current_value: float,
    peak_value: float,
    threshold: float = DEFAULT_PORTFOLIO_STOP_LOSS,
) -> bool:
    """检查组合止损是否触发。

    Args:
        current_value: 当前 NAV
        peak_value: 历史峰值 NAV
        threshold: 回撤阈值，默认 -20%.

    Returns:
        True=应清仓
    """
    if peak_value is None or peak_value <= 0 or current_value is None:
        return False
    dd = (current_value - peak_value) / peak_value
    return bool(dd <= threshold)


# ── CORE Components ─────────────────────────────────────────────


class IndividualStopLossComponent(ComponentBase):
    """个股止损组件。从 context 读取 entry_prices 和当前价格，发布 stop_mask。"""

    meta = ComponentMeta(
        name="individual_stop_loss",
        category="rule",
        lifecycle=Lifecycle.CORE,
        description="Per-stock entry-price drawdown stop-loss",
        depends_on=(),
    )

    def __init__(self, threshold: float = DEFAULT_INDIVIDUAL_STOP_LOSS):
        self.threshold = threshold
        self._entry_prices: dict[str, float] = {}

    def __call__(self, ctx: Context) -> pd.DataFrame:
        close = ctx.panel("close")
        if close is None or close.empty:
            return pd.DataFrame()

        current = close.iloc[-1]
        mask = individual_stop_loss_mask(
            self._entry_prices,
            current,
            self.threshold,
        )
        triggered = mask[mask].index.tolist()
        ctx.set_scalar("individual_stop_triggered", triggered)
        ctx.set_panel("individual_stop_mask", mask.to_frame("triggered"))
        return mask.to_frame("triggered")


class PortfolioStopLossComponent(ComponentBase):
    """组合止损组件。跟踪 NAV 峰值，超过阈值时发布 clear 信号。"""

    meta = ComponentMeta(
        name="portfolio_stop_loss",
        category="rule",
        lifecycle=Lifecycle.CORE,
        description="Portfolio NAV drawdown stop-loss (clear all)",
        depends_on=(),
    )

    def __init__(self, threshold: float = DEFAULT_PORTFOLIO_STOP_LOSS):
        self.threshold = threshold
        self._peak_value: float | None = None

    def feed_nav(self, nav: float) -> None:
        if self._peak_value is None or nav > self._peak_value:
            self._peak_value = nav

    def __call__(self, ctx: Context) -> pd.DataFrame:
        nav = ctx.scalar("nav")
        if nav is None:
            return pd.DataFrame()
        self.feed_nav(nav)
        triggered = portfolio_stop_loss_triggered(nav, self._peak_value, self.threshold)
        ctx.set_scalar("portfolio_stop_triggered", triggered)
        return pd.DataFrame({"portfolio_stop": [triggered]})


__all__ = [
    "IndividualStopLossComponent",
    "PortfolioStopLossComponent",
    "individual_stop_loss_mask",
    "portfolio_stop_loss_triggered",
]
