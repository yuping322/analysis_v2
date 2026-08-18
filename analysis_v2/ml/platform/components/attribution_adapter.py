"""AttributionAdapter — wraps analysis_v2.attribution as PERIPHERY Components.

Decomposes portfolio returns into alpha sources (beta, theme, structural, timing, residual).
PERIPHERY: no caching, errors don't block pipeline.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


class AttributionComponent(ComponentBase):
    """Decompose strategy returns into alpha sources.

    Reads ``backtest_result`` (portfolio returns) and ``market_data`` (benchmark)
    from Context, delegates to analysis_v2.attribution.ReturnDecomposer.

    Outputs attribution breakdown: beta, theme, structural alpha, timing alpha, residual.

    PERIPHERY: no caching, errors silently skipped.
    """

    meta = ComponentMeta(
        name="return_attribution",
        category="attribution",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="Decompose strategy returns via ReturnDecomposer (PERIPHERY)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.attribution import ReturnDecomposer

        # Get portfolio returns
        portfolio_returns = None
        try:
            bt_result = ctx.panel("backtest_result")
            if bt_result is not None and not bt_result.empty:
                if "net_return" in bt_result.columns:
                    portfolio_returns = bt_result.set_index("trade_date")["net_return"]
                elif "return" in bt_result.columns:
                    portfolio_returns = bt_result["return"]
        except KeyError:
            # Try to get returns directly from returns_panel
            try:
                rp = ctx.panel("returns_panel")
                if rp is not None and not rp.empty:
                    # Average cross-section as portfolio return proxy
                    portfolio_returns = rp.mean(axis=1)
            except KeyError:
                pass

        if portfolio_returns is None or len(portfolio_returns) < 5:
            logger.warning("Attribution: need portfolio returns (>=5 periods)")
            return pd.DataFrame()

        # Get benchmark returns (default to CSI 300 proxy)
        benchmark_returns = None
        try:
            market = ctx.panel("market_data")
            close = market["close"] if isinstance(market, dict) else market
            if isinstance(close, pd.DataFrame):
                benchmark_returns = close.pct_change().mean(axis=1)
        except Exception:
            pass

        try:
            decomposer = ReturnDecomposer()
            result = decomposer.decompose(
                portfolio_returns=portfolio_returns,
                benchmark_returns=benchmark_returns,
            )

            if isinstance(result, dict):
                return pd.DataFrame([result])
            return pd.DataFrame(
                [vars(result)] if hasattr(result, "__dict__") else [{"status": "ok"}]
            )
        except Exception as e:
            logger.warning("Attribution failed: %s", e)
            return pd.DataFrame()
