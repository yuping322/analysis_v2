"""DataSourceComponent — unified data entry point.

Loads factor panels and market data from FactorCache into Context.
Replaces scattered FactorCache/load_market_panel calls across adapters.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.registry import registry

logger = logging.getLogger(__name__)


class DataSourceComponent(ComponentBase):
    """Unified data entry: FactorCache -> Context panels.

    Loads factor panels via ``FactorCache.get_many()`` and/or
    ``FactorCache.with_returns()``, loads market OHLCV via
    ``FactorCache.load_market_panel()``, and stores all results
    in a new Context via ``ctx.with_panel()``.

    CORE lifecycle: raises on error, essential for downstream consumers.
    """

    meta = ComponentMeta(
        name="data_source",
        category="data",
        lifecycle=Lifecycle.CORE,
        depends_on=(),
        description="Load factor panels and market data from FactorCache into Context",
    )

    def __init__(
        self,
        start: str,
        end: str,
        factor_names: list[str] | None = None,
        use_with_returns: bool = True,
    ):
        self.start = start
        self.end = end
        self.factor_names = factor_names or []
        self.use_with_returns = use_with_returns

        try:
            registry.register(self)
        except Exception:
            pass

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.core import FactorCache

        cache = FactorCache()

        factors: dict[str, pd.DataFrame] = {}
        returns: pd.DataFrame = pd.DataFrame()

        if self.factor_names:
            if self.use_with_returns:
                factors, returns = cache.with_returns(
                    self.factor_names,
                    self.start,
                    self.end,
                )
            else:
                raw = cache.get_many(self.factor_names, self.start, self.end)
                factors = raw if isinstance(raw, dict) else {}

        ohlcv = cache.load_market_panel(self.start, self.end)

        ctx = ctx.with_panel(
            "factor_panel", pd.DataFrame(), description="All factor panels combined"
        )
        for name, panel in factors.items():
            ctx = ctx.with_panel(
                f"factor_{name}", panel, description=f"Factor: {name}"
            )

        if not returns.empty:
            ctx = ctx.with_panel(
                "returns_panel", returns, description="Daily returns"
            )

        for col, panel in ohlcv.items():
            panel_name = f"{col}_panel" if col != "close" else "close_panel"
            ctx = ctx.with_panel(panel_name, panel, description=f"Market: {col}")

        summary_rows: list[dict[str, Any]] = []
        for name in self.factor_names:
            panel = factors.get(name)
            if panel is not None and not panel.empty:
                coverage = round(panel.notna().mean().mean() * 100, 1)
                summary_rows.append(
                    {
                        "source": "factor",
                        "name": name,
                        "dates": len(panel),
                        "symbols": len(panel.columns),
                        "coverage_pct": coverage,
                    }
                )
            else:
                summary_rows.append(
                    {
                        "source": "factor",
                        "name": name,
                        "dates": 0,
                        "symbols": 0,
                        "coverage_pct": 0.0,
                    }
                )

        for col, panel in ohlcv.items():
            if not panel.empty:
                summary_rows.append(
                    {
                        "source": "market",
                        "name": col,
                        "dates": len(panel),
                        "symbols": len(panel.columns),
                        "coverage_pct": 100.0,
                    }
                )

        summary = (
            pd.DataFrame(summary_rows)
            if summary_rows
            else pd.DataFrame(
                [
                    {
                        "source": "data_source",
                        "name": "empty",
                        "dates": 0,
                        "symbols": 0,
                        "coverage_pct": 0.0,
                    }
                ]
            )
        )

        logger.info(
            "DataSourceComponent: %d factors, %d market cols, %s\u2500%s",
            len(factors),
            len(ohlcv),
            self.start,
            self.end,
        )
        return summary


__all__ = ["DataSourceComponent"]
