"""FactorAdapter — loads factors from analysis_v2.factors registry via Component interface.

Replaces the redundant factor computation in components/factors/ with
thin adapters that delegate to the canonical FactorRegistry / FactorPipeline.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


class RegisteredFactorComponent(ComponentBase):
    """Load a pre-computed factor from FactorCache by name.

    Reads ``factor_panel`` or loads from ``data_cache/factors/`` via FactorCache.
    Supports all 1378 registered factors.
    """

    meta = ComponentMeta(
        name="registered_factor",
        category="factor",
        lifecycle=Lifecycle.CORE,
        depends_on=(),
        description="Load a pre-computed factor by name from FactorCache",
    )

    def __init__(self, factor_name: str, output_name: str | None = None):
        self.factor_name = factor_name
        self.output_name = output_name or factor_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.core import FactorCache

        # Get date range from context metadata
        start = ctx.metadata.get("start", "2020-01-01")
        end = ctx.metadata.get("end", "2026-12-31")

        cache = FactorCache()
        panel = cache.get(self.factor_name, start, end)
        if panel is None or panel.empty:
            logger.warning("Factor %r not available in cache", self.factor_name)
            return pd.DataFrame()

        # Convert to MultiIndex(date, instrument) if it's wide
        if isinstance(panel.index, pd.DatetimeIndex):
            long = panel.stack().to_frame(self.output_name)
            return long
        return panel.to_frame(self.output_name)


class FactorPipelineComponent(ComponentBase):
    """Compute multiple factors using FactorPipeline.run().

    Delegates to analysis_v2.factors.pipeline.FactorPipeline for batch factor computation.
    """

    meta = ComponentMeta(
        name="factor_pipeline",
        category="factor",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("market_data",),
        description="Batch factor computation via canonical FactorPipeline",
    )

    def __init__(self, factor_names: list[str], output_name: str = "factor_panel"):
        self.factor_names = factor_names
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.factors.pipeline import FactorPipeline

        market_data = ctx.panel("market_data")
        # market_data likely has columns like close, open, high, low, volume
        # FactorPipeline expects ohlcv DataFrame

        pipeline = FactorPipeline()
        try:
            result = pipeline.run(
                factors=self.factor_names,
                ohlcv=market_data,
            )
            return result
        except Exception as e:
            logger.warning("FactorPipeline.run failed: %s", e)
            return pd.DataFrame()
