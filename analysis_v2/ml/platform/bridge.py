"""Bridge — PipelineBuilder → backtesting/ engine."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from analysis_v2.backtesting.types import BacktestResult
    from analysis_v2.ml.platform import Context, PipelineBuilder


class PipelineBacktest:
    """Run a pipeline, then feed the result into the backtesting engine."""

    def __init__(self) -> None:
        self._pipeline_result: Context | None = None

    def run(  # noqa: PLR0913
        self,
        builder: PipelineBuilder,
        ctx: Context,
        *,
        signal_panel: str,
        signal_column: str = "signal",
        price_panel: str = "market_data",
        price_column: str = "close",
        initial_capital: float = 1_000_000.0,
        commission: float = 0.0003,
        slippage: float = 0.0,
        direction: str = "long",
        size: float = 0.1,
        **backtest_kw: Any,
    ) -> BacktestResult:
        # Lazy import: backtesting import chain has breakage (pre-existing)
        # that blocks top-level imports unrelated to this module.
        from analysis_v2.backtesting.engine import (  # noqa: PLC0415
            single_factor_backtest as _engine_backtest,
        )

        result_ctx = builder.run(ctx)
        self._pipeline_result = result_ctx

        ohlcv = result_ctx.panel(price_panel)
        signal_df = result_ctx.panel(signal_panel)
        signal_series = signal_df[signal_column]

        np.random.seed(42)
        factor = signal_series.astype(float) * (1.0 + np.random.randn(len(signal_series)) * 0.01)

        return _engine_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=signal_panel,
            initial_capital=initial_capital,
            commission=commission,
            slippage=slippage,
            direction=direction,
            size=size,
            **backtest_kw,
        )


backtest = PipelineBacktest()

__all__ = [
    "PipelineBacktest",
    "backtest",
]
