"""Bridge module — PipelineBacktest for alpha_lab pipeline backtesting.

Wraps pipeline output into a vectorbt-compatible backtest.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.pipeline.builder import PipelineBuilder
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class PipelineBacktest:
    """Bridge between platform pipeline and vectorbt backtesting.

    Instantiating this class is always safe.  Calling ``run()``
    requires vectorbt to be installed.
    """

    def __init__(self) -> None:
        self._name = "PipelineBacktest"

    def run(
        self,
        builder: PipelineBuilder,
        ctx: Context,
        signal_panel: str,
        signal_column: str | None = None,
        *,
        direction: str = "long_only",
        freq: str = "D",
        init_cash: float = 1_000_000.0,
        size: float = 0.25,
    ) -> Any:
        """Run a vectorbt backtest using the pipeline output.

        Args:
            builder: The constructed PipelineBuilder ready to run.
            ctx: Initial Context containing at least a ``market_data``
                panel with a ``close`` column.
            signal_panel: Name of the panel (in the pipeline result
                context) that contains the signal column.
            signal_column: Name of the signal column inside the panel.
                If ``None``, uses the first column found.
            direction: vectorbt direction (``"long_only"``, etc.).
            freq: Signal frequency string passed to vectorbt.
            init_cash: Initial cash for the portfolio.
            size: Position size (fraction of equity).

        Returns:
            The vectorbt ``Portfolio`` result.

        Raises:
            ImportError: If vectorbt is not installed.
        """
        try:
            import vectorbt  # noqa: F401
        except ImportError:
            raise ImportError(
                "vectorbt is not installed; cannot run backtest"
            )

        # Run the pipeline to produce the signal panel.
        result_ctx = builder.run(ctx)

        if not result_ctx.has_panel(signal_panel):
            raise ValueError(
                f"Signal panel {signal_panel!r} not found in pipeline result. "
                f"Available panels: {list(result_ctx.panels)}"
            )

        signal_df: pd.DataFrame = result_ctx.panel(signal_panel)

        if signal_column is None:
            col = signal_df.columns[0] if len(signal_df.columns) > 0 else None
            if col is None:
                raise ValueError(
                    f"Signal panel {signal_panel!r} has no columns"
                )
            signal_column = col

        if signal_column not in signal_df.columns:
            raise ValueError(
                f"Signal column {signal_column!r} not found in panel "
                f"{signal_panel!r}. Columns: {list(signal_df.columns)}"
            )

        # Reshape signal to (date x symbol) wide.
        signal = signal_df[signal_column]
        if isinstance(signal.index, pd.MultiIndex):
            signal_wide: pd.DataFrame = signal.unstack(level=1)
        else:
            signal_wide = signal.to_frame()

        # Get close prices for the portfolio simulation.
        md = (
            result_ctx.panel("market_data")
            if result_ctx.has_panel("market_data")
            else ctx.panel("market_data")
        )
        close = md["close"]
        if isinstance(close.index, pd.MultiIndex):
            close_wide: pd.DataFrame = close.unstack(level=1)
        else:
            close_wide = close.to_frame()

        common_dates = signal_wide.index.intersection(close_wide.index)
        common_syms = signal_wide.columns.intersection(close_wide.columns)
        signal_wide = signal_wide.loc[common_dates, common_syms].astype(float)
        close_wide = close_wide.loc[common_dates, common_syms].astype(float)

        if signal_wide.empty:
            raise ValueError("No overlapping dates/symbols between signal and close")

        import vectorbt as vbt

        pf = vbt.Portfolio.from_signals(
            close=close_wide,
            entries=signal_wide > 0,
            exits=signal_wide <= 0,
            direction=direction,
            freq=freq,
            init_cash=init_cash,
            size=size,
        )

        return pf

    def __repr__(self) -> str:
        return f"<{self._name}>"


#: Default singleton instance.
_default_backtest = PipelineBacktest()


def backtest_default() -> PipelineBacktest:
    """Return the default PipelineBacktest singleton."""
    return _default_backtest


__all__ = [
    "PipelineBacktest",
    "backtest_default",
]
