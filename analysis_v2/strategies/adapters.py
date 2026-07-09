"""Adapters from legacy strategy engines to the unified ``Strategy`` Protocol.

Three adapters are provided:

  - ``BaseStrategyAdapter``    -- wraps ``backtesting.strategies.base.BaseStrategy``
  - ``CombinedStrategyAdapter`` -- wraps ``strategies.composite.combined.CombinedStrategy``
  - ``C7Adapter``                -- wraps ``strategies.production.c7.C7_RegimeAdaptiveAlpha``

Each adapter is ``isinstance(Strategy) == True`` thanks to the
``runtime_checkable`` decorator on the ``Strategy`` Protocol.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import pandas as pd

from analysis_v2.strategies.protocol import _row_topk_equal_weights

if TYPE_CHECKING:
    from analysis_v2.backtesting.strategies.base import BaseStrategy
    from analysis_v2.strategies.composite.combined import CombinedStrategy
    from analysis_v2.strategies.production.c7 import C7_RegimeAdaptiveAlpha


# ═════════════════════════════════════════════════════════════════════════
#  Adapter 1 -- BaseStrategy (single cross-section) -> Strategy (full panel)
# ═════════════════════════════════════════════════════════════════════════


class BaseStrategyAdapter:
    """Adapt legacy BaseStrategy (single cross-section) to the new Strategy Protocol.

    Internally loops over each date in ``factor_panels[fname]``, calls
    ``base.generate_signals()`` + ``base.get_weights()`` to produce a
    date x symbol weight matrix.

    The base ``BaseStrategy.generate_signals`` operates on a single
    cross-section (a SymbolSeries); the adapter accepts a single factor
    name via ``factor_name`` kwarg and falls back to the first panel if unset.
    """

    def __init__(
        self,
        strategy: "BaseStrategy",
        name: str | None = None,
        factor_name: str | None = None,
    ):
        self._strategy = strategy
        self._name = name or getattr(strategy, "name", strategy.__class__.__name__)
        self._factor_name = factor_name

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if not factor_panels:
            return pd.DataFrame()

        fname = kwargs.pop("factor_name", self._factor_name)
        if fname is None:
            fname = next(iter(factor_panels))
        panel = factor_panels.get(fname)
        if panel is None or panel.empty:
            return pd.DataFrame()

        # Align to close_panel shape (best-effort)
        target_index = close_panel.index if not close_panel.empty else panel.index
        target_cols = close_panel.columns if not close_panel.empty else panel.columns

        rows: dict[Any, pd.Series] = {}
        for dt in panel.index:
            row = panel.loc[dt]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            try:
                signals = self._strategy.generate_signals(row, **kwargs)
                weights = self._strategy.get_weights(signals, **kwargs)
            except Exception:  # noqa: BLE001
                # let missing-date or buggy strategy return empty/flat
                continue
            if isinstance(weights, pd.Series):
                rows[dt] = weights
            else:
                rows[dt] = pd.Series(weights)

        if not rows:
            return pd.DataFrame()
        weights_df = pd.DataFrame(rows).T
        # Reindex to close_panel shape (rows outside panel are dropped)
        weights_df = weights_df.reindex(index=target_index, columns=target_cols).fillna(0.0)
        return weights_df.astype(float)


# ═════════════════════════════════════════════════════════════════════════
#  Adapter 2 -- CombinedStrategy (composite + ML dual-threshold) -> Strategy
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategyAdapter:
    """Adapt CombinedStrategy (returns selected stocks DataFrame) to the Strategy Protocol.

    Calls ``combined.run()`` and converts the long-format result to a
    date x symbol weight matrix. Each row weight sums to ~1.
    """

    def __init__(self, strategy: "CombinedStrategy", name: str | None = None):
        self._strategy = strategy
        self._name = name or strategy.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        ml_model = kwargs.pop("ml_model", None)
        ml_factor_cols = kwargs.pop("ml_factor_cols", None)

        # CombinedStrategy.run expects close_panel optional; pass it through.
        result = self._strategy.run(
            factor_panels=factor_panels,
            close_panel=close_panel,
            ml_model=ml_model,
            ml_factor_cols=ml_factor_cols,
        )
        if result is None or result.empty:
            return pd.DataFrame()

        # Long-format result -> wide weight matrix.
        # Expected columns: 'instrument' and 'weight'; date may live in a
        # column or be a per-date selection (combined run uses latest cross-section,
        # so we broadcast across close_panel dates if date missing).
        if "instrument" not in result.columns or "weight" not in result.columns:
            return pd.DataFrame()

        if "date" in result.columns:
            pivot = result.pivot_table(
                index="date", columns="instrument", values="weight", aggfunc="sum"
            )
        else:
            # single cross-section -- broadcast across close_panel.index
            row = result.set_index("instrument")["weight"]
            target_dates = (
                close_panel.index if not close_panel.empty else pd.Index([pd.Timestamp.utcnow()])
            )
            pivot = pd.DataFrame(
                {d: row for d in target_dates},
                index=target_dates,
            )
            # Reindex columns explicitly
            pivot = pivot[target_dates]

        target_cols = close_panel.columns if not close_panel.empty else pivot.columns
        target_index = close_panel.index if not close_panel.empty else pivot.index
        weights_df = pivot.reindex(index=target_index, columns=target_cols).fillna(0.0)

        # Normalize each row to sum to 1 (defensive -- CombinedStrategy usually already does)
        row_sums = weights_df.sum(axis=1)
        nonzero = row_sums[row_sums > 0]
        if len(nonzero):
            weights_df.loc[nonzero.index] = weights_df.loc[nonzero.index].div(
                nonzero, axis=0
            )
        return weights_df.astype(float)


# ═════════════════════════════════════════════════════════════════════════
#  Adapter 3 -- C7_RegimeAdaptiveAlpha -> Strategy
# ═════════════════════════════════════════════════════════════════════════


class C7Adapter:
    """Adapt C7_RegimeAdaptiveAlpha to the Strategy Protocol.

    The C7 engine takes ``(index_close, factor_panels, close_panel, returns_panel)``
    and returns a dict with a ``composite`` wide panel. This adapter converts that
    composite into a top-K equal-weight weight matrix.

    Optional kwargs (passed through ``generate``):
      - ``index_close``: pd.Series of benchmark close (falls back to
        ``close_panel.mean(axis=1)`` as a proxy).
      - ``returns_panel``: pd.DataFrame of daily returns (falls back to
        ``close_panel.pct_change()``).
      - ``top_k``: int (falls back to ``C7.top_k``).
      - ``reversal_panel``: pre-computed reversal panel (C7 will compute
        from close_panel if absent).
    """

    def __init__(
        self,
        strategy: "C7_RegimeAdaptiveAlpha",
        name: str = "C7_RegimeAdaptiveAlpha",
    ):
        self._strategy = strategy
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if close_panel is None or close_panel.empty:
            return pd.DataFrame()

        index_close = kwargs.pop("index_close", None)
        returns_panel = kwargs.pop("returns_panel", None)
        reversal_panel = kwargs.pop("reversal_panel", None)
        top_k = kwargs.pop("top_k", None)

        if index_close is None:
            index_close = close_panel.mean(axis=1)
        if returns_panel is None:
            returns_panel = close_panel.pct_change()
        if top_k is None:
            top_k = getattr(self._strategy, "top_k", 30)

        result = self._strategy.run(
            index_close=index_close,
            factor_panels=factor_panels,
            close_panel=close_panel,
            returns_panel=returns_panel,
            reversal_panel=reversal_panel,
        )
        if not isinstance(result, dict):
            return pd.DataFrame()
        composite = result.get("composite")
        if composite is None or getattr(composite, "empty", True):
            return pd.DataFrame()

        weights = _row_topk_equal_weights(composite, top_k)
        # Align to close_panel frame
        weights = weights.reindex(
            index=close_panel.index, columns=close_panel.columns
        ).fillna(0.0)
        return weights.astype(float)


__all__ = [
    "BaseStrategyAdapter",
    "CombinedStrategyAdapter",
    "C7Adapter",
]
