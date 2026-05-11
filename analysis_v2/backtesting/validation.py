"""Input data validation for backtesting — data quality, format, and bias checks."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    def __init__(self, errors: list[str], warnings: list[str] | None = None):
        self.errors = errors
        self.warnings = warnings or []
        super().__init__("; ".join(errors))


class BacktestValidator:
    """Validate backtest input data for quality, format, and bias issues.

    Two modes:
    - strict=False (default): accumulates warnings, does not raise.
    - strict=True: raises ValidationError on any error.
    """

    def __init__(self, strict: bool = False):
        self._strict = strict
        self._errors: list[str] = []
        self._warnings: list[str] = []

    @property
    def errors(self) -> list[str]:
        return self._errors

    @property
    def warnings(self) -> list[str]:
        return self._warnings

    def validate_ohlcv(self, ohlcv: pd.DataFrame) -> None:
        if ohlcv.empty:
            self._errors.append("OHLCV data is empty")
            return

        n_rows = len(ohlcv)
        if "close" in ohlcv.columns or (
            isinstance(ohlcv.index, pd.MultiIndex) and "close" in ohlcv.columns
        ):
            close = ohlcv["close"]
        else:
            close = ohlcv.iloc[:, 0] if ohlcv.shape[1] > 0 else pd.Series(dtype=float)

        nan_ratio = close.isna().mean()
        if nan_ratio > 0.5:
            self._errors.append(f"OHLCV close has {nan_ratio:.1%} NaN values")

        if (
            close.eq(0).all().all()
            if isinstance(close, pd.DataFrame)
            else close.eq(0).all()
        ):
            self._errors.append("OHLCV close prices are all zero")

        if not isinstance(ohlcv.index, pd.MultiIndex):
            if isinstance(close, pd.Series) and close.empty:
                self._errors.append("No close price data available")
        elif close.empty if isinstance(close, pd.DataFrame) else False:
            self._warnings.append("Close data has no stocks after processing")

    def validate_factor(self, factor: pd.Series | pd.DataFrame) -> None:
        if factor is None or (isinstance(factor, pd.Series) and factor.empty):
            self._errors.append("Factor data is empty")
            return
        if isinstance(factor, pd.DataFrame) and factor.empty:
            self._errors.append("Factor DataFrame is empty")
            return

        vals = factor.values.flatten() if hasattr(factor, "values") else np.array([])
        vals = vals[~np.isnan(vals)] if len(vals) > 0 else vals
        if len(vals) == 0:
            self._errors.append("Factor has no valid (non-NaN) values")
            return

        nan_ratio = 1 - len(vals) / max(factor.size, 1)
        if nan_ratio > 0.5:
            self._warnings.append(f"Factor has {nan_ratio:.1%} NaN values")

        if np.all(vals == vals[0]):
            self._warnings.append("Factor has zero variance (all values equal)")

        inf_count = np.sum(np.isinf(vals))
        if inf_count > 0:
            self._warnings.append(f"Factor contains {inf_count} infinite values")

    def validate_benchmark(
        self, benchmark: pd.Series | None, ohlcv: pd.DataFrame
    ) -> None:
        if benchmark is None:
            return
        if benchmark.empty:
            self._warnings.append(
                "Benchmark series is empty, skipping benchmark comparison"
            )
            return
        nan_ratio = benchmark.isna().mean()
        if nan_ratio > 0.5:
            self._warnings.append(f"Benchmark has {nan_ratio:.1%} NaN values")

    def validate_params(self, **kwargs) -> None:
        if kwargs.get("initial_capital", 1_000_000) <= 0:
            self._errors.append("initial_capital must be positive")
        if kwargs.get("commission", 0.0003) < 0:
            self._errors.append("commission cannot be negative")
        if kwargs.get("n_quantiles", 5) < 2:
            self._errors.append("n_quantiles must be >= 2")
        direction = kwargs.get("direction", "long")
        if direction not in ("long", "short", "both"):
            self._errors.append(f"Invalid direction: {direction}")

    def check_survivorship_bias(
        self, ohlcv: pd.DataFrame, universe: list[str] | None = None
    ) -> None:
        if isinstance(ohlcv.index, pd.MultiIndex):
            try:
                symbols_per_date = ohlcv.groupby(level="date").size()
                if len(symbols_per_date) > 1:
                    earliest = symbols_per_date.iloc[0]
                    latest = symbols_per_date.iloc[-1]
                    if latest > earliest * 1.2:
                        self._warnings.append(
                            f"Possible survivorship bias: stock count increased "
                            f"from {earliest} to {latest} over period"
                        )
            except (KeyError, AttributeError) as exc:
                logger.debug("Survivorship bias check skipped: %s", exc)

    def validate_all(
        self,
        ohlcv: pd.DataFrame,
        factor: pd.Series | pd.DataFrame,
        benchmark: pd.Series | None = None,
        **kwargs,
    ) -> None:
        self._errors.clear()
        self._warnings.clear()
        self.validate_ohlcv(ohlcv)
        self.validate_factor(factor)
        self.validate_benchmark(benchmark, ohlcv)
        self.validate_params(**kwargs)
        self.check_survivorship_bias(ohlcv)
        if self._strict and self._errors:
            raise ValidationError(self._errors, self._warnings)
