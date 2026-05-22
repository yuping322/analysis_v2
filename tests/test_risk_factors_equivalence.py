"""Risk factors compute vs compute_batch equivalence tests.

Tests that risk factor classes produce numerically identical results
between their compute() and compute_batch() methods.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from analysis_v2.factors.risk import (
    SharpeRatio20RiskFactor,
    SharpeRatio60RiskFactor,
    Variance20RiskFactor,
    Variance60RiskFactor,
    Skewness20RiskFactor,
    Skewness60RiskFactor,
    Kurtosis20RiskFactor,
    Kurtosis60RiskFactor,
)
from analysis_v2.factor_batch._panel_context import PanelContext


ALL_RISK_FACTORS = [
    SharpeRatio20RiskFactor,
    SharpeRatio60RiskFactor,
    Variance20RiskFactor,
    Variance60RiskFactor,
    Skewness20RiskFactor,
    Skewness60RiskFactor,
    Kurtosis20RiskFactor,
    Kurtosis60RiskFactor,
]


def make_synthetic_ohlcv(
    n_days: int = 150,
    n_symbols: int = 3,
    seed: int = 42,
    start_date: str = "2024-01-01",
) -> dict[str, pd.DataFrame]:
    """Create synthetic OHLCV data for multiple symbols.

    Args:
        n_days: Number of trading days
        n_symbols: Number of symbols
        seed: Random seed for reproducibility
        start_date: Start date

    Returns:
        Dict mapping symbol -> DataFrame with OHLCV data (date as DatetimeIndex)
    """
    np.random.seed(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    result = {}

    base_prices = [10.0, 50.0, 100.0]
    for i in range(n_symbols):
        sym = f"TEST_{i:03d}.SZ"
        rng = np.random.RandomState(seed + i)
        returns = rng.randn(n_days) * 0.02
        prices = base_prices[i] * np.cumprod(1 + returns)

        rows = []
        for j, d in enumerate(dates):
            close = prices[j]
            daily_range = abs(close * rng.randn() * 0.01)
            high = close + daily_range
            low = close - daily_range
            open_price = close + (rng.randn() - 0.5) * daily_range
            volume = abs(rng.randn() * 1e6 + 1e7)
            rows.append(
                {
                    "date": d,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
        df = pd.DataFrame(rows).set_index("date")
        result[sym] = df

    return result


def make_mock_data_source(synthetic_data: dict[str, pd.DataFrame]) -> MagicMock:
    """Create a mock data source that returns synthetic OHLCV data.

    Args:
        synthetic_data: Dict mapping symbol -> DataFrame

    Returns:
        Mock data source
    """
    ds = MagicMock()

    def mock_get_stock_daily(symbols, **kwargs):
        if isinstance(symbols, list):
            result = {}
            for sym in symbols:
                if sym in synthetic_data:
                    result[sym] = synthetic_data[sym].copy()
                else:
                    result[sym] = pd.DataFrame()
            return result
        if symbols in synthetic_data:
            return synthetic_data[symbols].copy()
        return pd.DataFrame()

    ds.get_stock_daily = mock_get_stock_daily
    return ds


def panel_to_daily_list(
    synthetic_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Convert synthetic data dict to panel DataFrame for PanelContext.

    Args:
        synthetic_data: Dict mapping symbol -> DataFrame (date as index)

    Returns:
        Panel DataFrame with date, symbol, open, high, low, close, volume
    """
    parts = []
    for sym, df in synthetic_data.items():
        df_copy = df.copy()
        df_copy["symbol"] = sym
        df_copy = df_copy.reset_index()
        parts.append(df_copy)
    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["symbol", "date"], kind="mergesort").reset_index(
        drop=True
    )


class TestRiskFactorsEquivalence:
    """Test compute vs compute_batch equivalence for all risk factors."""

    @pytest.fixture
    def synthetic_panel(self) -> dict[str, pd.DataFrame]:
        """Create synthetic OHLCV data for 3 symbols, 150 days."""
        return make_synthetic_ohlcv(n_days=150, n_symbols=3, seed=42)

    @pytest.fixture
    def mock_ds(self, synthetic_panel) -> MagicMock:
        """Create mock data source."""
        return make_mock_data_source(synthetic_panel)

    @pytest.fixture
    def panel_context(self, synthetic_panel) -> PanelContext:
        """Create PanelContext from synthetic panel."""
        panel = panel_to_daily_list(synthetic_panel)
        return PanelContext(panel, count=60, start_date=None)

    @pytest.fixture
    def test_symbols(self) -> list[str]:
        """List of test symbols."""
        return ["TEST_000.SZ", "TEST_001.SZ", "TEST_002.SZ"]

    def _compute_single(
        self,
        factor_cls: type,
        symbol: str,
        mock_ds: MagicMock,
        count: int = 60,
    ) -> pd.Series:
        """Call compute() for a single symbol using DataSourceContext."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = factor_cls()
        with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
            result = factor.compute(symbol, end_date=None, count=count)
        if isinstance(result, pd.DataFrame):
            return (
                result.iloc[:, 0] if len(result.columns) > 0 else pd.Series(dtype=float)
            )
        return result

    def _compute_batch(
        self,
        factor_cls: type,
        symbols: list[str],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        count: int = 60,
    ) -> pd.DataFrame:
        """Call compute_batch() for multiple symbols."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = factor_cls()
        with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
            return factor.compute_batch(
                symbols,
                end_date=None,
                start_date=None,
                _ctx=panel_context,
                count=count,
            )

    def _compare_results(
        self,
        serial_result: pd.Series,
        batch_result: pd.DataFrame,
        symbol: str,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ) -> tuple[bool, str, float]:
        """Compare serial and batch results.

        Returns:
            (is_equal, message, max_diff)
        """
        if isinstance(serial_result, pd.DataFrame):
            serial_result = serial_result.iloc[:, 0]

        batch_col = batch_result[symbol] if symbol in batch_result.columns else None
        if batch_col is None:
            return False, f"Symbol {symbol} not in batch columns", 0.0

        common_idx = serial_result.index.intersection(batch_col.index)
        if len(common_idx) == 0:
            return False, "No common index", 0.0

        serial_aligned = serial_result.loc[common_idx]
        batch_aligned = batch_col.loc[common_idx]

        serial_nan = serial_aligned.isna()
        batch_nan = batch_aligned.isna()
        nan_match = (serial_nan == batch_nan).all()

        valid_mask = ~(serial_nan | batch_nan)
        max_diff = 0.0
        if valid_mask.sum() > 0:
            diff = np.abs(
                serial_aligned.loc[valid_mask].values
                - batch_aligned.loc[valid_mask].values
            )
            max_diff = float(np.nanmax(diff))
            values_match = np.allclose(
                serial_aligned.loc[valid_mask].values,
                batch_aligned.loc[valid_mask].values,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )
        else:
            values_match = True

        if not nan_match:
            return (
                False,
                f"NaN mismatch: serial={serial_nan.sum()}, batch={batch_nan.sum()}",
                max_diff,
            )

        if not values_match:
            return False, f"Values differ: max_diff={max_diff:.2e}", max_diff

        return True, "OK", max_diff

    @pytest.mark.parametrize("factor_cls", ALL_RISK_FACTORS)
    def test_factor_equivalence_basic(
        self,
        factor_cls: type,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        test_symbols: list[str],
    ):
        """Test compute vs compute_batch produces identical results (basic case)."""
        for symbol in test_symbols:
            serial = self._compute_single(factor_cls, symbol, mock_ds, count=60)
            batch = self._compute_batch(
                factor_cls, test_symbols, mock_ds, panel_context, count=60
            )

            is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
            assert is_eq, f"{factor_cls.name} {symbol}: {msg} (max_diff={max_diff:.2e})"

    @pytest.mark.parametrize("factor_cls", ALL_RISK_FACTORS)
    def test_factor_equivalence_single_symbol(
        self,
        factor_cls: type,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
    ):
        """Test equivalence with single symbol in batch call."""
        symbol = "TEST_001.SZ"
        serial = self._compute_single(factor_cls, symbol, mock_ds, count=60)
        batch = self._compute_batch(
            factor_cls, [symbol], mock_ds, panel_context, count=60
        )

        is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
        assert is_eq, (
            f"{factor_cls.name} single symbol: {msg} (max_diff={max_diff:.2e})"
        )


class TestRiskFactorsEdgeCases:
    """Edge case tests for risk factors."""

    @pytest.fixture
    def all_nan_data(self) -> dict[str, pd.DataFrame]:
        """Create panel with all NaN close prices."""
        dates = pd.bdate_range("2024-01-01", periods=60)
        result = {}
        for i in range(3):
            sym = f"NAN_{i}.SZ"
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": np.nan,
                    "high": np.nan,
                    "low": np.nan,
                    "close": np.nan,
                    "volume": np.nan,
                }
            ).set_index("date")
            result[sym] = df
        return result

    def _run_edge_case_test(
        self,
        factor_cls: type,
        synthetic_data: dict[str, pd.DataFrame],
        test_symbols: list[str],
        count: int = 60,
    ):
        """Helper to run equivalence test on edge case data."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = make_mock_data_source(synthetic_data)
        panel = panel_to_daily_list(synthetic_data)
        ctx = PanelContext(panel, count=count, start_date=None)

        for symbol in test_symbols:
            factor = factor_cls()

            with patch.object(DataSourceContext, "get_data_source", return_value=ds):
                serial = factor.compute(symbol, end_date=None, count=count)
            if isinstance(serial, pd.DataFrame):
                serial = (
                    serial.iloc[:, 0]
                    if len(serial.columns) > 0
                    else pd.Series(dtype=float)
                )

            with patch.object(DataSourceContext, "get_data_source", return_value=ds):
                batch = factor.compute_batch(
                    test_symbols,
                    end_date=None,
                    start_date=None,
                    _ctx=ctx,
                    count=count,
                )

            if symbol not in batch.columns:
                continue

            serial_nan = serial.isna()
            batch_nan = batch[symbol].isna()
            nan_match = (serial_nan == batch_nan).all()

            valid_mask = ~(serial_nan | batch_nan)
            if valid_mask.sum() > 0:
                max_diff = np.abs(
                    serial.loc[valid_mask].values - batch[symbol].loc[valid_mask].values
                ).max()
                values_match = np.allclose(
                    serial.loc[valid_mask].values,
                    batch[symbol].loc[valid_mask].values,
                    rtol=1e-5,
                    atol=1e-8,
                    equal_nan=True,
                )
            else:
                max_diff = 0.0
                values_match = True

            assert nan_match, f"{factor_cls.name} {symbol}: NaN mismatch in edge case"
            assert values_match, (
                f"{factor_cls.name} {symbol}: Value mismatch in edge case (max_diff={max_diff:.2e})"
            )

    @pytest.mark.parametrize("factor_cls", ALL_RISK_FACTORS)
    def test_all_nan(
        self,
        factor_cls: type,
        all_nan_data: dict[str, pd.DataFrame],
    ):
        """Test with all NaN data - both should return all NaN."""
        test_symbols = list(all_nan_data.keys())
        self._run_edge_case_test(factor_cls, all_nan_data, test_symbols, count=30)


class TestRiskFactorsNumericalAccuracy:
    """Numerical accuracy tests for risk factors."""

    def test_sharpe_ratio_numerical_accuracy(self):
        """Verify Sharpe ratio calculation numerically."""
        np.random.seed(999)
        dates = pd.bdate_range("2024-01-01", periods=250)

        close_prices = 100.0 * np.cumprod(1 + np.random.randn(250) * 0.01)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": close_prices * 1.001,
                "high": close_prices * 1.02,
                "low": close_prices * 0.98,
                "close": close_prices,
                "volume": 1e7,
            }
        ).set_index("date")

        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = make_mock_data_source({"TEST.SZ": df})
        panel = panel_to_daily_list({"TEST.SZ": df})
        ctx = PanelContext(panel, count=100, start_date=None)

        factor = SharpeRatio20RiskFactor()

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            serial = factor.compute("TEST.SZ", end_date=None, count=60)
            batch = factor.compute_batch(
                ["TEST.SZ"],
                end_date=None,
                start_date=None,
                _ctx=ctx,
                count=60,
            )

        serial_vals = serial.dropna()
        batch_vals = batch["TEST.SZ"].dropna()

        common_len = min(len(serial_vals), len(batch_vals))
        if common_len > 0:
            max_diff = np.abs(
                serial_vals.values[-common_len:] - batch_vals.values[-common_len:]
            ).max()
            assert max_diff < 1e-6, f"Sharpe ratio max_diff = {max_diff}"

    def test_variance_numerical_accuracy(self):
        """Verify variance calculation numerically."""
        np.random.seed(888)
        dates = pd.bdate_range("2024-01-01", periods=250)

        close_prices = 100.0 * np.cumprod(1 + np.random.randn(250) * 0.02)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": close_prices * 1.001,
                "high": close_prices * 1.02,
                "low": close_prices * 0.98,
                "close": close_prices,
                "volume": 1e7,
            }
        ).set_index("date")

        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = make_mock_data_source({"TEST.SZ": df})
        panel = panel_to_daily_list({"TEST.SZ": df})
        ctx = PanelContext(panel, count=100, start_date=None)

        factor = Variance20RiskFactor()

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            serial = factor.compute("TEST.SZ", end_date=None, count=60)
            batch = factor.compute_batch(
                ["TEST.SZ"],
                end_date=None,
                start_date=None,
                _ctx=ctx,
                count=60,
            )

        serial_vals = serial.dropna()
        batch_vals = batch["TEST.SZ"].dropna()

        common_len = min(len(serial_vals), len(batch_vals))
        if common_len > 0:
            max_diff = np.abs(
                serial_vals.values[-common_len:] - batch_vals.values[-common_len:]
            ).max()
            assert max_diff < 1e-6, f"Variance max_diff = {max_diff}"

    def test_skewness_numerical_accuracy(self):
        """Verify skewness calculation numerically."""
        np.random.seed(777)
        dates = pd.bdate_range("2024-01-01", periods=250)

        close_prices = 100.0 * np.cumprod(1 + np.random.randn(250) * 0.015)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": close_prices * 1.001,
                "high": close_prices * 1.02,
                "low": close_prices * 0.98,
                "close": close_prices,
                "volume": 1e7,
            }
        ).set_index("date")

        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = make_mock_data_source({"TEST.SZ": df})
        panel = panel_to_daily_list({"TEST.SZ": df})
        ctx = PanelContext(panel, count=100, start_date=None)

        factor = Skewness20RiskFactor()

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            serial = factor.compute("TEST.SZ", end_date=None, count=60)
            batch = factor.compute_batch(
                ["TEST.SZ"],
                end_date=None,
                start_date=None,
                _ctx=ctx,
                count=60,
            )

        serial_vals = serial.dropna()
        batch_vals = batch["TEST.SZ"].dropna()

        common_len = min(len(serial_vals), len(batch_vals))
        if common_len > 0:
            max_diff = np.abs(
                serial_vals.values[-common_len:] - batch_vals.values[-common_len:]
            ).max()
            assert max_diff < 1e-4, f"Skewness max_diff = {max_diff}"

    def test_kurtosis_numerical_accuracy(self):
        """Verify kurtosis calculation numerically."""
        np.random.seed(666)
        dates = pd.bdate_range("2024-01-01", periods=250)

        close_prices = 100.0 * np.cumprod(1 + np.random.randn(250) * 0.015)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": close_prices * 1.001,
                "high": close_prices * 1.02,
                "low": close_prices * 0.98,
                "close": close_prices,
                "volume": 1e7,
            }
        ).set_index("date")

        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = make_mock_data_source({"TEST.SZ": df})
        panel = panel_to_daily_list({"TEST.SZ": df})
        ctx = PanelContext(panel, count=100, start_date=None)

        factor = Kurtosis20RiskFactor()

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            serial = factor.compute("TEST.SZ", end_date=None, count=60)
            batch = factor.compute_batch(
                ["TEST.SZ"],
                end_date=None,
                start_date=None,
                _ctx=ctx,
                count=60,
            )

        serial_vals = serial.dropna()
        batch_vals = batch["TEST.SZ"].dropna()

        common_len = min(len(serial_vals), len(batch_vals))
        if common_len > 0:
            max_diff = np.abs(
                serial_vals.values[-common_len:] - batch_vals.values[-common_len:]
            ).max()
            assert max_diff < 1e-4, f"Kurtosis max_diff = {max_diff}"


class TestRiskFactorsWithDifferentWindows:
    """Test factors with different window parameters (60-day)."""

    @pytest.fixture
    def synthetic_panel(self) -> dict[str, pd.DataFrame]:
        """Create synthetic OHLCV data for 3 symbols, 150 days."""
        return make_synthetic_ohlcv(n_days=150, n_symbols=3, seed=42)

    @pytest.fixture
    def mock_ds(self, synthetic_panel) -> MagicMock:
        """Create mock data source."""
        return make_mock_data_source(synthetic_panel)

    @pytest.fixture
    def panel_context(self, synthetic_panel) -> PanelContext:
        """Create PanelContext from synthetic panel."""
        panel = panel_to_daily_list(synthetic_panel)
        return PanelContext(panel, count=60, start_date=None)

    @pytest.fixture
    def test_symbols(self) -> list[str]:
        """List of test symbols."""
        return ["TEST_000.SZ", "TEST_001.SZ", "TEST_002.SZ"]

    def _compare_results(
        self,
        serial_result: pd.Series,
        batch_result: pd.DataFrame,
        symbol: str,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ) -> tuple[bool, str, float]:
        """Compare serial and batch results."""
        if isinstance(serial_result, pd.DataFrame):
            serial_result = serial_result.iloc[:, 0]

        batch_col = batch_result[symbol] if symbol in batch_result.columns else None
        if batch_col is None:
            return False, f"Symbol {symbol} not in batch columns", 0.0

        common_idx = serial_result.index.intersection(batch_col.index)
        if len(common_idx) == 0:
            return False, "No common index", 0.0

        serial_aligned = serial_result.loc[common_idx]
        batch_aligned = batch_col.loc[common_idx]

        serial_nan = serial_aligned.isna()
        batch_nan = batch_aligned.isna()
        nan_match = (serial_nan == batch_nan).all()

        valid_mask = ~(serial_nan | batch_nan)
        max_diff = 0.0
        if valid_mask.sum() > 0:
            diff = np.abs(
                serial_aligned.loc[valid_mask].values
                - batch_aligned.loc[valid_mask].values
            )
            max_diff = float(np.nanmax(diff))
            values_match = np.allclose(
                serial_aligned.loc[valid_mask].values,
                batch_aligned.loc[valid_mask].values,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            )
        else:
            values_match = True

        if not nan_match:
            return (
                False,
                f"NaN mismatch: serial={serial_nan.sum()}, batch={batch_nan.sum()}",
                max_diff,
            )

        if not values_match:
            return False, f"Values differ: max_diff={max_diff:.2e}", max_diff

        return True, "OK", max_diff

    def test_sharpe_60_equivalence(
        self,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        test_symbols: list[str],
    ):
        """Test SharpeRatio60 equivalence."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = SharpeRatio60RiskFactor()

        for symbol in test_symbols:
            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                serial = factor.compute(symbol, end_date=None, count=60)
            if isinstance(serial, pd.DataFrame):
                serial = (
                    serial.iloc[:, 0]
                    if len(serial.columns) > 0
                    else pd.Series(dtype=float)
                )

            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                batch = factor.compute_batch(
                    test_symbols,
                    end_date=None,
                    start_date=None,
                    _ctx=panel_context,
                    count=60,
                )

            is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
            assert is_eq, f"SharpeRatio60 {symbol}: {msg} (max_diff={max_diff:.2e})"

    def test_variance_60_equivalence(
        self,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        test_symbols: list[str],
    ):
        """Test Variance60 equivalence."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = Variance60RiskFactor()

        for symbol in test_symbols:
            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                serial = factor.compute(symbol, end_date=None, count=60)
            if isinstance(serial, pd.DataFrame):
                serial = (
                    serial.iloc[:, 0]
                    if len(serial.columns) > 0
                    else pd.Series(dtype=float)
                )

            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                batch = factor.compute_batch(
                    test_symbols,
                    end_date=None,
                    start_date=None,
                    _ctx=panel_context,
                    count=60,
                )

            is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
            assert is_eq, f"Variance60 {symbol}: {msg} (max_diff={max_diff:.2e})"

    def test_skewness_60_equivalence(
        self,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        test_symbols: list[str],
    ):
        """Test Skewness60 equivalence."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = Skewness60RiskFactor()

        for symbol in test_symbols:
            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                serial = factor.compute(symbol, end_date=None, count=60)
            if isinstance(serial, pd.DataFrame):
                serial = (
                    serial.iloc[:, 0]
                    if len(serial.columns) > 0
                    else pd.Series(dtype=float)
                )

            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                batch = factor.compute_batch(
                    test_symbols,
                    end_date=None,
                    start_date=None,
                    _ctx=panel_context,
                    count=60,
                )

            is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
            assert is_eq, f"Skewness60 {symbol}: {msg} (max_diff={max_diff:.2e})"

    def test_kurtosis_60_equivalence(
        self,
        synthetic_panel: dict[str, pd.DataFrame],
        mock_ds: MagicMock,
        panel_context: PanelContext,
        test_symbols: list[str],
    ):
        """Test Kurtosis60 equivalence."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = Kurtosis60RiskFactor()

        for symbol in test_symbols:
            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                serial = factor.compute(symbol, end_date=None, count=60)
            if isinstance(serial, pd.DataFrame):
                serial = (
                    serial.iloc[:, 0]
                    if len(serial.columns) > 0
                    else pd.Series(dtype=float)
                )

            with patch.object(
                DataSourceContext, "get_data_source", return_value=mock_ds
            ):
                batch = factor.compute_batch(
                    test_symbols,
                    end_date=None,
                    start_date=None,
                    _ctx=panel_context,
                    count=60,
                )

            is_eq, msg, max_diff = self._compare_results(serial, batch, symbol)
            assert is_eq, f"Kurtosis60 {symbol}: {msg} (max_diff={max_diff:.2e})"
